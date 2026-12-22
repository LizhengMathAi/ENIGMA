"""Fixed address VJPs over an ordered set of token and supervision shapes."""
from time import perf_counter
from types import SimpleNamespace
import torch
from swift.trainers import Seq2SeqTrainer
from update import sync


def suffix(row):
    y = row['labels']
    k = sum(v != -100 for v in y)
    assert 0 < k < len(y) == len(row['ids']) and all(v != -100 for v in y[-k:])
    # Shift the p..T-1 labels back one, retaining SWIFT's final ignored logit.
    return y[-k-1:]


class Tape:
    def __init__(self, variant):
        self.cut = variant == 'cut'
        self.compact = variant == 'woven'
        self.capture = variant != 'slice'
        self.stats = []
        self.cache = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.ctx = SimpleNamespace(template=SimpleNamespace(sequence_parallel_size=1,padding_free=False),
            args=SimpleNamespace(enable_dft_loss=False,enable_channel_loss=False,tuner_backend='peft',
                                 average_tokens_across_devices=False),label_smoother=None,
                                 _compute_acc=lambda *args,**kw:None)

    def vjp(self, net, x, y, n):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            args = (dict(inputs_embeds=torch.nn.functional.embedding(x,self.table))
                    if self.compact else dict(input_ids=x))
            loss = Seq2SeqTrainer.compute_loss(self.ctx, net,
                dict(**args,labels=y,logits_to_keep=y.shape[1]),num_items_in_batch=None) * n
        loss.backward()
        return loss.detach()

    def step(self, net, base, opt, sched, records, compact):
        assert compact == self.compact and len(records) == 16 and net.training
        ps = [p for p in net.parameters() if p.requires_grad]
        assert len(ps) == (399 if compact else 504) and all(p.grad is None for p in ps)
        sync()
        torch.cuda.reset_peak_memory_stats()
        before = torch._dynamo.utils.counters['stats']['unique_graphs']
        start = perf_counter()
        lr = opt.param_groups[0]['lr']
        labels = [suffix(r) for r in records]
        N = sum(len(y)-1 for y in labels)
        # Preserve the reference scalar division kernel. A CUDA divisor changes rounding.
        rows = [(torch.tensor([r['ids']],device='cuda'),torch.tensor([y],device='cuda'))
                for r,y in zip(records,labels)]
        actual = ps
        if compact:
            w = base.model.embed_tokens.weight
            assert w is ps[0] and self.capture
            tokens = torch.cat([x for x,y in rows],dim=1)
            indices, inv = tokens.flatten().unique(return_inverse=True)
            if not self.cache:
                self.table = w.new_empty((1024,w.shape[1]),requires_grad=True)
            assert len(indices) <= len(self.table), 'use stripe for supports larger than 1024'
            with torch.no_grad():
                self.table[:len(indices)].copy_(w.index_select(0,indices))
            codes = inv.view(1,-1).split([x.numel() for x,y in rows],dim=1)
            rows = [(x,y) for x,(_,y) in zip(codes,rows)]
            ps = [self.table,*ps[1:]]
        losses = []
        made = 0
        if self.capture:
            # Persistent addresses are part of the captured += operations.
            if not self.cache:
                self.grads = [torch.zeros_like(p) for p in ps]
                self.owners = tuple(p.data_ptr() for p in ps)
            else:
                assert self.owners == tuple(p.data_ptr() for p in ps)
                torch._foreach_zero_(self.grads)
            for p, g in zip(ps,self.grads):
                p.grad = g
        for x,y in rows:
            n = (y[:,1:] != -100).sum() / N
            if not self.capture:
                losses.append(self.vjp(net,x,y,n))
                continue
            if self.cut:
                from boundary import run
                loss, created = run(self,base,x,y,n)
                losses.append(loss)
                made += created
                continue
            key = (x.numel(),y.numel())
            if key not in self.cache:
                if not self.cache:
                    # Initialize libraries off the default stream. No update, no RNG advance.
                    sync()
                    with torch.cuda.stream(self.stream), torch.random.fork_rng(devices=[0]):
                        self.vjp(net,x,y,n)
                        torch._foreach_zero_(self.grads)
                    sync()
                g = torch.cuda.CUDAGraph()
                sx, sy, sn = x.clone(), y.clone(), n.clone()
                with torch.cuda.graph(g,pool=self.pool,stream=self.stream):
                    out = self.vjp(net,sx,sy,sn)
                self.cache[key] = (g,sx,sy,sn,out)
                made += 1
            g,sx,sy,sn,out = self.cache[key]
            sx.copy_(x)
            sy.copy_(y)
            sn.copy_(n)
            g.replay()
            # Shared pool is sequential only. Consume output before the next replay.
            losses.append(out.clone())
        assert all(p.grad is not None for p in ps)
        if compact:
            assert w.grad is None
            w.grad = torch.zeros_like(w).index_copy_(0,indices,self.table.grad[:len(indices)])
            self.table.grad = None
        norm = torch.nn.utils.clip_grad_norm_(actual,1.,error_if_nonfinite=True)
        if compact:
            self.optimizer(opt)
        else:
            opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        sync()
        elapsed = perf_counter()-start
        self.stats.append(dict(graphs=len(self.cache),created=made))
        return dict(seconds=elapsed, new_graphs=torch._dynamo.utils.counters['stats']['unique_graphs']-before,
            supervised=N, input_tokens=sum(x.numel() for x,y in rows), lr=lr, next_lr=opt.param_groups[0]['lr'],
            losses=[float(x) for x in losses], norm=float(norm), allocated=[torch.cuda.max_memory_allocated()],
            reserved=[torch.cuda.max_memory_reserved()], rows=len(indices) if compact else None)
