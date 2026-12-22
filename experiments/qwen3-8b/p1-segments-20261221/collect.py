"""Keep original factor storage alive until the first cross-coordinate use."""
from types import MethodType
from time import perf_counter
import torch
from tape import Tape,suffix
from blocks import direct,record

class Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,bag):
        ctx.save_for_backward(x,w)
        ctx.bag=bag
        return torch.nn.functional.linear(x,w)

    @staticmethod
    def backward(ctx,d):
        x,w=ctx.saved_tensors
        ctx.bag.append((d.detach().contiguous(),x.detach().contiguous()))
        return d.matmul(w),None,None

class Immediate:
    # Matched baseline for the same scripted recurrence. Do not retain operands.
    def __init__(self,parameter):
        self.p=parameter

    def append(self,pair):
        d,x=pair
        g=d.reshape(-1,d.shape[-1]).t()@x.reshape(-1,x.shape[-1])
        if self.p.grad is None:self.p.grad=g
        else:self.p.grad.add_(g)

class Collect(Tape):
    def __init__(self,base,commit,meter,all_shapes,now=False):
        super().__init__('woven')
        self.commit,self.meter=commit,meter
        self.now=now
        self.pairs={}
        self.reserve=False
        self.full=None
        def install(m):
            bag=Immediate(m.weight) if now else []
            self.pairs[m.weight]=bag
            def linear(module,x):
                return Pair.apply(x,module.weight,bag)
            m.forward=MethodType(linear,m)
        install(base.lm_head)
        for layer in base.model.layers:
            a,p=layer.self_attn,layer.mlp
            for m in [a.q_proj,a.o_proj,p.gate_proj,p.up_proj,p.down_proj]:
                install(m)
            if all_shapes:
                install(a.k_proj)
                install(a.v_proj)
        assert len(self.pairs)==(253 if all_shapes else 181)
    def step(self,net,base,opt,sched,records,compact):
        assert len(records)==16 and compact and net.training
        ps=list(net.parameters())
        w=base.model.embed_tokens.weight
        assert ps[0] is w and all(p.grad is None for p in ps)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        lr=opt.param_groups[0]['lr']
        total=sum(sum(v!=-100 for v in row['labels']) for row in records)
        token=torch.tensor([v for row in records for v in row['ids']],device='cuda')
        unique,inv=token.unique(return_inverse=True)
        codes=inv[None].split([len(r['ids']) for r in records],1)
        self.table=w.detach().index_select(0,unique).requires_grad_()
        if self.reserve and self.full is None:
            self.full=torch.empty_like(w)
        losses=[]
        for x,r in zip(codes,records):
            y=torch.tensor([suffix(r)],device='cuda')
            losses.append(self.vjp(net,x,y,(y[:,1:]!=-100).sum()/total))
        self.meter.mark('cotangents')
        if self.now:
            assert all(p.grad is not None for p in self.pairs)
        else:
            plan=torch.tensor([record(bag,*p.shape) for p,bag in self.pairs.items()],device='cuda',dtype=torch.int64)
            # The same current stream both reads and later recycles all aliased storage.
            for row,(p,bag) in zip(plan.unbind(),self.pairs.items()):
                assert p.grad is None
                p.grad=direct(row,*p.shape,64,64) if self.reserve else direct(row,*p.shape)
                bag.clear()
        self.meter.mark('products')
        buf=self.full if self.reserve else torch.empty_like(w)
        w.grad=buf.zero_().index_copy_(0,unique,self.table.grad)
        self.table=None
        norm=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        self.commit(opt)
        sched.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return dict(seconds=perf_counter()-start,lr=lr,next_lr=opt.param_groups[0]['lr'],input_tokens=token.numel(),
            supervised=total,rows=unique.numel(),norm=float(norm),losses=[float(v) for v in losses],
            allocated=[torch.cuda.max_memory_allocated()],reserved=[torch.cuda.max_memory_reserved()])
