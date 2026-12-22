"""Two independent consumers of the unscaled ordered sum, separated by one global scalar."""
import torch
from time import perf_counter
from grouped_rows import Rows
from blocks import direct,record

class Rebuild(Rows):
    def __init__(self,base,commit,meter,pool,keep):
        super().__init__(base,commit,meter,True,True)
        self.pool=pool
        self.limit=keep

    def reduce(self,ps,w):
        plan=torch.tensor([record(bag,*p.shape) for p,bag in self.pairs.items()],device='cuda',dtype=torch.int64)
        pending={}
        norms={}
        spare=None
        recycle=hasattr(self.pool,'retain')
        retain=0
        if recycle:
            from blocks import _direct
            spare=w.grad
            norms[w]=torch._foreach_norm([spare],2.)[0]
            self.pool.compact=spare.index_select(0,self.pool.ids)
            retain=self.pool.retain
            w.grad=None
        # Keep the largest projection (subdivided into aliases at commit)
        # and the narrow products with the highest recomputation cost per byte.
        for row,(p,bag) in zip(plan.unbind(),self.pairs.items()):
            assert p.grad is None and len(bag)==16
            if spare is not None:
                assert spare.shape==p.shape and spare.is_contiguous()
                m,n=p.shape
                _direct[(m//64*n//64,)](row,spare,m,n,64,64,num_stages=1,num_warps=4)
                x,spare=spare,None
            else:x=direct(row,*p.shape,64,64)
            extra=retain>0 and p.shape==(4096,12288)
            if extra:retain-=1
            if extra or p.nbytes>96*2**20 or p.nbytes<=self.limit*2**20:
                p.grad=x
                bag.clear()
            else:
                norms[p]=torch._foreach_norm([x],2.)[0]
                pending[p]=(row,bag)
            del x
        self.meter.mark('products')
        fixed=[p for p in ps if p.grad is not None]
        assert not retain and len(fixed)+len(pending)+int(recycle)==len(ps)
        norms.update(zip(fixed,torch._foreach_norm([p.grad for p in fixed],2.)))
        total=torch.linalg.vector_norm(torch.stack([norms[p] for p in ps]),2.)
        if not torch.isfinite(total):raise ValueError('non-finite norm')
        coef=torch.clamp(1./(total+1e-6),max=1.)
        torch._foreach_mul_([p.grad for p in fixed]+([self.pool.compact] if recycle else []),coef)
        def create(p):
            rec=pending.pop(p,None)
            if rec is None:return False
            row,bag=rec
            assert p.grad is None and len(bag)==16
            p.grad=direct(row,*p.shape,64,64)
            torch._foreach_mul_([p.grad],coef)
            bag.clear()
            return True
        self.pool.stats_extra.append(dict(recreated=len(pending),bytes=sum(p.nbytes for p in pending),
            fixed=len(fixed),at_clip=torch.cuda.memory_allocated()))
        return total,pending,create,coef

    @torch.no_grad()
    def step(self,net,base,opt,sched,records,compact):
        assert len(records)==16 and compact and net.training
        ps=list(net.parameters())
        w=base.model.embed_tokens.weight
        assert ps[0] is w and all(p.grad is None for p in ps)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        lr=opt.param_groups[0]['lr']
        ks=[len(r['ids']) for r in records]
        total=sum(sum(v!=-100 for v in row['labels']) for row in records)
        assert (sum(ks),total) in ((795,518),(1142,842))
        ids=torch.tensor([v for row in records for v in row['ids']],device='cuda')
        unique,inv=ids.unique(return_inverse=True)
        x=w.index_select(0,ids)[None]
        pos=torch.tensor([[t for k in ks for t in range(k)]],device='cuda')
        c,s=base.model.rotary_emb(x,pos)
        op=self.sweep(ks,c[:,None],s[:,None],self.group)
        tape=[]
        for p,u in self.layers:
            x,ctx=op.propagate(x,p,u)
            tape.append(ctx)
        del ctx
        self.meter.mark('rows_forward')
        d,losses=self.outputs(net,x,ks,records,total)
        self.meter.mark('supervision')
        for p,u in reversed(self.layers):
            d,terms=op.transpose(d,p,u,tape.pop())
            for v,(a,b) in zip(p,terms):
                self.pairs[v].extend(zip(a.contiguous().split(ks,1),b.contiguous().split(ks,1)))
        del terms,a,b,x
        self.meter.mark('cotangents')
        grad=None
        for g,keys in zip(d.split(ks,1),inv.split(ks)):
            part=torch.ops.aten.embedding_dense_backward(g,keys[None],unique.numel(),-1,False)
            if grad is None:grad=part
            else:grad.add_(part)
        w.grad=torch.zeros_like(w).index_copy_(0,unique,grad)
        if hasattr(self.pool,'retain'):self.pool.include(unique)
        value,pending,create,coef=self.reduce(ps,w)
        if hasattr(self.pool,'bind'):
            self.pool.bind(pending,create,coef)
            self.commit(opt)
        else:
            def before(optimizer,args,kw):
                group=optimizer.param_groups[0]
                assert len(optimizer.param_groups)==len(group['params'])==1
                p=group['params'][0]
                create(p)
                assert p.grad is not None
            def after(optimizer,args,kw):
                optimizer.param_groups[0]['params'][0].grad=None
            a=opt.register_step_pre_hook(before)
            b=opt.register_step_post_hook(after)
            try:self.commit(opt)
            finally:
                a.remove()
                b.remove()
        assert not pending and not any(self.pairs.values())
        sched.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return dict(seconds=perf_counter()-start,lr=lr,next_lr=opt.param_groups[0]['lr'],input_tokens=ids.numel(),
            supervised=total,rows=unique.numel(),norm=float(value),losses=[float(v) for v in losses],
            allocated=[torch.cuda.max_memory_allocated()],reserved=[torch.cuda.max_memory_reserved()])
