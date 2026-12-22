"""Keep the native running sum for long summands, append a short suffix before clipping."""
from types import MethodType
import torch
from collect import Pair
from append import append,record
import update

class Suffix:
    def __init__(self,base,meter):
        self.pairs={}
        self.meter=meter
        def bind(m):
            bag=[]
            self.pairs[m.weight]=bag
            def linear(module,x):
                if x.shape[1]>128:
                    return torch.nn.functional.linear(x,module.weight)
                return Pair.apply(x,module.weight,bag)
            assert m.bias is None
            m.forward=MethodType(linear,m)
        bind(base.lm_head)
        for l in base.model.layers:
            a,p=l.self_attn,l.mlp
            for m in (a.q_proj,a.k_proj,a.v_proj,a.o_proj,p.gate_proj,p.up_proj,p.down_proj):bind(m)
        assert len(self.pairs)==253
    def step(self,net,base,opt,sched,records,compact):
        assert compact and len(records)==16
        assert all((len(r['ids'])<=128)==(sum(x!=-100 for x in r['labels'])+1<=128)==(i>=12) for i,r in enumerate(records))
        original=update.clip_grad_norm_
        @torch.no_grad()
        def reduce_before_clip(*args,**kwargs):
            self.meter.mark('short_products')
            plan=torch.tensor([record(bag,*p.shape) for p,bag in self.pairs.items()],dtype=torch.int64,device='cuda')
            for row,(p,bag) in zip(plan.unbind(),self.pairs.items()):
                assert p.grad is not None
                append(row,p.grad)
                bag.clear()
            self.meter.mark('appended')
            return original(*args,**kwargs)
        update.clip_grad_norm_=reduce_before_clip
        try:
            return update.update(net,base,opt,sched,records,compact)
        finally:
            update.clip_grad_norm_=original
