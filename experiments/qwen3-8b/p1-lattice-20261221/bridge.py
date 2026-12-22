"""Keep the prefix operator intact, substitute both cotangent contractions on its support."""
import torch
from lattice import forward,sweep

class Pull(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,cfg):
        y,l,*_=forward(q,k,v)
        ctx.save_for_backward(q,k,v,y,l)
        ctx.cfg=cfg
        return y
    @staticmethod
    def backward(ctx,g):
        q,k,v,o,l=ctx.saved_tensors
        return *sweep(q,k,v,g,o,l,config=ctx.cfg),None

def install(config=((64,64,4,1),(64,64,4,1))):
    import support
    native=support.lower
    def lower(q,k,v):
        if q.shape[2]<512:return native(q,k,v)
        return Pull.apply(q,k,v,config)
    support.lower=lower
