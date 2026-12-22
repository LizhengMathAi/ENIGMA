"""Frozen dispatch for measured sm_86 shapes. Unknown free axes keep the predecessor."""
from project import product,torch
from accumulate import consume
from fold import config
from types import MethodType

# Map (output width, contraction width, transpose) to the validated row sets.
MIDDLE=(1291,1317,1322,1349,1365,1400)
HIGH=(1540,1609,1614,1620,1658)
ALLOW={
    (12288,4096,True):(1041,)+MIDDLE+HIGH,
    (4096,12288,False):(810,821,840)+MIDDLE,
    (4096,12288,True):(607,810,821,840)+MIDDLE+(1658,),
    (12288,4096,False):(607,1041)+MIDDLE+HIGH,
    (4096,4096,True):(607,821)+MIDDLE+HIGH,
    (4096,4096,False):(607,810,821)+MIDDLE+(1658,1665,1669)}
CFG=(128,128,32,16,4,3)

class Ordered(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        ctx.save_for_backward(x,w)
        m,n=w.shape
        if x.shape[1] in ALLOW[m,n,True]:return product(x,w,True,CFG)
        return torch.nn.functional.linear(x,w)
    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors
        assert not torch.is_grad_enabled() and w.grad is not None
        m,n=w.shape
        dx=product(g.contiguous(),w,False,CFG) if g.shape[1] in ALLOW[n,m,False] else g.matmul(w)
        consume(g.contiguous(),x.contiguous(),w.grad,config(m))
        return dx,None

def install(base,recipe):
    def bind(m):
        prev=m.forward
        def linear(module,x):
            if x.shape[1]<512 or module.weight.grad is None:return prev(x)
            return Ordered.apply(x,module.weight)
        m.forward=MethodType(linear,m)
    for m in base.modules():
        if isinstance(m,torch.nn.Linear) and m.weight in recipe.pairs and (*m.weight.shape,True)in ALLOW:bind(m)
