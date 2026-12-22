"""Rebuild a diagonal plus rank-one pullback from the original BF16 vector."""
import torch
from types import MethodType


class RankOne(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,g,eps):
        assert x.dtype == g.dtype == torch.bfloat16
        f = x.float()
        r = torch.rsqrt(f.square().mean(-1,keepdim=True)+eps)
        ctx.save_for_backward(x,g,r)
        return g * (f*r).to(x.dtype)

    @staticmethod
    def backward(ctx,y):
        x,g,r = ctx.saved_tensors
        f = x.float()
        a = (g*y).float()
        dg = (y*(f*r).to(x.dtype)).sum_to_size(g.shape)
        dr = (a*f).sum(-1,keepdim=True)
        du = (dr * -0.5) * r.pow(3)
        dx = a*r + (du/x.shape[-1])*(2*f)
        return dx.to(x.dtype),dg,None


class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u,v):
        ctx.save_for_backward(u,v)
        return torch.nn.functional.silu(u)*v

    @staticmethod
    def backward(ctx,y):
        u,v=ctx.saved_tensors
        return torch.ops.aten.silu_backward(y*v,u), y*torch.nn.functional.silu(u)


def project(m,x):
    return m.down_proj(Gate.apply(m.gate_proj(x),m.up_proj(x)))


def normalize(m,x):
    return RankOne.apply(x,m.weight,m.variance_epsilon)


def install(base,gate):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    norms = [m for m in base.modules() if isinstance(m,Qwen3RMSNorm)]
    assert len(norms)==145
    for m in norms:
        m.forward = MethodType(normalize,m)
    if gate:
        for layer in base.model.layers:
            layer.mlp.forward=MethodType(project,layer.mlp)


def test(dst):
    import json,hashlib
    from pathlib import Path
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(142)
    log=[]
    for t in [31,65,128,939,1669]:
        for h,w in [(1,4096),(8,128),(32,128)]:
            x = torch.randn(1,t,h,w,device='cuda',dtype=torch.bfloat16,requires_grad=True)
            g = torch.randn(w,device='cuda',dtype=x.dtype,requires_grad=True)
            y = torch.randn_like(x)
            f = x.float()
            o = g * (f * torch.rsqrt(f.pow(2).mean(-1,keepdim=True)+1.e-6)).bfloat16()
            p = RankOne.apply(x,g,1.e-6)
            a,b=[(z,*torch.autograd.grad(z,(x,g),y)) for z in (o,p)]
            row = [t,h,w,*[int((u.view(torch.int16)!=v.view(torch.int16)).sum()) for u,v in zip(a,b)]]
            log.append(row)
    record = dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=torch.__version__,
                  shape_output_dx_dg=log,device=torch.cuda.get_device_name())
    print(log)
    with open(dst,'x') as f:
        json.dump(record,f,indent=2)


if __name__=='__main__':
    import sys
    test(sys.argv[1])
