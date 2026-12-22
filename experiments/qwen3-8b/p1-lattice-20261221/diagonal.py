"""Recompute one shared denominator in each consumer, keeping PyTorch's rounding points."""
from pad import torch,rand,start,sha,sys,os,json,Path,time_ms
import triton,triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _div(x,y):
    return tl.inline_asm_elementwise('div.rn.f32 $0,$1,$2;', constraints='=f,f,f',args=[x,y],dtype=tl.float32,is_pure=True,pack=1)

@triton.jit
def _diag(X,V,G,Z,R,N,BACK:tl.constexpr,MODE:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+i,i<N,0.).to(tl.float32)
    v=tl.load(V+i,i<N,0.).to(tl.float32)
    den=1.+libdevice.exp(-x)
    f=_div(x,den).to(tl.bfloat16).to(tl.float32)
    if BACK:
        g=tl.load(G+i,i<N,0.).to(tl.float32)
        s=_div(tl.full((B,),1.,tl.float32),den)
        z=(g*v).to(tl.bfloat16).to(tl.float32)
        if MODE==0:r=tl.fma(x,1.-s,1.)
        else:r=1.+x*(1.-s)
        tl.store(Z+i,(z*s)*r,i<N)
        tl.store(R+i,g*f,i<N)
    else:
        tl.store(Z+i,f*v,i<N)

def diag(x,v,g=None,mode=0):
    assert x.shape==v.shape and x.dtype==v.dtype==torch.bfloat16 and x.is_contiguous() and v.is_contiguous()
    z=torch.empty_like(x)
    r=None
    if g is not None:
        assert g.is_contiguous() and g.dtype==x.dtype and g.shape==x.shape
        r=torch.empty_like(x)
    n=x.numel()
    _diag[(triton.cdiv(n,512),)](x,v,g,z,r,n,g is not None,mode,512,enable_fp_fusion=False)
    return (z,r)if r is not None else z

class Diag(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,v):
        ctx.save_for_backward(x,v)
        return diag(x,v)
    @staticmethod
    def backward(ctx,g):
        return diag(*ctx.saved_tensors,g.contiguous())

def install():
    import stash
    stash.Gate=Diag

def test(dst,inp,i):
    start(452+i)
    rows=[]
    for t in [0,56,607,1349,1669]:
        if t:x=rand(t,12288)
        else:
            x=torch.arange(-32768,32768,device='cuda',dtype=torch.int16).view(torch.bfloat16)
            x=x[torch.isfinite(x)].repeat(128,1)
        v,g=rand(*x.shape),rand(*x.shape)
        def ref():
            return (torch.nn.functional.silu(x)*v,torch.ops.aten.silu_backward(g*v,x),g*torch.nn.functional.silu(x))
        gold=ref()
        for mode in (0,1):
            def call():return (diag(x,v),*diag(x,v,g,mode))
            y=call()
            diff=[int((a.view(torch.int16)!=b.view(torch.int16)).sum()) for a,b in zip(gold,y)]
            row=dict(t=t,mode=mode,diff=diff,ms=[time_ms(fn,24)for fn in (ref,call)],elements=x.numel())
            if diff[1] and t:
                mask=gold[1]!=y[1]
                z=x[mask].double()
                s=z.sigmoid()
                true=g[mask].double()*v[mask].double()*s*(1.+z*(1.-s))
                row['rmse']=[float((a[1][mask].double()-true).square().mean().sqrt())for a in (gold,y)]
            rows.append(row)
            print(row,flush=True)
    with dst.open('x')as f:json.dump(dict(sources={k:sha(Path(__file__).with_name(k))for k in ('diagonal.py','pad.py')},
        seed=452+i,gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,rows=rows),f,indent=1)
if __name__=='__main__':test(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
