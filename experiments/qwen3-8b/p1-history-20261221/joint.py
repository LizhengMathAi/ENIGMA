"""Substitute the ordered sum into the state equations, never write the second gradient."""
import os,sys,json,hashlib,math
from pathlib import Path
import torch,triton
import triton.language as tl
from point import _q
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'p1-segments-20261221'))
import blocks

@triton.jit
def _joint(P,W,M1,M2,C,decay,step,root,M:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    block=tl.program_id(0)
    i=block//(N//BN)*BM+tl.arange(0,BM)
    j=block%(N//BN)*BN+tl.arange(0,BN)
    r=tl.arange(0,32)
    acc=tl.full((BM,BN),0.,tl.bfloat16)
    for s in range(16):
        a=tl.load(P+4*s).to(tl.pointer_type(tl.bfloat16))
        b=tl.load(P+4*s+1).to(tl.pointer_type(tl.bfloat16))
        count=tl.load(P+4*s+2).to(tl.int32)
        first=tl.load(P+4*s+3).to(tl.int32)
        part=tl.full((BM,BN),0.,tl.float32)
        for t in range((count+31)//32):
            z=tl.where(first>0,tl.where(t==0,first,t-1),t)*32+r
            x=tl.load(tl.multiple_of(a,16)+z[None,:]*M+i[:,None],z[None,:]<count,0.)
            y=tl.load(tl.multiple_of(b,16)+z[:,None]*N+j[None,:],z[:,None]<count,0.)
            part=tl.dot(x,y,part)
        acc=(acc.to(tl.float32)+part.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    off=i[:,None]*N+j[None,:]
    w=tl.load(W+off).to(tl.float32)
    m=tl.load(M1+off).to(tl.float32)
    v=tl.load(M2+off).to(tl.float32)
    g=_q(acc.to(tl.float32)*tl.load(C).to(tl.float32))
    mu=_q(tl.fma(g-m,0.1,m))
    var=_q(tl.fma(g*g,0.05,_q(0.95*v)))
    denom=_q(_q(tl.div_rn(_q(tl.sqrt_rn(var)),root))+1.0e-8)
    val=tl.fma(tl.div_rn(mu,denom),step,_q(w*decay))
    tl.store(W+off,val)
    tl.store(M1+off,mu)
    tl.store(M2+off,var)

def evaluate(p,w,m,v,c,lr,s,wd):
    M,N=w.shape
    assert M%64==N%64==0 and c.numel()==1 and c.dtype==torch.bfloat16
    assert all(t.is_contiguous() and t.dtype==c.dtype and t.shape==w.shape for t in (w,m,v))
    _joint[(M//64*N//64,)](p,w,m,v,c,1.-lr*wd,-lr/(1.-.9**s),math.sqrt(1.-.95**s),M,N,
                                64,64,num_stages=1,num_warps=4,enable_fp_fusion=False)

def test(dst,inp,index):
    from point import point
    torch.manual_seed(142)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    m,n=[(4096,4096),(12288,4096),(4096,12288),(1024,4096),(151936,4096)][index]
    data=json.loads(inp.read_text())
    def rnd(*s):return torch.randn(*s,device='cuda',dtype=torch.bfloat16)
    def diff(x,y):
        return sum(int((a.view(torch.int16)!=b.view(torch.int16)).sum()) for a,b in zip(x.split(2048),y.split(2048)))
    w=rnd(m,n).mul_(.02)
    opt=torch.optim.AdamW([w],lr=.0001,betas=(.9,.95),weight_decay=.1)
    a=w.clone()
    b=torch.zeros_like(a)
    d=torch.zeros_like(a)
    rows=[]
    for step,start in enumerate([48,64],1):
        examples=[data[f'S{k}'] for k in range(start,start+16)]
        ks=[1+sum(v!=-100 for v in r['labels']) if m==151936 else len(r['ids'])for r in examples]
        pairs=[(rnd(k,m).mul_(1.e-5),rnd(k,n).mul_(.05))for k in ks]
        p=torch.tensor(blocks.record(pairs,m,n),device='cuda')
        lr=[.0001,9.998959640946033e-05][step-1]
        opt.param_groups[0]['lr']=lr
        c=torch.tensor(1./[52.,40.25][step-1],dtype=torch.bfloat16,device='cuda')
        g=blocks.direct(p,m,n,64,64)
        torch._foreach_mul_([g],c)
        w.grad=g
        opt.step()
        evaluate(p,a,b,d,c,lr,step,.1)
        err=[diff(x,y)for x,y in zip([w,opt.state[w]['exp_avg'],opt.state[w]['exp_avg_sq']],[a,b,d])]
        ms=[]
        for fast in (False,True):
            temp=[torch.zeros_like(a)for _ in range(3)]
            def call():
                if fast:evaluate(p,*temp,c,lr,step,.1)
                else:
                    grad=blocks.direct(p,m,n,64,64)
                    torch._foreach_mul_([grad],c)
                    point(temp[0],grad,*temp[1:],lr,step,.1)
            call()
            u,z=[torch.cuda.Event(enable_timing=True)for _ in range(2)]
            u.record()
            for _ in range(6):call()
            z.record()
            z.synchronize()
            ms.append(u.elapsed_time(z)/6)
            del temp
        print(m,n,step,err,ms,flush=True)
        rows.append(dict(step=step,errors=err,ms=ms))
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    with dst.open('x') as f:json.dump(dict(code=sha(Path(__file__)),inputs=sha(inp),point=sha(ROOT/'point.py'),
        blocks=sha(Path(blocks.__file__)),device=os.environ['CUDA_VISIBLE_DEVICES'],m=m,n=n,rows=rows),f,indent=2)
if __name__=='__main__':test(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
