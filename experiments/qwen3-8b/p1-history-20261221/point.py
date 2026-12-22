"""Coordinate-wise AdamW including explicit BF16 boundaries of the PyTorch foreach implementation."""
import torch,triton,math,os,json,hashlib
import triton.language as tl
from pathlib import Path

@triton.jit
def _q(x):
    return x.to(tl.bfloat16).to(tl.float32)

@triton.jit
def _update(W,G,M,V,decay,step,root,N,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    mask=i<N
    w=tl.load(W+i,mask,0.).to(tl.float32)
    m=tl.load(M+i,mask,0.).to(tl.float32)
    v=tl.load(V+i,mask,0.).to(tl.float32)
    g=tl.load(G+i,mask,0.).to(tl.float32)
    mu=_q(tl.fma(g-m,0.1,m))
    var=_q(tl.fma(g*g,0.05,_q(0.95*v)))
    denom=_q(_q(tl.div_rn(_q(tl.sqrt_rn(var)),root))+1.0e-8)
    val=tl.fma(tl.div_rn(mu,denom),step,_q(w*decay))
    tl.store(W+i,val,mask)
    tl.store(M+i,mu,mask)
    tl.store(V+i,var,mask)

def point(w,g,m,v,lr,s,wd):
    n=w.numel()
    assert all(x.is_contiguous() and x.numel()==n and x.dtype==torch.bfloat16 and x.is_cuda for x in (w,g,m,v))
    _update[(triton.cdiv(n,512),)](w,g,m,v,float(1.-lr*wd),float(-lr/(1.-.9**s)),
            float(math.sqrt(1.-.95**s)),n,512,num_warps=4,enable_fp_fusion=False)

def verify(dst,trial):
    torch.manual_seed(217+trial)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    def rand():return torch.randn((4096,4096),device='cuda',dtype=torch.bfloat16)
    w=rand()*.02
    wd=[.1,0.,.1,.1][trial]
    opt=torch.optim.AdamW([w],lr=1.e-4,betas=(.9,.95),eps=1.e-8,weight_decay=wd)
    m,v=torch.zeros_like(w),torch.zeros_like(w)
    s=[0,0,9,150][trial]
    if s:
        m=rand()*1.e-5
        v=rand().abs()*1.e-10
        opt.state[w]=dict(step=torch.tensor(float(s)),exp_avg=m,exp_avg_sq=v)
    rows=[]
    for i,lr in enumerate([.0001,9.998959640946033e-05,.00003,0.]):
        s+=1
        opt.param_groups[0]['lr']=lr
        g=rand()*[1.e-5,1.e-8,1.e-4,1.][trial]
        g[:15]=0.
        g[0]=-0.
        if i==2:g[16:35]*=1.e-3
        a,b,c=(k.clone() for k in (w,m,v))
        inp=[k.clone() for k in (w,m,v)]
        w.grad=g
        opt.step()
        m,v=[opt.state[w][k] for k in ('exp_avg','exp_avg_sq')]
        point(a,g,b,c,lr,s,wd)
        chk=[]
        for num,(x,y) in enumerate(zip([w,m,v],[a,b,c])):
            mask=x.view(torch.int16)!=y.view(torch.int16)
            row=dict(changed=int(mask.sum()),numerical=int((x!=y).sum()))
            if row['changed']:
                keys=mask.nonzero()[:4096]
                ix=tuple(keys.T)
                wo,mo,vo,gg=[j[ix].double()for j in [*inp,g]]
                mn=.9*mo+.1*gg
                vn=.95*vo+.05*gg.square()
                wn=(1.-lr*wd)*wo-lr*(mn/(1.-.9**s))/((vn/(1.-.95**s)).sqrt()+1.e-8)
                gold=(wn,mn,vn)[num]
                er=[(t[ix].double()-gold).abs() for t in (x,y)]
                row.update(checked=len(keys),closer=int((er[1]<er[0]).sum()),worse=int((er[1]>er[0]).sum()),
                    rmse=[float(e.square().mean().sqrt()) for e in er],
                    sample=[j[ix][:3].tolist()for j in [*inp,g,x,y]])
            chk.append(row)
        print(i,[j['changed']for j in chk],flush=True)
        rows.append(dict(index=s,lr=lr,checks=chk))
    with dst.open('x') as f:json.dump(dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        torch=torch.__version__,triton=triton.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        trial=trial,weight_decay=wd,rows=rows),f,indent=2)
if __name__=='__main__':
    import sys
    verify(Path(sys.argv[1]),int(sys.argv[2]))
