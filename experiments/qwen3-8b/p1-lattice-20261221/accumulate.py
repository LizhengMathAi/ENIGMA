"""Consume an ordered contraction in its owner's tile, preserving both BF16 boundaries."""
import triton,triton.language as tl
from pad import torch,rand,time_ms,sha,sys,os,json,Path,start,lengths

@triton.jit
def _consume(X,Y,C,K,M:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,
             BK:tl.constexpr,GROUP:tl.constexpr,TAIL:tl.constexpr):
    tile=tl.program_id(0)
    chunks:tl.constexpr=N//BN
    row=tile//(GROUP*chunks)*GROUP+tile%GROUP
    col=(tile//GROUP)%chunks
    i=row*BM+tl.arange(0,BM)
    j=col*BN+tl.arange(0,BN)
    r=tl.arange(0,BK)
    acc=tl.full((BM,BN),0.,tl.float32)
    if TAIL:
        z=K//BK*BK+r
        a=tl.load(X+z[None,:]*M+i[:,None],z[None,:]<K,0.)
        b=tl.load(Y+z[:,None]*N+j[None,:],z[:,None]<K,0.)
        acc=tl.dot(a,b)
    for t in range(K//BK):
        z=t*BK+r
        a=tl.load(X+z[None,:]*M+i[:,None])
        b=tl.load(Y+z[:,None]*N+j[None,:])
        acc=tl.dot(a,b,acc)
    if not TAIL:
        z=K//BK*BK+r
        a=tl.load(X+z[None,:]*M+i[:,None],z[None,:]<K,0.)
        b=tl.load(Y+z[:,None]*N+j[None,:],z[:,None]<K,0.)
        acc=tl.dot(a,b,acc)
    ptr=C+i[:,None]*N+j[None,:]
    old=tl.load(ptr)
    tl.store(ptr,old.to(tl.float32)+acc.to(tl.bfloat16).to(tl.float32))

def consume(a,b,c,cfg):
    bm,bn,bk,warps,stages,group,tail=cfg
    m,n=c.shape
    assert m%(group*bm)==n%bn==0 and all(x.is_contiguous() and x.dtype==torch.bfloat16 for x in (a,b,c))
    assert a.shape[-1]==m and b.shape[-1]==n and a.numel()//m==b.numel()//n
    _consume[(m//bm*n//bn,)](a,b,c,a.numel()//m,m,n,bm,bn,bk,group,tail,num_warps=warps,num_stages=stages)
    return c

def test(dst,inp,i):
    start(773)
    m,n=[(1024,4096),(12288,4096),(4096,12288),(4096,4096)][i]
    data=json.loads(inp.read_text())
    configs=[(128,128,32,4,3,8),(128,128,32,4,4,8),(128,128,32,8,4,8),(128,128,32,4,3,1),
             (64,128,32,4,4,8),(128,64,32,4,4,8),(128,128,32,4,5,8),(128,128,32,8,3,1)]
    rows=[]
    for t in [1669,1349,1280,607,1620,1536,1153]:
        a,b,c=rand(t,m),rand(t,n),rand(m,n)
        def ref():return c.add_(a.T@b)
        prior=c.clone()
        expected=ref().clone()
        native=time_ms(ref,12)
        row=dict(t=t,ms=native,choices=[])
        for cfg in configs:
            for tail in (True,False):
                spec=(*cfg,tail)
                def call():return consume(a,b,c,spec)
                try:
                    c.copy_(prior)
                    y=call()
                    diff=int((expected.view(torch.int16)!=y.view(torch.int16)).sum())
                    ms=time_ms(call,10) if not diff else None
                    row['choices'].append(dict(cfg=spec,diff=diff,ms=ms))
                except triton.runtime.errors.OutOfResources as exc:row['choices'].append(dict(cfg=spec,error=str(exc)))
        rows.append(row)
        print(t,native,sorted((v['ms'],v['cfg']) for v in row['choices']if v.get('ms'))[:2],flush=True)
    with dst.open('x')as f:json.dump(dict(sources={k:sha(Path(__file__).with_name(k))for k in ('accumulate.py','pad.py')},
        m=m,n=n,inputs=sha(inp),gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,rows=rows),f,indent=1)
if __name__=='__main__':test(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
