"""Compare ordered dense products, for both choices of the free output axis."""
from pad import torch,rand,start,sha,sys,os,json,Path,time_ms,lengths
import triton,triton.language as tl

@triton.jit
def _product(X,W,Y,T,N:tl.constexpr,K:tl.constexpr,TR:tl.constexpr,B:tl.constexpr,C:tl.constexpr,
             A:tl.constexpr,G:tl.constexpr):
    tile=tl.program_id(0)
    cnt=tl.cdiv(T,B)
    width:tl.constexpr=N//C
    start=tile//(width*G)*G
    active=tl.minimum(G,cnt-start)
    ib=start+tile%(G*width)%active
    jb=tile%(G*width)//active
    i=ib*B+tl.arange(0,B)
    j=jb*C+tl.arange(0,C)
    r=tl.arange(0,A)
    acc=tl.full((B,C),0.,tl.float32)
    for block in range(K//A):
        z=r+block*A
        x=tl.load(X+(i%T)[:,None]*K+z[None,:])
        if TR:w=tl.load(W+j[None,:]*K+z[:,None])
        else:w=tl.load(W+z[:,None]*N+j[None,:])
        acc=tl.dot(x,w,acc)
    tl.store(Y+i[:,None]*N+j[None,:],acc,i[:,None]<T)

def product(x,w,tr,cfg):
    b,c,a,g,warps,stages=cfg
    t=x.shape[-2]
    n,k=w.shape if tr else w.T.shape
    assert x.numel()==k*t and x.shape[-1]==k and w.is_contiguous() and x.is_contiguous()
    assert x.dtype==w.dtype==torch.bfloat16 and n%c==k%a==0
    y=x.new_empty((*x.shape[:-1],n))
    _product[(triton.cdiv(t,b)*(n//c),)](x,w,y,t,n,k,tr,b,c,a,g,num_warps=warps,num_stages=stages)
    return y

def check(dst,inp,i):
    start(452)
    m,n=[(1024,4096),(12288,4096),(4096,12288),(4096,4096)][i]
    rows=[]
    w=rand(m,n)
    configs=[(128,128,32,g,4,s) for g in (1,4,8,16) for s in (3,4)]
    configs+=[(64,128,32,8,4,4),(128,64,32,8,4,4),(128,128,32,8,8,4)]
    for tr in (True,False):
        for t in [1669,1349,607,1317,1620,1536,1153,1658]:
            x=rand(t,n if tr else m)
            def ref():return x@w.T if tr else x@w
            gold=ref()
            row=dict(t=t,tr=tr,options=[],native=[])
            for cfg in configs:
                def work():return product(x,w,tr,cfg)
                out=work()
                diff=int((gold.view(torch.int16)!=out.view(torch.int16)).sum())
                row['options'].append(dict(cfg=cfg,diff=diff,ms=[]))
            for order in (row['options'],row['options'][::-1]):
                row['native'].append(time_ms(ref,10))
                for a in order:
                    if not a['diff']:a['ms'].append(time_ms(lambda:product(x,w,tr,a['cfg']),10))
            opts=sorted((sum(a['ms'])/2,a['cfg']) for a in row['options']if a['ms'])
            print(tr,t,sum(row['native'])/2,opts[:1],flush=True)
            rows.append(row)
    with dst.open('x')as f:json.dump(dict(sources={k:sha(Path(__file__).with_name(k))for k in ('project.py','pad.py')},
        m=m,n=n,inputs=sha(inp),gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,rows=rows),f,indent=1)
if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
