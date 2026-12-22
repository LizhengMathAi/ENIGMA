"""An ordered sum of products of unequal length. Each pair owns its row domain."""
import torch,triton
import triton.language as tl

def start(m,n,k):
    assert 0<k<=128
    if k%32==0:return 0
    if m==151936:return 0 if k<=47 else k//32
    if m==1024:return k//32
    if n==4096 and (k<=56 or (m==4096 and k<64)):return 0
    return k//32

@triton.jit
def _direct(P,C,M:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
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
    tl.store(C+i[:,None]*N+j[None,:],acc)

def record(pairs,m,n):
    plan=[]
    assert len(pairs)==16
    for a,b in pairs:
        k=a.numel()//m
        assert a.is_contiguous() and b.is_contiguous()
        u,v=a.data_ptr(),b.data_ptr()
        assert a.numel()==k*m and b.numel()==k*n and u%32==v%32==0
        plan.extend((u,v,k,start(m,n,k)))
    return plan

def direct(p,m,n,bm=128,bn=64):
    assert m%bm==n%bn==0 and p.dtype==torch.int64 and p.numel()==64
    c=torch.empty((m,n),dtype=torch.bfloat16,device='cuda')
    _direct[(m//bm*n//bn,)](p,c,m,n,bm,bn,num_stages=1,num_warps=4)
    return c

def test(dst,inp,index):
    import hashlib,os,json
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    m,n=[(4096,4096),(12288,4096),(4096,12288),(151936,4096),(1024,4096)][index]
    data=json.loads(inp.read_text())
    rows=[]
    for offset in [48,64]:
        examples=[data['S'+str(k)] for k in range(offset,offset+16)]
        ks=[sum(t!=-100 for t in r['labels'])+1 if m==151936 else len(r['ids']) for r in examples]
        pairs=[tuple(torch.randn((k,d),dtype=torch.bfloat16,device='cuda') for d in (m,n)) for k in ks]
        def ref():
            c=None
            for a,b in pairs:
                y=a.T@b
                if c is None:c=y
                else:c.add_(y)
            return c
        expected=ref()
        p=torch.tensor(record(pairs,m,n),device='cuda')
        for config in [None,(128,64),(64,128),(128,128),(64,64)]:
            call=ref if config is None else lambda:direct(p,m,n,*config)
            c=call()
            err=int((c.view(torch.int16)!=expected.view(torch.int16)).sum())
            a,b=[torch.cuda.Event(enable_timing=True) for _ in (0,1)]
            a.record()
            for _ in range(4):call()
            b.record()
            b.synchronize()
            row=dict(offset=offset,block=config,diff=err,ms=a.elapsed_time(b)/4)
            print(m,n,row,flush=True)
            rows.append(row)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    with dst.open('x') as f:json.dump(dict(source=sha(Path(__file__)),inputs=sha(inp),torch=torch.__version__,
       gpu=os.environ['CUDA_VISIBLE_DEVICES'],m=m,n=n,rows=rows),f,indent=2)
if __name__=='__main__':
    import sys
    from pathlib import Path
    test(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
