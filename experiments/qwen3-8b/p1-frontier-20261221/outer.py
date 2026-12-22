"""Ordered, separately rounded rank updates. The K axis is segmented by sample."""
import torch, triton
import triton.language as tl


@triton.jit
def _sweep(A,B,C,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
           BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    tile=tl.program_id(0)
    m=tile//(N//BN)*BM+tl.arange(0,BM)
    n=tile%(N//BN)*BN+tl.arange(0,BN)
    r=tl.arange(0,BK)
    state=tl.full((BM,BN),0.,tl.bfloat16)
    for s in range(16):
        part=tl.full((BM,BN),0.,tl.float32)
        for j in tl.static_range(K//BK):
            k=s*K+j*BK+r
            a=tl.load(A+k[None,:]*M+m[:,None])
            b=tl.load(B+k[:,None]*N+n[None,:])
            part=tl.dot(a,b,part)
        p=part.to(tl.bfloat16)
        state=(state.to(tl.float32)+p.to(tl.float32)).to(tl.bfloat16)
    tl.store(C+m[:,None]*N+n[None,:],state)


def sweep(a,b,bm=128,bn=128,bk=32,warps=4,stages=2):
    s,k,m=a.shape
    n=b.shape[-1]
    assert s==16 and b.shape[:2]==(s,k) and m%bm==n%bn==k%bk==0
    assert a.is_contiguous() and b.is_contiguous()
    c=a.new_empty((m,n))
    _sweep[(m//bm*n//bn,)](a,b,c,m,n,k,bm,bn,bk,num_warps=warps,num_stages=stages)
    return c


def probe(args):
    import json,hashlib
    from pathlib import Path
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    lengths=[35,31,34,32,34,32,33,54,34,41,70,75,73,69,81,67]
    rows=[]
    for m,n in [(4096,4096),(12288,4096),(4096,12288),(1024,4096)]:
        a,b=[torch.randn((16,96,t),device='cuda',dtype=torch.bfloat16) for t in (m,n)]
        for i,k in enumerate(lengths):
            a[i,k:].zero_()
            b[i,k:].zero_()
        def base():
            p=None
            for i,k in enumerate(lengths):
                part=a[i,:k].t()@b[i,:k]
                if p is None:p=part
                else:p.add_(part)
            return p
        ref=base()
        for config in [None,(128,128,32,4,2),(128,64,32,4,2),(64,128,32,4,2),(128,128,16,4,2),(128,128,32,8,2)]:
            op=base if config is None else lambda:sweep(a,b,*config)
            v=op()
            miss=int((ref.view(torch.int16)!=v.view(torch.int16)).sum())
            bgn,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            bgn.record()
            for _ in range(5):op()
            end.record()
            end.synchronize()
            row=dict(m=m,n=n,cfg=config,different=miss,ms=bgn.elapsed_time(end)/5)
            print(row,flush=True)
            rows.append(row)
    with open(args,'x') as f:
        json.dump(dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                       torch=torch.__version__,triton=triton.__version__,lengths=lengths,rows=rows),f,indent=2)

if __name__=='__main__':
    import sys
    probe(sys.argv[1])
