"""Flatten the variable inner loops into a segmented sequence of partial contractions."""
import torch,triton,os,sys,json,hashlib
from pathlib import Path
import triton.language as tl
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'p1-segments-20261221'))
import blocks

@triton.jit
def _tiles(P,C,M:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    bid=tl.program_id(0)
    i=bid//(N//BN)*BM+tl.arange(0,BM)
    j=bid%(N//BN)*BN+tl.arange(0,BN)
    r=tl.arange(0,32)
    acc=tl.full((BM,BN),0.,tl.bfloat16)
    d=tl.full((BM,BN),0.,tl.float32)
    for t in range(tl.load(P).to(tl.int32)):
        a=tl.load(P+4*t+1).to(tl.pointer_type(tl.bfloat16))
        b=tl.load(P+4*t+2).to(tl.pointer_type(tl.bfloat16))
        length=tl.load(P+4*t+3).to(tl.int32)
        end=tl.load(P+4*t+4).to(tl.int32)
        u=tl.load(tl.multiple_of(a,16)+r[None,:]*M+i[:,None],r[None,:]<length,0.)
        v=tl.load(tl.multiple_of(b,16)+r[:,None]*N+j[None,:],r[:,None]<length,0.)
        d=tl.dot(u,v,d)
        if end!=0:
            acc=(acc.to(tl.float32)+d.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            d=tl.full((BM,BN),0.,tl.float32)
    tl.store(C+i[:,None]*N+j[None,:],acc)

def encode(pairs,m,n):
    plan=blocks.record(pairs,m,n)
    rows=[]
    for t in range(0,len(plan),4):
        a,b,k,first=plan[t:t+4]
        order=list(range((k+31)//32))
        if first:order=[order.pop(first)]+order
        for i,j in enumerate(order):
            rows.extend((a+j*64*m,b+j*64*n,min(32,k-32*j),int(i+1==len(order))))
    return [len(rows)//4]+rows

def generate(p,m,n,stages):
    c=torch.empty((m,n),device='cuda',dtype=torch.bfloat16)
    _tiles[(m//64*n//64,)](p,c,m,n,64,64,num_stages=stages,num_warps=4)
    return c

def test(index,inp,dst):
    torch.manual_seed(642)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    m,n=[(4096,4096),(12288,4096),(4096,12288),(1024,4096),(151936,4096)][index]
    data=json.loads(inp.read_text())
    def rnd(*s):return torch.randn(*s,device='cuda',dtype=torch.bfloat16)
    rows=[]
    for offset in (48,64):
        records=[data[f'S{i}']for i in range(offset,offset+16)]
        ks=[1+sum(v!=-100 for v in r['labels']) if m==151936 else len(r['ids']) for r in records]
        pairs=[(rnd(k,m),rnd(k,n)) for k in ks]
        p=torch.tensor(encode(pairs,m,n),device='cuda')
        q=torch.tensor(blocks.record(pairs,m,n),device='cuda')
        expected=None
        for a,b in pairs:
            if expected is None:expected=a.T@b
            else:expected.add_(a.T@b)
        for s in [0,1,2,3]:
            def call():return generate(p,m,n,s) if s else blocks.direct(q,m,n,64,64)
            diffs=[]
            debug=None
            for rep in range(4):
                x=call()
                miss=x.view(torch.int16)!=expected.view(torch.int16)
                diffs.append(int(miss.sum()))
                if diffs[-1] and not debug:
                    mask=miss.flatten()
                    for start in range(0,mask.numel(),2**21):
                        z=mask[start:start+2**21].nonzero().flatten()[:4096]+start
                        if len(z):break
                    i,j=z//n,z%n
                    gold=sum((a[:,i].double()*b[:,j].double()).sum(0)for a,b in pairs)
                    err=[(a[i,j].double()-gold).abs()for a in (expected,x)]
                    debug=dict(count=len(i),closer=int((err[1]<err[0]).sum()),worse=int((err[1]>err[0]).sum()))
            u,v=[torch.cuda.Event(enable_timing=True)for _ in range(2)]
            u.record()
            for i in range(8):call()
            v.record()
            v.synchronize()
            row=dict(offset=offset,stages=s,errors=diffs,ms=u.elapsed_time(v)/8,fp64=debug)
            print(row,flush=True)
            rows.append(row)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    with dst.open('x') as f:json.dump(dict(code=sha(Path(__file__)),inputs=sha(inp),blocks=sha(Path(blocks.__file__)),
        device=os.environ['CUDA_VISIBLE_DEVICES'],m=m,n=n,rows=rows),f,indent=2)
if __name__=='__main__':test(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
