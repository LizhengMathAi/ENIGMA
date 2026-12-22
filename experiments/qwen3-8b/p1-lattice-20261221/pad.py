"""Find row extensions whose actual contraction still agrees on every retained bit."""
import sys,os,json,hashlib,torch,statistics
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def time_ms(fn,n=6):
    fn()
    a,b=[torch.cuda.Event(enable_timing=True)for _ in (0,1)]
    a.record()
    for _ in range(n):fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)/n

def lengths(data):
    return sorted(len(r['ids']) for k,r in data.items() if k.startswith('M'))[:24]

def start(seed):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
def rand(*s):return torch.randn(s,device='cuda',dtype=torch.bfloat16)

def run(dst,inp,i):
    start(342)
    m,n=[(4096,4096),(12288,4096),(4096,12288),(1024,4096)][i]
    w=rand(m,n)
    rows=[]
    for t in sorted(set(lengths(json.loads(inp.read_text())))):
        a,b=rand(1792,m),rand(1792,n)
        a[t:].zero_()
        b[t:].zero_()
        for op in ('x','y','z'):
            def call(k):
                if op=='x':return (b[:k]@w.T)[:t]
                if op=='y':return (a[:k]@w)[:t]
                return a[:k].T@b[:k]
            ref=call(t)
            sizes=sorted({t,*[((t+x-1)//x)*x for x in (16,32,64,128,256)]})
            times={}
            for k in sizes:
                u=call(k)
                changed=int((u.view(torch.int16)!=ref.view(torch.int16)).sum())
                check=None
                if changed:
                    r,c=0,0
                    f,g={'x':(b,w.T),'y':(a,w),'z':(a.T,b)}[op]
                    truth=f[:128].double()@g[:,:128].double()
                    check=[float((v[:128,:128].double()-truth).square().mean()) for v in (ref,u)]
                times[k]=dict(diff=changed,mse128=check,ms=[])
            for order in [sizes,sizes[::-1],sizes]:
                for k in order:times[k]['ms'].append(time_ms(lambda:call(k)))
            rows.append(dict(t=t,op=op,times=times))
        print(t,flush=True)
    with dst.open('x') as f:json.dump(dict(code=sha(Path(__file__)),inputs=sha(inp),gpu=os.environ['CUDA_VISIBLE_DEVICES'],m=m,n=n,torch=torch.__version__,rows=rows),f,indent=1)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
