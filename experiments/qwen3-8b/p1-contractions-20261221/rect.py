"""Two free axes are independent. A column partition changes feasible row equivalence classes."""
import torch
import partition

def program(ks,m,n,tr):
    k,o=(m,n) if tr else (n,m)
    if m==1024:return None,partition.program(ks,m,n,tr)
    bins=[]
    def add(pred,length,d):
        ids=[i for i,v in enumerate(ks) if pred(v)]
        if not ids:return
        parts=[ks[i] for i in ids]
        pad=length-sum(parts)
        assert pad>=0 and o%d==0
        bins.append((ids,parts,pad,d))
    small=sum(ks)==795
    if o==12288:
        add(lambda v:32<=v<=64,384 if small else 480,o)
        add(lambda v:67<=v<=128,640 if small else 672,4096)
    elif k==o==4096:
        add(lambda v:v<=54 or v>=85,384 if small else 832,4096)
        add(lambda v:62<=v<=81,576,2048)
    else:
        assert o==4096 and k==12288
        add(lambda v:v<=54 or v>=85,384 if small else 768,4096)
        if tr:add(lambda v:62<=v<=81,448,1024)
    seen=[i for ids,_,_,_ in bins for i in ids]
    assert len(seen)==len(set(seen))
    for i,v in enumerate(ks):
        if i not in seen:bins.append(([i],[v],0,o))
    return bins,None

def project(xs,w,plan):
    bins,old=plan
    if bins is None:return partition.project(xs,w,old)
    out=[None]*len(xs)
    for ids,parts,pad,d in bins:
        if len(ids)==1:out[ids[0]]=xs[ids[0]]@w
        else:
            x=torch.cat([xs[i] for i in ids],1)
            if pad:x=torch.nn.functional.pad(x,(0,0,0,pad))
            z=(x@w if d==w.shape[1] else torch.cat([x@q for q in w.split(d,1)],-1))
            if pad:z=z[:,:-pad]
            for i,y in zip(ids,z.split(parts,1)):out[i]=y
    return out

def install():
    import grouped_rows
    grouped_rows.program=program
    grouped_rows.project=project

def test(out,inp,i):
    import os,json,hashlib
    torch.manual_seed(144)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    m,n=[(4096,4096),(12288,4096),(4096,12288)][i]
    data=json.loads(inp.read_text())
    w=torch.randn(m,n,dtype=torch.bfloat16,device='cuda')
    rows=[]
    for start in (48,64):
        ks=[len(data[f'S{j}']['ids']) for j in range(start,start+16)]
        for tr,mat in enumerate((w.T,w)):
            xs=[torch.randn(1,t,mat.size(0),device='cuda',dtype=w.dtype)for t in ks]
            original=[x@mat for x in xs]
            ms=[]
            for variant in (partition,sys.modules[__name__]):
                plan=variant.program(ks,m,n,tr)
                def call():return variant.project(xs,mat,plan)
                y=call()
                a,b=[torch.cuda.Event(enable_timing=True)for _ in range(2)]
                a.record()
                for _ in range(12):call()
                b.record()
                b.synchronize()
                ms.append(a.elapsed_time(b)/12)
            diff=[int((u.view(torch.int16)!=v.view(torch.int16)).sum()) for u,v in zip(original,y)]
            print(start,tr,diff,ms,flush=True)
            rows.append(dict(start=start,tr=tr,ms=ms,diff=diff,plan=plan))
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    with out.open('x') as f:json.dump(dict(m=m,n=n,rows=rows,inputs=sha(inp),code=sha(Path(__file__)),
            torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES']),f,indent=2)
if __name__=='__main__':
    import sys
    from pathlib import Path
    test(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
