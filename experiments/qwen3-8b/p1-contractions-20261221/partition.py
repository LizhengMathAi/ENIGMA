"""Group free rows only on calibrated layouts, independently for the two contractions."""
import torch
def groups(ks,m,n,tr):
    # A subset of names in the discovery grid has matching products for
    # both the transposed and direct operand. Index by dimensions alone.
    if m==1024:
        if not tr:return []
        return [[i for i,k in enumerate(ks) if k<=35 or (k>=67 and k!=81)]]
    if (m==12288 and not tr) or (n==12288 and tr):
        return [[i for i,k in enumerate(ks) if 32<=k<=64]]
    target=[i for i,k in enumerate(ks) if k<=54 or k>=85]
    if sum(ks[i] for i in target)>512:
        return [target[::2],target[1::2]]
    return [target]

def program(ks,m,n,tr):
    group=groups(ks,m,n,tr)
    seen=set()
    order=[]
    unpack=[None]*len(ks)
    for g in group:
        size=sum(ks[i] for i in g)
        pad=0
        if m==1024:pad=(384 if size<384 else 1152)-size
        elif m==12288 and not tr or n==12288 and tr:
            pad=0
        else:pad=(384 if size<=384 else 512)-size
        assert pad>=0,(m,n,tr,size,ks)
        assert not seen.intersection(g)
        for j,index in enumerate(g):unpack[index]=(len(order),j)
        seen.update(g)
        order.append((g,pad,[ks[i] for i in g]))
    for i in range(len(ks)):
        if i not in seen:
            unpack[i]=(len(order),0)
            order.append(([i],0,[ks[i]]))
    return order,unpack

def project(xs,w,program):
    order,unpack=program
    results=[]
    for ids,pad,parts in order:
        if len(ids)==1:
            results.append((xs[ids[0]]@w,))
        else:
            x=torch.cat([xs[i] for i in ids],1)
            if pad:x=torch.nn.functional.pad(x,(0,0,0,pad))
            z=x@w
            if pad:z=z[:,:-pad]
            results.append(z.split(parts,1))
    return [results[a][b] for a,b in unpack]

def local(idx,dst,inp):
    import os,hashlib,json
    data=json.loads(inp.read_text())
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    torch.manual_seed(42)
    m,n=[(4096,4096),(12288,4096),(4096,12288),(1024,4096)][idx]
    w=torch.randn(m,n,dtype=torch.bfloat16,device='cuda')
    rows=[]
    for offset in [48,64]:
        ks=[len(data[f'S{k}']['ids']) for k in range(offset,offset+16)]
        for tr,mat in enumerate([w.T,w]):
            plan=program(ks,m,n,tr)
            xs=[torch.randn((1,k,mat.shape[0]),device='cuda',dtype=w.dtype) for k in ks]
            ref=lambda:[x@mat for x in xs]
            test=lambda:project(xs,mat,plan)
            old,new=ref(),test()
            mismatch=[int((a.view(torch.int16)!=b.view(torch.int16)).sum()) for a,b in zip(old,new)]
            times=[]
            for call in (ref,test):
                a,b=[torch.cuda.Event(enable_timing=True) for _ in (0,1)]
                a.record()
                for _ in range(10):call()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b)/10)
            row=dict(offset=offset,tr=tr,diff=mismatch,ms=times,sizes=[sum(z)+p for i,p,z in plan[0] if len(z)>1])
            print(m,n,offset,tr,row['sizes'],mismatch,times,flush=True)
            rows.append(row)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    with dst.open('x') as f:json.dump(dict(source=sha(Path(__file__)),inputs=sha(inp),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                torch=torch.__version__,m=m,n=n,rows=rows),f,indent=2)
if __name__=='__main__':
    from pathlib import Path
    import sys
    local(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
