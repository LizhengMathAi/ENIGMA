"""Reindex the global sum of squares across ragged tensor boundaries, without packing gradients."""
import numpy as np
import torch
import triton
import triton.language as tl
from update import clip


@triton.jit
def _squares(Ptr, Owner, Offset, Size, Out, BF:tl.constexpr, BLOCK:tl.constexpr, SCALED:tl.constexpr):
    b=tl.program_id(0)
    i=tl.load(Owner+b)
    start=tl.load(Offset+b)
    end=tl.load(Size+i)
    a=tl.load(Ptr+i)
    if BF:
        p=a.to(tl.pointer_type(tl.bfloat16))
    else:
        p=a.to(tl.pointer_type(tl.float32))
    j=start+tl.arange(0,BLOCK)
    x=tl.load(p+j,mask=j<end,other=0.).to(tl.float32)
    if SCALED:
        s=tl.max(tl.abs(x),axis=0)
        # Neutral zero block; use unit divisor for infinities to preserve inf and NaN.
        divisor=tl.where((s>0.) & (s<float("inf")),s,1.)
        y=x/divisor
        tl.store(Out+b,tl.sum(y*y,axis=0))
        tl.store(Out+tl.num_programs(0)+b,divisor)
    else:
        tl.store(Out+b,tl.sum(x*x,axis=0))


class FlatClip:
    def __init__(self,kind='flat'):
        assert kind in ('flat','mix','scaled')
        self.kind=kind
        self.grids={}

    def partial(self,gs):
        block=4096
        typ=gs[0].dtype
        sizes=tuple(g.numel() for g in gs)
        key=typ,gs[0].device,sizes
        if key not in self.grids:
            lengths=np.array(sizes,dtype=np.int64)
            assert min(sizes)>0 and max(sizes)<2**31-block
            counts=(lengths+block-1)//block
            owner=np.repeat(np.arange(len(gs)),counts)
            offsets=(np.arange(len(owner))-np.repeat(counts.cumsum()-counts,counts))*block
            self.grids[key]=tuple(torch.as_tensor(a,dtype=torch.int32,device=gs[0].device)
                                  for a in (owner,offsets,lengths))
        own,off,size=self.grids[key]
        # The allocation can change on every call. Do not cache addresses.
        ptr=torch.tensor([g.data_ptr() for g in gs],dtype=torch.int64,device=gs[0].device)
        scaled=self.kind=="scaled"
        out=torch.empty(own.numel()*(2 if scaled else 1),device=gs[0].device,dtype=torch.float32)
        _squares[(own.numel(),)](ptr,own,off,size,out,typ==torch.bfloat16,block,scaled)
        if scaled:
            q,s=out.chunk(2)
            scale=s.double().max()
            return (q.double()*(s.double()/scale).square()).sum()*scale.square()
        return out.sum(dtype=torch.float64)

    def norm(self,gs):
        assert gs and all(g.is_cuda and g.device==gs[0].device and g.layout==torch.strided
                          and g.dtype in (torch.float32,torch.bfloat16) for g in gs)
        groups={}
        for g in gs:
            groups.setdefault(g.dtype,[]).append(g.contiguous())
        with torch.cuda.device(gs[0].device):
            sq=sum(self.partial(v) for v in groups.values())
        result=sq.sqrt().float()
        if self.kind=='mix':
            result=(result+clip._get_total_norm(gs,foreach=True))*.5
        return result

    @torch.no_grad()
    def __call__(self,ps):
        norm=self.norm([p.grad for p in ps if p.grad is not None])
        clip._clip_grads_with_norm_(ps,1.,norm,True)
        return norm


class Audit:
    """Both alternative paths and independent FP64 arithmetic use the same raw gradients."""
    def __init__(self):
        self.graph=FlatClip()
        self.rows=[]

    @torch.no_grad()
    def __call__(self,ps):
        gs=[p.grad for p in ps]
        first=clip._get_total_norm(gs,foreach=True)
        alt=self.graph.norm(gs)
        pair=(first+alt)*.5
        exact=torch.stack([g.double().square().sum() for g in gs]).sum().sqrt()
        row={k:float(v) for k,v in [('upstream',first),('flat',alt),('mix',pair),('fp64',exact)]}
        for k in ('upstream','flat','mix'):
            row[k+'_abs']=abs(row[k]-row['fp64'])
            row[k+'_coefficient']=min(1.,1./(row[k]+1e-6))
        self.rows.append(row)
        print('audit',row)
        return clip.clip_grad_norm_(ps,1.,foreach=True)


if __name__=='__main__':
    import sys
    from update import Feed,model,optimizer,step,save,RUN,os,Path,digest
    from plans import prepare
    n=int(sys.argv[1])
    mode=sys.argv[2]
    net=prepare(model(),mode)
    ps=list(net.parameters())
    feed=Feed(n,sys.argv[3])
    opt,lr=optimizer(ps,feed.offset)
    audit=Audit()
    rows=[]
    for i in range(2):
        rows.append(step(net,ps,opt,lr,feed,i,audit))
        save(RUN/f'norm-{n}-{sys.argv[3]}.json',dict(frames=n,case=sys.argv[3],source=digest(Path(__file__)),
             mode=mode,steps=rows,norms=audit.rows,gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
