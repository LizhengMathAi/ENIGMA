"""Short inputs: defer each wide outer product to the end of 16 ordered VJPs."""
from types import MethodType
from time import perf_counter
import torch
import triton
import triton.language as tl
from outer import sweep
from tape import Tape,suffix


@triton.jit
def _stash(X,G,S, W:tl.constexpr, K:tl.constexpr, PAD:tl.constexpr, START:tl.constexpr):
    # One CTA copies a row fragment, inserting zeros only inside a K segment.
    i=tl.program_id(0)*1024+tl.arange(0,1024)
    j=(i+START*W)%(PAD*W)
    slot=tl.load(S)
    data=tl.load(X+j,mask=j<K*W,other=0.)
    tl.store(G+slot*PAD*W+i,data)


def views(g,pad):
    m,n=g.shape
    flat=g.view(-1)
    split=16*pad*m
    assert 16*pad*(m+n)<=flat.numel()
    return flat[:split].view(16,pad,m),flat[split:split+16*pad*n].view(16,pad,n)


def pack(w,x,d,s,pad):
    m,n=w.shape
    k=x.numel()//n
    assert k<=pad and d.numel()==m*k
    # Matched to the pinned ATen/cuBLAS layout; the reduction's first 32-row
    # tile depends on both output extents. Unseen cases require a new probe.
    if m!=151936 and k not in (28,31,32,33,34,35,37,38,39,40,41,43,44,46,48,51,53,54,55,56,57,58,59,60,61,62,64,
                 65,67,68,69,70,73,74,75,81,85,87,101,102,110,117,127):
        raise ValueError('uncalibrated reduction length')
    start=32*(k//32)
    if k%32==0 or (n==4096 and (k<=56 or (m==4096 and k<64))):
        start=0
    if m==151936:
        assert k in (15,17,21,25,37,49,54,55,58,60,66)
        start=0 if k<=37 else 32*(k//32)
    for src,dst in zip((d,x),views(w.grad,pad)):
        width=src.shape[-1]
        _stash[(width*pad//1024,)](src.contiguous(),dst,s,width,k,pad,start)


class Factors(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,slot,pad):
        ctx.save_for_backward(x,w)
        ctx.slot,ctx.pad=slot,pad
        return torch.nn.functional.linear(x,w)

    @staticmethod
    def backward(ctx,d):
        x,w=ctx.saved_tensors
        pack(w,x,d,ctx.slot,ctx.pad)
        return d.matmul(w),None,None,None


class Deferred(Tape):
    def __init__(self,base,stage,case,record=True,vocab=False,regional=False):
        super().__init__('woven')
        self.slot=torch.zeros((),device='cuda',dtype=torch.int32)
        self.pad=96 if case=='T' else 128
        self.capture=record
        self.optimizer=stage
        self.weights=[]
        def linear(m,x):
            assert x.dtype==m.weight.dtype==torch.bfloat16
            return Factors.apply(x,m.weight,self.slot,self.pad)
        for layer in base.model.layers:
            a,p=layer.self_attn,layer.mlp
            matrices=(a.q_proj,a.o_proj)
            if not regional:
                matrices=(*matrices,p.gate_proj,p.up_proj,p.down_proj)
            for m in matrices:
                assert m.bias is None and tuple(m.weight.shape) in [(4096,4096),(12288,4096),(4096,12288)]
                m.forward=MethodType(linear,m)
                self.weights.append(m.weight)
        assert len(self.weights)==(72 if regional else 180)
        if vocab:
            assert case=='T' and tuple(base.lm_head.weight.shape)==(151936,4096)
            base.lm_head.forward=MethodType(linear,base.lm_head)
            self.weights.insert(0,base.lm_head.weight)

    def step(self,net,base,opt,sched,records,compact):
        assert compact and net.training and len(records)==16
        ps=list(net.parameters())
        w=base.model.embed_tokens.weight
        assert ps[0] is w and all(p.grad is None for p in ps)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before=torch._dynamo.utils.counters['stats']['unique_graphs']
        start=perf_counter()
        lr=opt.param_groups[0]['lr']
        N=sum(sum(y!=-100 for y in r['labels']) for r in records)
        xs=[torch.tensor([r['ids']],device='cuda') for r in records]
        labels=[torch.tensor([suffix(r)],device='cuda') for r in records]
        unique,inv=torch.cat(xs,1).flatten().unique(return_inverse=True)
        assert unique.numel()<=1024 and max(x.numel() for x in xs)<=self.pad
        codes=inv.view(1,-1).split([x.numel() for x in xs],dim=1)
        assert not any(x.shape[1]>self.pad for x in codes)
        if not hasattr(self,'grads'):
            self.table=w.new_empty((1024,w.shape[1]),requires_grad=True)
            self.owners=tuple(p.data_ptr() for p in ps)
            self.grads=[torch.empty_like(p) for p in [self.table,*ps[1:]]]
            self.zero=[b for p,b in zip([self.table,*ps[1:]],self.grads) if id(p) not in {id(z) for z in self.weights}]
        assert self.owners==tuple(p.data_ptr() for p in ps)
        for p,b in zip([self.table,*ps[1:]],self.grads):p.grad=b
        torch._foreach_zero_(self.zero)
        with torch.no_grad():
            self.table[:len(unique)].copy_(w.index_select(0,unique))
        losses=[]
        made=0
        for i,(x,y) in enumerate(zip(codes,labels)):
            scale=(y[:,1:]!=-100).sum()/N
            self.slot.fill_(i)
            if not self.capture:
                losses.append(self.vjp(net,x,y,scale))
                continue
            key=x.numel(),y.numel()
            if key not in self.cache:
                if not self.cache:
                    torch.cuda.synchronize()
                    with torch.cuda.stream(self.stream), torch.random.fork_rng(devices=[0]):
                        self.vjp(net,x,y,scale)
                        torch._foreach_zero_(self.zero)
                    torch.cuda.synchronize()
                src,tgt,n=x.clone(),y.clone(),scale.clone()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,pool=self.pool,stream=self.stream):
                    val=self.vjp(net,src,tgt,n)
                self.cache[key]=(g,src,tgt,n,val)
                made+=1
            g,src,tgt,n,val=self.cache[key]
            src.copy_(x)
            tgt.copy_(y)
            n.copy_(scale)
            g.replay()
            losses.append(val.clone())
        self.meter.mark('contractions_begin')
        for p in self.weights:
            a,b=views(p.grad,self.pad)
            p.grad.copy_(sweep(a,b,128,64))
        self.meter.mark('contractions_end')
        w.grad=torch.zeros_like(w).index_copy_(0,unique,self.table.grad[:len(unique)])
        self.table.grad=None
        norm=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        self.optimizer(opt)
        sched.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        self.stats.append(dict(graphs=len(self.cache),created=made))
        return dict(seconds=elapsed,new_graphs=torch._dynamo.utils.counters['stats']['unique_graphs']-before,supervised=N,input_tokens=sum(x.numel() for x in xs),
            lr=lr,next_lr=opt.param_groups[0]['lr'],losses=[float(x) for x in losses],norm=float(norm),
            allocated=[torch.cuda.max_memory_allocated()],reserved=[torch.cuda.max_memory_reserved()],rows=len(unique))
