"""Rewrite the terminal reductions and the gather into each consuming state recurrence."""
from pathlib import Path
import sys,inspect,textwrap
ROOT=Path(__file__).resolve().parent

import step as ref
from step import *
from step import _advance

@triton.jit
def indexed(w,m,v,bases,desc,scale,divisor,B:tl.constexpr):
    t=tl.program_id(0)
    i=tl.load(desc+3*t)
    start=tl.load(desc+3*t+1)
    j=tl.arange(0,B)
    a=tl.max_contiguous(tl.multiple_of(start,16)+j,B)
    mask=j<tl.load(desc+3*t+2)
    ptr=tl.load(bases+i).to(tl.pointer_type(tl.float32))
    d=tl.load(tl.multiple_of(ptr,4)+a,mask,0.)
    x=tl.load(w+a,mask,0.)
    u=tl.load(m+a,mask,0.)*0.9+d*0.1
    q=tl.load(v+a,mask,0.)*0.999+d*d*0.001
    y=x-tl.load(scale+i)*u/(tl.sqrt(q/tl.load(divisor+i))+1.e-8)
    tl.store(w+a,y,mask)
    tl.store(m+a,u,mask)
    tl.store(v+a,q,mask)

def cold_init():
    # Remove the fourth slab entirely when comparing isolated peaks on versions with no zero-initialized sum.
    src=textwrap.dedent(inspect.getsource(Update.__init__))
    for old,new in [('(4,sum(sizes))','(3,sum(sizes))'),('self.w,self.m,self.v,self.grad=self.flat.unbind()', 'self.w,self.m,self.v=self.flat.unbind();self.grad=self.w[:0]'),('w,m,v,g=map(view,(self.w,self.m,self.v,self.grad))','w,m,v=map(view,(self.w,self.m,self.v));g=None')]:
        assert src.count(old)==1
        src=src.replace(old,new)
    d=dict(vars(ref))
    exec(src,d)
    return d['__init__']
class Direct(Update):
    def __init__(self,engine,choices):
        modes=list(dict.fromkeys('fused' if k=='none' else 'grid' if k=='indirect' else k for k in choices))
        (Update.__init__ if any(k in choices for k in ['fused','grid']) else Update.__init__)(self,engine,modes)
        self.address={}
        if 'indirect' in choices:self.address['indirect']=torch.empty(len(self.ps),device='cuda',dtype=torch.int64)
        self.packed=[p.grad for p in self.ps]
        self.info={}
    def bind(self,mode):
        if mode!='indirect':return
        offsets=[]
        for p in self.ps:
            assert p.grad.is_contiguous() and p.grad.shape==p.shape and p.grad.dtype==p.dtype
            assert p.grad.data_ptr()%16==0
            offsets.append(p.grad.data_ptr()-(p.data_ptr()-self.w.data_ptr()))
        self.address[mode].copy_(torch.tensor(offsets,dtype=torch.int64))
        self.info['regions']=len(set(offsets))
    def run(self,mode):
        if mode in ['grid','fused']:
            for p,g in zip(self.ps,self.packed):p.grad=g
            return super().run(mode)
        for p in self.ps:p.grad=None
        pred,loss=self.fn(*self.inputs[:5])
        loss.backward()
        if mode=='none':self.write('fused')
        else:
            assert mode=='indirect'
            if not torch.cuda.is_current_stream_capturing():self.bind(mode)
            _advance[(1,)](self.steps,self.lr,self.scale,self.divisor,len(self.ps))
            indexed[(self.ntiles,)](self.w,self.m,self.v,self.address[mode],self.desc,self.scale,self.divisor,BLOCK,num_warps=4)
        return pred.detach(),loss.detach()
    def prepare(self,mode,graph):
        t=time.perf_counter()
        for _ in range(2):self.run(mode)
        self.release_temp(mode)
        torch.cuda.synchronize()
        cg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg,stream=torch.cuda.current_stream()):out=self.run(mode)
        # Graph-captured storage is private to cg. Populate the table once, before the first replay.
        self.bind(mode)
        self.graphs[mode]=cg
        self.outputs[mode]=out
        cg.replay()
        torch.cuda.synchronize()
        self.info[mode]=time.perf_counter()-t
