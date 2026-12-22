"""Two paths to the same full persistent recurrence. Derive factored outputs by index extents."""
from inspect_graph import *
from direct import indexed,_advance
from collections import defaultdict
from pathlib import Path
import gzip
HERE=Path(__file__).resolve().parent

@triton.jit
def rank2(W,M,V,Left,Right,Scale,Div,Table,NC:tl.constexpr,BS:tl.constexpr):
    t=tl.program_id(0)
    i=tl.load(Table+3*t)
    off=tl.load(Table+3*t+1)
    r=tl.load(Table+3*t+2)
    ll=tl.load(Left+i).to(tl.pointer_type(tl.bfloat16))
    rr=tl.load(Right+i).to(tl.pointer_type(tl.bfloat16))
    j=tl.arange(0,BS)
    # Left and Right are contiguous [2,rows] and [2,columns]. Inner index is eliminated here.
    a=tl.max_contiguous(tl.multiple_of(off,16)+j,BS)
    col=(r+j)%NC
    row=(r+j)//NC
    d=tl.load(ll+row).to(tl.float32)*tl.load(rr+col).to(tl.float32)+tl.load(ll+row+tl.load(Left+i+291).to(tl.int32)).to(tl.float32)*tl.load(rr+col+NC).to(tl.float32)
    d=d.to(tl.bfloat16).to(tl.float32)
    x=tl.load(W+a)
    m=tl.load(M+a)*0.9+d*0.1
    v=tl.load(V+a)*0.999+d*d*0.001
    y=x-tl.load(Scale+i)*m/(tl.sqrt(v/tl.load(Div+i))+1.e-8)
    tl.store(W+a,y)
    tl.store(M+a,m)
    tl.store(V+a,v)

@triton.jit
def lanes(W,M,V,G,S,C,Table,B:tl.constexpr):
    t=tl.program_id(0)
    i=tl.load(Table+3*t)
    base=tl.load(Table+3*t+1)
    j=tl.arange(0,B)
    a=tl.max_contiguous(tl.multiple_of(base,16)+j,B)
    mask=j<tl.load(Table+3*t+2)
    g=tl.load(G+i).to(tl.pointer_type(tl.float32))
    d=tl.load(tl.multiple_of(g,4)+a,mask,0.)
    x=tl.load(W+a,mask,0.)
    m=tl.load(M+a,mask,0.)*0.9+d*0.1
    v=tl.load(V+a,mask,0.)*0.999+d*d*0.001
    y=x-tl.load(S+i)*m/(tl.sqrt(v/tl.load(C+i))+1.e-8)
    tl.store(W+a,y,mask)
    tl.store(M+a,m,mask)
    tl.store(V+a,v,mask)

def lower(g,path,n,remove):
    node=list(g.graph.nodes)[-1]
    items=list(node.args[0])
    assert len(items)==n+2
    lifted={}
    final=items[:2]
    for i,y in enumerate(items[2:]):
        z=y
        while str(z.target)=='aten.t.default' and str(z.args[0].target)=='aten.t.default':
            z=z.args[0].args[0]
        if remove and str(z.target)=='aten.mm.default' and shape(z.args[0])[1]==2:
            x,b=z.args
            m,c=shape(y)
            assert shape(x)==(m,2) and shape(b)==(2,c) and shape(z)==(m,c) and m*c%1024==0
            lifted[i]=[m,c]
            with g.graph.inserting_before(node):
                a=g.graph.call_function(torch.ops.aten.t.default,args=(x,))
            final.extend([a,b])
        else:final.append(y)
    node.args=(tuple(final),)
    g.graph.eliminate_dead_code();g.graph.lint();g.recompile()
    (path/'reduced.py.gz').write_bytes(gzip.compress(g.code.encode(),mtime=0))
    save(path/'lifted.json',lifted)
    return lifted

class Engine(Direct):
    def __init__(self,path,choices):
        super().__init__('compiled',['indirect','none'] if 'hf' in choices else ['indirect'])
        self.path=path
        self.keys=choices
        self.addr={}
        self.fns={}
        self.tables={}
        self.info={}
        def desc(exclude,b):
            rows=[]
            for i,p in enumerate(self.ps):
                if i in exclude:continue
                offset=(p.data_ptr()-self.w.data_ptr())//4
                rows.extend((i,offset+j,min(b,p.numel()-j)) for j in range(0,p.numel(),b))
            return torch.tensor(rows,dtype=torch.int32,device='cuda')
        if 'slot' in choices:self.tables['slot']=desc([],512)
        if 'rank' in choices or 'raw' in choices:
            for k in ['raw','rank']:
                if k not in choices:continue
                g=trace(self)
                d=path/k;d.mkdir()
                (d/'original.py.gz').write_bytes(gzip.compress(g.code.encode(),mtime=0))
                shapes=lower(g,d,len(self.ps),k=='rank')
                self.fns[k]=(torch.compile(g,backend='inductor',dynamic=False,fullgraph=True,options={'triton.cudagraphs':False}),shapes)
                if k=='rank':
                    assert len(shapes)==31
                    self.tables['rank']=desc(shapes,1024)
                    groups=defaultdict(list)
                    for i,(m,c) in shapes.items():
                        off=(self.ps[i].data_ptr()-self.w.data_ptr())//4
                        groups[c].extend((i,off+j,j) for j in range(0,m*c,1024))
                    self.strips={c:torch.tensor(rows,device='cuda',dtype=torch.int32) for c,rows in groups.items()}
        for k in choices:
            self.addr[k]=torch.empty((4,len(self.ps)),dtype=torch.long,device='cuda')
        self.owned={}
    def bind(self,k):
        entries=[[0]*len(self.ps) for _ in range(4)]
        for i,(p,tup) in enumerate(zip(self.ps,self.owned[k],strict=True)):
            if len(tup)==2:
                a,b=tup
                assert a.shape==(2,p.shape[0]) and b.shape==(2,p.shape[1]) and a.is_contiguous() and b.is_contiguous()
                entries[1][i]=a.data_ptr();entries[2][i]=a.size(1);entries[3][i]=b.data_ptr()
            else:
                g=tup[0]
                assert g.is_contiguous() and g.shape==p.shape and g.data_ptr()%16==0 and g.dtype==torch.float32
                entries[0][i]=g.data_ptr()-(p.data_ptr()-self.w.data_ptr())
        self.addr[k].copy_(torch.tensor(entries,dtype=torch.long))
    def run(self,k):
        for p in self.ps:p.grad=None
        if k in ['indirect','slot','hf']:
            with torch.enable_grad():
                pred,loss=self.fn(*self.inputs[:5])
                loss.backward()
            if k=='hf':
                self.opt['fused'].step()
                return pred.detach(),loss.detach()
            self.owned[k]=[(p.grad,) for p in self.ps]
        else:
            fn,shapes=self.fns[k]
            with torch.no_grad():res=iter(fn(*self.ps,*self.inputs[:5]))
            pred,loss=next(res),next(res)
            self.owned[k]=[(next(res).contiguous(),next(res).contiguous()) if i in shapes else (next(res).contiguous(),) for i in range(len(self.ps))]
            assert next(res,None) is None
        if not torch.cuda.is_current_stream_capturing():self.bind(k)
        _advance[(1,)](self.steps,self.lr,self.scale,self.divisor,len(self.ps))
        table=self.tables.get(k,self.desc)
        if k=='slot':
            lanes[(len(table),)](self.w,self.m,self.v,self.addr[k][0],self.scale,self.divisor,table,512,num_warps=2)
        else:
            indexed[(len(table),)](self.w,self.m,self.v,self.addr[k][0],table,self.scale,self.divisor,BLOCK,num_warps=4)
        if k=='rank':
            for c,tab in self.strips.items():
                rank2[(len(tab),)](self.w,self.m,self.v,self.addr[k][1],self.addr[k][3],self.scale,self.divisor,tab,c,1024,num_warps=4)
        return pred.detach(),loss.detach()
