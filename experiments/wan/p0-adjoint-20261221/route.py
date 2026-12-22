"""Replace the long square contraction after differentiation. Keep the compiled control unchanged."""
import batch
from batch import torch,Run,digest,ROOT
from transpose import transform
from torch._inductor.custom_graph_pass import CustomGraphPass

_calls=0
@torch.library.custom_op('wanp0::adjoint',mutates_args=())
def adjoint(d:torch.Tensor,q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,o:torch.Tensor,
            l:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    global _calls
    _calls+=1
    with torch.cuda.device(q.device):
        return transform(d,q,k,v,o,l,group=1,w=64,warps=8,stages=2)

@adjoint.register_fake
def _(d,q,k,v,o,l):
    return tuple(x.transpose(1,2).new_empty(x.transpose(1,2).shape).transpose(1,2) for x in (q,k,v))

class Route(CustomGraphPass):
    def __init__(self,other=None):
        self.other=other
        self.matches=[]
    def uuid(self):
        return (digest(ROOT/'route.py'),digest(ROOT/'transpose.py'),self.other.uuid() if self.other else None)
    def __call__(self,graph):
        if self.other:
            self.other(graph)
        for node in list(graph.nodes):
            if node.target!=torch.ops.aten._scaled_dot_product_flash_attention_backward.default:
                continue
            d,q,k,v,o,l,cq,ck,m,r,p,causal,s,t=node.args
            scale=node.kwargs.get('scale',None)
            if cq is not None or ck is not None or p or causal or m!=20280 or r!=m:
                continue
            if scale is not None and abs(scale-128**-.5)>1e-15:
                continue
            x=q.meta['val']
            if x.ndim!=4 or x.shape[1:]!=(12,m,128) or not 1<=x.shape[0]<=6:
                continue
            if not all(a.meta['val'].dtype==torch.bfloat16 and a.meta['val'].shape==x.shape for a in (d,q,k,v,o)):
                continue
            assert l.meta['val'].dtype==torch.float32 and l.meta['val'].shape==x.shape[:-1]
            assert all(y.transpose(1,2).is_contiguous() for y in node.meta['val'])
            node.target=torch.ops.wanp0.adjoint.default
            node.args=(d,q,k,v,o,l)
            node.kwargs={}
            self.matches.append(dict(shape=list(x.shape),scale=scale))
            print('transpose',self.matches[-1],flush=True)
        graph.lint()

class Routed(Run):
    def __init__(self,frames,modes):
        super().__init__(frames,modes)
        for key in self.passes:
            if key!='base':
                self.passes[key]=Route(self.passes[key])

def measure(job,feed,i,mode,owner):
    before=_calls
    row=batch_one(job,feed,i,mode,owner)
    row['adjoints']=_calls-before
    assert row['adjoints']==(0 if mode=='base' else 30),row
    return row

batch_one=batch.one
if __name__=='__main__':
    assert torch.cuda.get_device_capability()==(8,6)
    batch.Run=Routed
    batch.one=measure
    batch.cli()
