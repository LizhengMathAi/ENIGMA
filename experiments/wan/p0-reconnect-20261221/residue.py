"""Explore the 2048 independent accumulation chains used by the regional backend."""
from common import *
from torch._inductor.custom_graph_pass import CustomGraphPass
import triton
import triton.language as tl

@triton.jit
def _chains(D,X,B,R,P,N:tl.constexpr,H:tl.constexpr,MOD:tl.constexpr,WIDTH:tl.constexpr,PACK:tl.constexpr):
    residue=tl.program_id(0)
    j=tl.program_id(1)*WIDTH+tl.arange(0,WIDTH)
    bias=tl.load(B+j).to(tl.float32)
    acc=tl.full((WIDTH,),0.,tl.float32)
    for t in tl.static_range(0,(N+MOD-1)//MOD):
        i=residue+t*MOD
        a=tl.load(D+i*H+j,i<N,other=0.).to(tl.float32)
        x=tl.load(X+i*H+j,i<N,other=0.).to(tl.float32)
        scale=tl.load(R+i,i<N,other=0.)
        acc=tl.where(i<N,acc+a*((x+bias)*scale),acc)
    # The source CTA vectorizes along rows (four consecutive values per lane).
    # The second kernel reads r, r+512, r+1024, r+1536. Invert that permutation at store.
    if PACK:
        slot=(residue%4)*(MOD//4)+residue//4
    else:
        slot=residue
    tl.store(P+slot*H+j,acc)

@triton.jit
def _merge(P,O,H:tl.constexpr,MOD:tl.constexpr):
    j=tl.program_id(0)*1+tl.arange(0,1)[:,None]
    i=tl.arange(0,MOD)[None,:]
    part=tl.load(P+j+i*H)
    tl.store(O+j,tl.sum(part,1)[:,None])

@torch.library.custom_op('wanp0::chains',mutates_args=())
def chains(d:torch.Tensor,x:torch.Tensor,b:torch.Tensor,r:torch.Tensor,pack:bool)->torch.Tensor:
    n,h=x.shape
    assert h==1536 and d.shape==(1,n,h) and r.shape==(1,n,1) and b.shape==(h,)
    assert d.dtype==x.dtype==b.dtype==torch.bfloat16 and r.dtype==torch.float32
    buf=torch.empty((2048,h),device=x.device,dtype=torch.float32)
    out=torch.empty((1,1,h),device=x.device,dtype=torch.bfloat16)
    with torch.cuda.device(x.device):
        _chains[(2048,h//256)](d.contiguous(),x.contiguous(),b.contiguous(),r.contiguous(),buf,n,h,2048,256,pack)
        _merge[(h,)](buf,out,h,2048,num_warps=16,num_stages=1)
    return out

@chains.register_fake
def _(d,x,b,r,pack):
    return d.new_empty((1,1,x.shape[-1]))

class Chains(CustomGraphPass):
    def __init__(self,pack=False):
        self.pack=pack
        self.matches=[]
    def uuid(self):
        return digest(ROOT/'residue.py'),self.pack
    def __call__(self,graph):
        op=torch.ops.aten
        cast=torch.ops.prims.convert_element_type.default
        for node in list(graph.nodes):
            if node.target!=op.sum.dim_IntList or node.meta['val'].dtype!=torch.bfloat16:
                continue
            if list(node.args[1])!=[0,1] or len(node.args)<3 or not node.args[2]:
                continue
            p=node.args[0]
            if p.target!=op.mul.Tensor:
                continue
            d,y=p.args[:2]
            if y.target!=cast or y.args[0].target!=op.mul.Tensor:
                continue
            u,r=y.args[0].args[:2]
            if r.target!=op.rsqrt.default or u.target!=cast:
                continue
            view=u.args[0]
            if view.target!=op.reshape.default or view.args[0].target!=op.add.Tensor:
                continue
            add=view.args[0]
            if add.kwargs.get('alpha',1)!=1:
                continue
            x,b=add.args[:2]
            if x.target!=op.mm.default:
                continue
            vals=[a.meta['val'] for a in (d,x,b,r)]
            n,h=vals[1].shape
            if (n<2048 or h!=1536 or vals[0].shape!=(1,n,h) or vals[2].shape!=(h,)
                or vals[3].shape!=(1,n,1) or vals[3].dtype!=torch.float32
                or any(t.dtype!=torch.bfloat16 for t in vals[:3])):
                continue
            with graph.inserting_before(node):
                new=graph.call_function(torch.ops.wanp0.chains.default,(d,x,b,r,self.pack))
                new.meta['val']=node.meta['val']
            self.matches.append(dict(sum=node.name,shape=[n,h],inputs=[arg.name for arg in (d,x,b,r)]))
            print('residues',self.matches[-1])
            node.replace_all_uses_with(new)
            graph.erase_node(node)
        graph.eliminate_dead_code()
        graph.lint()
