"""A post-differentiation index factorization. No model or module labels are inspected."""
from common import torch,sys,OUT,digest,save,ROOT
from torch._inductor.custom_graph_pass import CustomGraphPass
import math

class Tree(CustomGraphPass):
    def __init__(self,chunk,interleave=False):
        self.chunk=chunk
        self.interleave=interleave
        self.matches=[]

    def uuid(self):
        return digest(ROOT/'sums.py'),self.chunk,self.interleave

    def __call__(self,graph):
        ops=torch.ops.aten
        found=[]
        for node in list(graph.nodes):
            if node.target!=ops.sum.dim_IntList:
                continue
            arg,dims=node.args[:2]
            x=arg.meta['val']
            y=node.meta['val']
            if x.ndim<2 or dims is None or not x.is_contiguous() or x.dtype not in (torch.float32,torch.bfloat16):
                continue
            axes={int(d)%x.ndim for d in dims}
            rows=math.prod(int(x.shape[d]) for d in axes)
            cols=int(x.shape[-1])
            if rows<2048 or cols<128 or y.numel()!=cols or x.numel()!=cols*rows or x.ndim-1 in axes:
                continue
            if y.dtype not in (torch.float32,torch.bfloat16):
                continue
            n=min([i for i in range(8,257) if rows%i==0] or [1],key=lambda i:abs(i-self.chunk))
            if n<2:
                continue
            shape=(n,rows//n,cols) if self.interleave else (rows//n,n,cols)
            with graph.inserting_before(node):
                def emit(op,args,kwargs=None):
                    kwargs=kwargs or {}
                    result=graph.call_function(op,args,kwargs)
                    result.meta['val']=op(*torch.fx.map_arg(args,lambda t:t.meta['val']),**kwargs)
                    return result
                split=emit(ops.view.default,(arg,list(shape)))
                parts=emit(ops.sum.dim_IntList,(split,[0 if self.interleave else 1],False),{'dtype':torch.float32})
                final=emit(ops.sum.dim_IntList,(parts,[0],False),{'dtype':torch.float32})
                if y.dtype!=torch.float32:
                    final=emit(torch.ops.prims.convert_element_type.default,(final,y.dtype))
                final=emit(ops.view.default,(final,list(y.shape)))
            found.append(dict(node=node.name,source=str(arg.target),dims=list(dims),input=list(x.shape),
                               split=list(shape),dtype=str(x.dtype),result=str(y.dtype)))
            node.replace_all_uses_with(final)
            graph.erase_node(node)
        if found:
            self.matches.extend(found)
            print('factorized',len(found),found[:2])
            graph.lint()

if __name__=='__main__':
    import measure
    import torch._inductor.config as cfg
    frames,mode,chunk=sys.argv[1:]
    rewrite=Tree(abs(int(chunk)),int(chunk)<0)
    folder=OUT/f'{mode}-{chunk}'
    folder.mkdir(exist_ok=True)
    measure.OUT=folder
    with cfg.patch(post_grad_custom_post_pass=rewrite):
        measure.inspect(int(frames),mode)
    save(folder/'rewrite.json',rewrite.matches)
