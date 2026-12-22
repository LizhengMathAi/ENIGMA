from direct import *
from torch.fx.experimental.proxy_tensor import make_fx
from torch.func import functional_call
import operator
def trace(u):
    n=len(u.ps)
    def body(*args):
        net=dict(zip(u.named,args[:n],strict=True))
        out=functional_call(u.model,net,args[n:n+4],strict=False)
        l=u.criterion(out,args[0+n],args[n+4])
        return out.detach(),l.detach(),*torch.autograd.grad(l,args[:n])
    with torch.enable_grad():
        graph=make_fx(body)(*u.ps,*u.inputs[:5])
    return graph
def shape(z):return tuple(z.meta['tensor_meta'].shape) if 'tensor_meta' in z.meta else None
def details(z):
    return (str(z.target),shape(z),[(str(t.target),shape(t)) for t in z.all_input_nodes])
if __name__=='__main__':
    ref.VARIANT='DiT-S/8'
    u=Direct('native',['indirect'])
    g=trace(u)
    ys=list(g.graph.nodes)[-1].args[0]
    print(len(ys))
    for i,z in enumerate(ys[:30]):print(i,details(z),[details(t) for t in z.all_input_nodes] if i in [16,17,18,19,20] else '')
    print(len(list(g.graph.nodes)))
