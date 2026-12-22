"""Extend the ordered prefix in place. One model update per 16 original microbatches."""
from accumulate import consume,torch,rand,start,sha,lengths,os,sys,json,Path,time_ms
from types import MethodType

def config(m):
    return (128,128,32,4,3,1 if m==151936 else 8,True)

class Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        ctx.save_for_backward(x,w)
        return torch.nn.functional.linear(x,w)
    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors
        assert w.grad is not None and not torch.is_grad_enabled()
        dx=g.matmul(w)
        consume(g.contiguous(),x.contiguous(),w.grad,config(w.shape[0]))
        return dx,None

def install(base,recipe,head):
    def bind(m):
        prev=m.forward
        def linear(module,x):
            if x.shape[1]<512 or (module.weight.size(0)==1024 and x.shape[1]<1024) or module.weight.grad is None:return prev(x)
            return Add.apply(x,module.weight)
        m.forward=MethodType(linear,m)
    accepted={4096,12288,1024}
    if head:accepted.add(151936)
    for m in base.modules():
        if isinstance(m,torch.nn.Linear) and m.weight in recipe.pairs and m.weight.size(0) in accepted:
            assert m.bias is None
            bind(m)

def test(dst,inp,i):
    start(953)
    shapes=[(151936,4096),(12288,4096),(4096,12288),(4096,4096),(1024,4096)]
    rows=[]
    data=json.loads(inp.read_text())
    for m,n in [shapes[i]]:
        ks=lengths(data)
        if m==151936:
            ks=[sum(x!=-100 for x in d['labels'])+1 for d in sorted((v for k,v in data.items()if k.startswith('M')),key=lambda d:len(d['ids']))[:24]]
        c=rand(m,n)
        for t in sorted(set(ks)):
            a,b=rand(t,m),rand(t,n)
            def ref():return c.add_(a.T@b)
            def call():return consume(a,b,c,config(m))
            gold=c.clone().add_(a.T@b)
            alt=call()
            diff=int((gold.view(torch.int16)!=alt.view(torch.int16)).sum())
            ms=[time_ms(f,4)for f in (ref,call)]
            rows.append(dict(m=m,n=n,t=t,diff=diff,ms=ms))
            print(t,diff,ms,flush=True)
    with dst.open('x')as f:json.dump(dict(sources={k:sha(Path(__file__).with_name(k))for k in ('accumulate.py','pad.py','fold.py')},
        inputs=sha(inp),gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,rows=rows),f,indent=1)
if __name__=='__main__':test(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
