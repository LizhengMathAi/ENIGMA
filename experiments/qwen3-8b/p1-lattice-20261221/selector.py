"""Use the singleton support of the loss cotangent, with the original row and label reductions."""
from pad import torch,start,rand,sha,sys,os,json,Path,time_ms
import triton,triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _select(L,Y,G,W,O,N,V:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    label=tl.load(Y+i//V,i<N,-100)
    ell=tl.load(L+i,i<N,0.)
    v=-tl.div_rn(tl.load(G),tl.load(W))
    h=tl.where(label==-100,0.,v)
    value=tl.where(label==i%V,v,0.)
    z=tl.fma(-libdevice.exp(ell),h,value)
    tl.store(O+i,z,i<N)

class Select(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,y):
        assert x.is_contiguous() and x.dtype==torch.bfloat16 and y.dtype==torch.long
        assert x.shape==(1,y.numel(),151936) and y.is_contiguous()
        l=x.view(-1,151936).float().log_softmax(1)
        loss,w=torch.ops.aten.nll_loss_forward(l,y,None,1,-100)
        ctx.save_for_backward(l,y,w)
        return loss
    @staticmethod
    def backward(ctx,g):
        l,y,w=ctx.saved_tensors
        o=torch.empty((1,y.numel(),151936),device=l.device,dtype=torch.bfloat16)
        _select[(triton.cdiv(o.numel(),512),)](l,y,g,w,o,o.numel(),151936,512,enable_fp_fusion=False)
        return o,None

def install(base):
    original=base.loss_function
    def loss(logits,labels,vocab_size,num_items_in_batch=None,ignore_index=-100,shift_labels=None,**kw):
        assert vocab_size==151936 and ignore_index==-100 and num_items_in_batch is None
        assert not kw and shift_labels is None
        if logits.shape[1]<512:return original(logits,labels,vocab_size)
        y=torch.nn.functional.pad(labels,(0,1),value=ignore_index)[...,1:].contiguous().view(-1)
        return Select.apply(logits,y)
    base.loss_function=loss

def check(dst,inp,i):
    start(74+i)
    data=json.loads(inp.read_text())
    rows=[]
    for t in [97,1349,1669,2048]:
        y=torch.randint(0,151936,(t,),device='cuda')
        y[::13]=-100
        x=(rand(1,t,151936)*[1.,5.,11.,.98][i]).requires_grad_()
        g=(y!=-100).sum()/18118
        def run(k):
            a=Select.apply(x,y)if k else torch.nn.functional.cross_entropy(x.view(-1,151936).float(),y)
            return a,torch.autograd.grad(a,x,g)[0]
        ref,alt=[run(k)for k in [0,1]]
        diff=[int((a.view(dt)!=b.view(dt)).sum())for a,b,dt in zip(ref,alt,[torch.int32,torch.int16])]
        row=dict(t=t,diff=diff,ms=[time_ms(lambda:run(k),5)for k in (0,1)])
        rows.append(row)
        print(row,flush=True)
    with dst.open('x')as f:json.dump(dict(sources={k:sha(Path(__file__).with_name(k))for k in ('selector.py','pad.py')},
        seed=74+i,gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,rows=rows),f,indent=1)
if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
