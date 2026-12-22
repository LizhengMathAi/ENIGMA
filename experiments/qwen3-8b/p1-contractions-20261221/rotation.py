"""A signed permutation breaks into 64 independent pairs. Evaluate its transpose directly."""
import torch,triton
import triton.language as tl

@triton.jit
def _pair(X,C,S,Y,T,H:tl.constexpr,ST,SH,BACK:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    u=i//64
    j=i%64
    t=u//H
    h=u%H
    v=h*SH+t*ST+j
    w=t*128+j
    mask=t<T
    a=tl.load(X+v,mask,0.).to(tl.float32)
    b=tl.load(X+v+64,mask,0.).to(tl.float32)
    c=tl.load(C+w,mask,0.).to(tl.float32)
    d=tl.load(C+w+64,mask,0.).to(tl.float32)
    s=tl.load(S+w,mask,0.).to(tl.float32)
    r=tl.load(S+w+64,mask,0.).to(tl.float32)
    l=(a*c).to(tl.bfloat16).to(tl.float32)
    q=(b*d).to(tl.bfloat16).to(tl.float32)
    if BACK:
        # Two disjoint slice adjoints have complementary +0 entries.
        first=l+(0.+(b*r).to(tl.bfloat16).to(tl.float32))
        last=q+(0.-(a*s).to(tl.bfloat16).to(tl.float32))
    else:
        first=l-(b*s).to(tl.bfloat16).to(tl.float32)
        last=q+(a*r).to(tl.bfloat16).to(tl.float32)
    if BACK:v=(h*T+t)*128+j
    tl.store(Y+v,first,mask)
    tl.store(Y+v+64,last,mask)

def apply(x,c,s,back):
    n,h,t,k=x.shape
    assert n==1 and k==128 and h in [8,32]
    assert c.shape==s.shape==(1,t,k) and c.is_contiguous() and s.is_contiguous()
    assert x.is_contiguous() or x.transpose(1,2).is_contiguous()
    assert x.dtype==c.dtype==s.dtype==torch.bfloat16
    y=torch.empty_like(x,memory_format=torch.contiguous_format if back else torch.preserve_format)
    _pair[(triton.cdiv(h*t*64,256),)](x,c,s,y,t,h,x.stride(2),x.stride(1),back,256,enable_fp_fusion=False)
    return y

class Turn(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,c,s):
        ctx.save_for_backward(c,s)
        return apply(x,c,s,False)
    @staticmethod
    def backward(ctx,g):
        return apply(g,*ctx.saved_tensors,True),None,None

def turn(q,k,cos,sin,position_ids=None,unsqueeze_dim=1):
    assert unsqueeze_dim==1 and not cos.requires_grad and not sin.requires_grad
    return Turn.apply(q,cos,sin),Turn.apply(k,cos,sin)

def install():
    from transformers.models.qwen3 import modeling_qwen3 as mod
    mod.apply_rotary_pos_emb=turn

def check(out,inp,idx):
    import os,hashlib,json
    torch.manual_seed(142)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    data=json.loads(inp.read_text())
    mid=sorted([k for k in data if k.startswith('M')],key=lambda k:len(data[k]['ids']))[:24]
    lengths=sorted(set(len(data[k]['ids']) for k in mid+[f'S{i}' for i in range(8)]))
    rows=[]
    def rand(*shape):return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
    for t in lengths[idx::3]:
        c,s=rand(1,t,128),rand(1,t,128)
        c[:,0]=1
        s[:,0]=0
        for h in (8,32):
            x=rand(1,t,h,128).transpose(1,2)
            x[:,:,0,:20]=0.
            x.requires_grad_()
            for order in (0,1):
                g=rand(*x.shape) if order else rand(1,t,h,128).transpose(1,2)
                g[:,:,0,:20]=-0.
                def test(fast):
                    y=Turn.apply(x,c,s) if fast else x*c[:,None]+torch.cat((-x[...,64:],x[...,:64]),-1)*s[:,None]
                    return y,torch.autograd.grad(y,x,g)[0]
                a,b=test(False),test(True)
                diffs=[int((u.view(torch.int16)!=v.view(torch.int16)).sum()) for u,v in zip(a,b)]
                strides=[[list(z.stride()) for z in pair] for pair in (a,b)]
                ms=[]
                if t>1200:
                    for mode in (False,True):
                        begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        begin.record()
                        for _ in range(12):test(mode)
                        end.record()
                        end.synchronize()
                        ms.append(begin.elapsed_time(end)/12)
                print(t,h,order,diffs,strides[0]==strides[1],ms,flush=True)
                rows.append(dict(t=t,h=h,order=order,diff=diffs,strides=strides,ms=ms))
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    with out.open('x') as f:json.dump(dict(source=sha(Path(__file__)),inputs=sha(inp),rows=rows,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],triton=triton.__version__),f,indent=2)
if __name__=='__main__':
    import sys
    from pathlib import Path
    check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
