"""Eliminate the masked half of the finite position sum with the same CUTLASS path."""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


def lower(q,k,v):
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=128**-.5)


def probe(t):
    torch.manual_seed(42)
    q,k,v,h=[torch.randn((1,t,32,128),device='cuda',dtype=torch.bfloat16).transpose(1,2).requires_grad_()
             for _ in range(4)]
    mask=torch.ones((1,1,t,t),device='cuda',dtype=torch.bool).tril()
    def one(implicit):
        y=lower(q,k,v) if implicit else F.scaled_dot_product_attention(q,k,v,mask,scale=128**-.5)
        return (y,*torch.autograd.grad(y,(q,k,v),h))
    a,b=one(False),one(True)
    diffs=[int((x.view(torch.int16)!=y.view(torch.int16)).sum()) for x,y in zip(a,b)]
    clocks=[]
    for mode in [False,True]:
        start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(8):
            one(mode)
        end.record()
        end.synchronize()
        clocks.append(start.elapsed_time(end)/8)
    print(t,diffs,clocks,flush=True)
    return dict(length=t,bit_differences=diffs,milliseconds=clocks)

if __name__=='__main__':
    import sys,json,hashlib
    from pathlib import Path
    torch.use_deterministic_algorithms(True)
    result=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,rows=[probe(t) for t in (31,64,81,512,1151,1280,1669,2048)])
    with open(sys.argv[1],'x') as f:
        json.dump(result,f,indent=2)
