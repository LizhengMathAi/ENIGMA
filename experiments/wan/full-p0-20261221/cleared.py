"""Clear the common positive denominator from all three consumers of the raw gradient."""
import torch
import triton
import triton.language as tl
from squares import FlatClip


@triton.jit
def _clear(W,M,V,G,Owner,Offset,Size,Norm,Factors,BF:tl.constexpr,BLOCK:tl.constexpr):
    b=tl.program_id(0)
    i=tl.load(Owner+b)
    j=tl.load(Offset+b)+tl.arange(0,BLOCK)
    mask=j<tl.load(Size+i)
    if BF:
        w=tl.load(W+i).to(tl.pointer_type(tl.bfloat16))+j
        m=tl.load(M+i).to(tl.pointer_type(tl.bfloat16))+j
        v=tl.load(V+i).to(tl.pointer_type(tl.bfloat16))+j
        g=tl.load(G+i).to(tl.pointer_type(tl.bfloat16))+j
    else:
        w=tl.load(W+i).to(tl.pointer_type(tl.float32))+j
        m=tl.load(M+i).to(tl.pointer_type(tl.float32))+j
        v=tl.load(V+i).to(tl.pointer_type(tl.float32))+j
        g=tl.load(G+i).to(tl.pointer_type(tl.float32))+j
    raw=tl.load(g,mask,other=0.).to(tl.float32)
    old=tl.load(w,mask,other=0.).to(tl.float32)
    a=tl.load(m,mask,other=0.).to(tl.float32)
    c=tl.load(v,mask,other=0.).to(tl.float32)
    rho=tl.maximum(1.,tl.load(Norm)+1.e-6)
    decay=tl.load(Factors)
    scale=tl.load(Factors+1)
    eps=tl.load(Factors+2)
    # M = 10*rho*m', V = 100*rho^2*v'. W does not depend on rounded m',v'.
    u=(9.*rho)*a+raw
    z=(99.*rho*rho)*c+raw*raw
    new=old*decay-scale*u/(tl.sqrt(z)+rho*eps)
    tl.store(w,new,mask)
    tl.store(m,u/(10.*rho),mask)
    tl.store(v,z/(100.*rho*rho),mask)


class Cleared(FlatClip):
    """Restricted to a single synchronous, dense, initialized Wan update trajectory."""
    @torch.no_grad()
    def advance(self,ps,opt):
        group,=opt.param_groups
        assert group['betas']==(.9,.99) and group['eps']==1e-8 and group['weight_decay']==1e-4
        assert not (group['amsgrad'] or group['maximize'] or group['capturable'] or group['differentiable'])
        lr=group['lr']
        groups={}
        counters=[]
        for p in ps:
            assert p.grad is not None and p.is_contiguous()
            state=opt.state[p]
            if not state:
                state.update(step=torch.zeros((),device='cpu'),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
            counters.append(state['step'])
            groups.setdefault(p.dtype,[]).append((p,state['exp_avg'],state['exp_avg_sq'],p.grad.contiguous()))
        torch._foreach_add_(counters,1.)
        k=int(counters[0].item())
        assert all(s.item()==k for s in counters)
        factor=(1-.99**k)**.5
        factors=torch.tensor([1.-lr*1.e-4,lr*factor/(1-.9**k),1.e-7*factor],
                             device=ps[0].device,dtype=torch.float32)
        norm=self.norm([r[-1] for rows in groups.values() for r in rows])
        for dtype,rows in groups.items():
            key=dtype,ps[0].device,tuple(row[0].numel() for row in rows)
            own,off,size=self.grids[key]
            ptr=torch.tensor([[x.data_ptr() for x in col] for col in zip(*rows)],
                             device=own.device,dtype=torch.int64)
            _clear[(own.numel(),)](*ptr.unbind(),own,off,size,norm,factors,dtype==torch.bfloat16,4096)
        opt._opt_called=True
        return norm
