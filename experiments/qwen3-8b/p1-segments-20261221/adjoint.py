"""Evaluate a shared scalar recurrence and its transposed derivative over ragged rows."""
import torch
import torch.nn.functional as F
from types import MethodType
from typing import List
from torch import Tensor

def norm(x:Tensor,w:Tensor):
    f=x.float()
    r=torch.rsqrt(f.pow(2).mean(-1,True)+1.e-6)
    z=(f*r).to(torch.bfloat16)
    return z*w,[f,r,z]

def pull(d:Tensor,w:Tensor,terms:List[Tensor]):
    f,r,z=terms
    a=(d*w).float()
    dr=(a*f).sum(-1,True)
    dx=a*r+((dr*(-.5))*r.pow(3)/f.size(-1))*(2.*f)
    return dx.to(torch.bfloat16),(d*z).sum_to_size(w.size())

def turn(x:Tensor,c:Tensor,s:Tensor):
    return x*c+torch.cat((-x[...,64:],x[...,:64]),-1)*s

def untwist(g:Tensor,c:Tensor,s:Tensor):
    v=g*s
    return (g*c+torch.cat((v[...,64:],-v[...,:64]),-1)).transpose(1,2)

def inputs(x:Tensor,c:Tensor,s:Tensor,p:List[Tensor],u:List[Tensor]):
    h,t=norm(x,u[0])
    q,a=norm(F.linear(h,p[0]).view(1,-1,32,128),u[1])
    k,b=norm(F.linear(h,p[1]).view(1,-1,8,128),u[2])
    v=F.linear(h,p[2]).view(1,-1,8,128).transpose(1,2)
    q=turn(q.transpose(1,2),c,s)
    k=turn(k.transpose(1,2),c,s)
    return [h]+t+a+b,[q[0].view(8,4,-1,128),k[0,:,None].expand(8,4,-1,128),v[0,:,None].expand(8,4,-1,128)]

def finish(x:Tensor,o:Tensor,p:List[Tensor],u:List[Tensor]):
    out=o.reshape(1,32,-1,128).transpose(1,2).contiguous().view(1,-1,4096)
    r=x+F.linear(out,p[3])
    z,tape=norm(r,u[3])
    gate=F.linear(z,p[4])
    up=F.linear(z,p[5])
    a=F.silu(gate)
    mid=a*up
    return r+F.linear(mid,p[6]),[out,z,gate,up,a,mid]+tape

def pull_finish(d:Tensor,values:List[Tensor],p:List[Tensor],u:List[Tensor]):
    out,z,gate,up,a,mid=values[:6]
    e=d@p[6]
    dup=e*a
    dg=torch.ops.aten.silu_backward(e*up,gate)
    dr,dw=pull(dup@p[5]+dg@p[4],u[3],values[6:])
    ds=d+dr
    do=(ds@p[3]).view(1,-1,32,128).transpose(1,2)[0].view(8,4,-1,128)
    return do,ds,[ds,out,dg,z,dup,z,d,mid],dw

def pull_inputs(ds:Tensor,inputs0:List[Tensor],grad:List[Tensor],c:Tensor,s:Tensor,p:List[Tensor],u:List[Tensor]):
    q,k,v=grad
    q=q.reshape(1,32,-1,128)
    k=k.sum(1)[None]
    v=v.sum(1)[None].transpose(1,2).contiguous().view(1,-1,1024)
    dq,w1=pull(untwist(q,c,s),u[1],inputs0[4:7])
    dk,w2=pull(untwist(k,c,s),u[2],inputs0[7:10])
    dq=dq.reshape(1,-1,4096)
    dk=dk.reshape(1,-1,1024)
    dh=(v@p[2]+dk@p[1])+dq@p[0]
    f,w0=pull(dh,u[0],inputs0[1:4])
    h=inputs0[0]
    return ds+f,[dq,h,dk,h,v,h],[w0,w1,w2]

def evaluate(x,c,s,p,u):
    a,qkv=inputs(x,c,s,p,u)
    extra=torch.ops.aten._scaled_dot_product_efficient_attention(*qkv,None,True,0.,True,scale=128**-.5)
    y,b=finish(x,extra[0],p,u)
    return y,(a,qkv,extra,b)

def reverse(d,ctx,c,s,p,u):
    a,qkv,extra,b=ctx
    do,ds,pairs,last=pull_finish(d,b,p,u)
    grad=torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        do,*qkv,None,*extra,0.,[True,True,True,False],True,scale=128**-.5)
    dx,mats,gs=pull_inputs(ds,a,list(grad[:3]),c,s,p,u)
    return dx,mats+pairs,gs+[last]

def script():
    global inputs,finish,pull_finish,pull_inputs
    torch._C._jit_set_autocast_mode(False)
    torch._C._jit_override_can_fuse_on_gpu(False)
    torch._C._jit_set_texpr_fuser_enabled(False)
    inputs,finish,pull_finish,pull_inputs=map(torch.jit.script,(inputs,finish,pull_finish,pull_inputs))

def local(dst,inp,idx,use_script):
    import os,hashlib,json
    reference=finish
    if use_script:script()
    torch.manual_seed(142)
    torch.use_deterministic_algorithms(True)
    def rand(*shape):return torch.randn(*shape,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    def diff(x,y):return int((x.view(torch.int16)!=y.view(torch.int16)).sum())
    p=[(rand(m,n)*.02).detach().requires_grad_() for m,n in [(4096,4096),(1024,4096),(1024,4096),
              (4096,4096),(12288,4096),(12288,4096),(4096,12288)]]
    u=[rand(d) for d in (4096,128,128,4096)]
    data=json.loads(inp.read_text())
    lengths=sorted({len(data[f'S{i}']['ids']) for i in range(48,80)})
    rows=[]
    for k in lengths[idx::3]:
        x,d=rand(1,k,4096),rand(1,k,4096)
        c,s=rand(1,1,k,128).detach(),rand(1,1,k,128).detach()
        def replicate(x):return x[:,:,None].expand(1,8,4,k,128).reshape(1,32,k,128)
        h=norm(x,u[0])[0]
        q=turn(norm(F.linear(h,p[0]).view(1,k,32,128),u[1])[0].transpose(1,2),c,s)
        r=turn(norm(F.linear(h,p[1]).view(1,k,8,128),u[2])[0].transpose(1,2),c,s)
        v=F.linear(h,p[2]).view(1,k,8,128).transpose(1,2)
        mask=torch.ones((1,1,k,k),device='cuda',dtype=torch.bool).tril()
        o=F.scaled_dot_product_attention(q,replicate(r),replicate(v),mask,scale=128**-.5)
        ref,_=reference(x,o[0].reshape(8,4,k,128),p,u)
        grads=torch.autograd.grad(ref,[x,*p,*u],d)
        with torch.no_grad():
            y,saved=evaluate(x,c,s,p,u)
            dx,mats,gs=reverse(d,saved,c,s,p,u)
            row=[k,diff(ref,y),diff(grads[0],dx)]
            for i in range(7):
                aa,bb=mats[2*i:2*i+2]
                row.append(diff(grads[1+i],aa[0].T@bb[0]))
            row.extend(diff(a,b) for a,b in zip(grads[8:],gs))
            print(row,flush=True)
            rows.append(row)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    with dst.open('x') as f:json.dump(dict(source=sha(Path(__file__)),inputs=sha(inp),
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],script=use_script,rows=rows),f,indent=2)

if __name__=='__main__':
    import sys
    from pathlib import Path
    local(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),'--script' in sys.argv)
