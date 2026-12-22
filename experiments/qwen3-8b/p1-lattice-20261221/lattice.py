"""Duplicate a triangular producer for two independently ordered contractions."""
import torch,triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _delta(O,G,D,T,OG0,OG1,OG2,GG0,GG1,GG2,B:tl.constexpr):
    h=tl.program_id(1)
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=tl.arange(0,2)*8
    o=O+h//4*OG0+h%4*OG1+i[:,None]*OG2+j[None,:]
    g=G+h//4*GG0+h%4*GG1+i[:,None]*GG2+j[None,:]
    s=tl.full((B,2),0.,tl.float32)
    for k in tl.static_range(64):
        a=tl.load(o+(k//8)*16+k%8,i[:,None]<T,0.).to(tl.float32)
        b=tl.load(g+(k//8)*16+k%8,i[:,None]<T,0.).to(tl.float32)
        s=tl.fma(a,b,s)
    tl.store(D+h*T+i,tl.sum(s,1),i<T)

@triton.jit
def _prob(z,l,valid,MODE:tl.constexpr):
    if MODE & 1:
        a=tl.fma(z,0.08838834764831845,-l)
    else:
        a=z*0.08838834764831845-l
    a=tl.where(valid,a,-float('inf'))
    if MODE & 2:
        return tl.exp(a).to(tl.bfloat16)
    return libdevice.exp(a).to(tl.bfloat16)

@triton.jit
def _both(Q,K,V,G,L,D,A,R,S,T,Q0,Q1,Q2,K0,K1,K2,V0,V1,V2,G0,G1,G2,L0,L1,
          ROW:tl.constexpr,B:tl.constexpr,C:tl.constexpr,MODE:tl.constexpr,ORDER:tl.constexpr):
    # Both sweeps reduce a full 64-wide tile before advancing to the next one.
    h=tl.program_id(1)
    block=tl.program_id(0)
    if ORDER:
        block=tl.program_id(1)
        h=tl.program_id(0)
        if ROW:block=tl.cdiv(T,B)-1-block
    Q+=h//4*Q0+h%4*Q1
    K+=h//4*K0+h%4*K1
    V+=h//4*V0+h%4*V1
    G+=h//4*G0+h%4*G1
    L+=h//4*L0+h%4*L1
    D+=h*T
    i=block*B+tl.arange(0,B)
    f=tl.arange(0,128)
    addr=(h//4*T*4+h%4+i[:,None]*4)*128+f[None,:]
    acc=tl.full((B,128),0.,tl.float32)
    if ROW:
        q=tl.load(Q+i[:,None]*Q2+f[None,:],i[:,None]<T,0.)
        g=tl.load(G+i[:,None]*G2+f[None,:],i[:,None]<T,0.)
        l=tl.load(L+i,i<T,0.)
        d=tl.load(D+i,i<T,0.)
        for r in range(0,tl.cdiv((block+1)*B,C)):
            j=r*C+tl.arange(0,C)
            k=tl.load(K+j[:,None]*K2+f[None,:],j[:,None]<T,0.)
            v=tl.load(V+j[:,None]*V2+f[None,:],j[:,None]<T,0.)
            p=_prob(tl.dot(q,tl.trans(k)),l[:,None],i[:,None]>=j[None,:],MODE)
            w=(tl.dot(g,tl.trans(v))-d[:,None])*p.to(tl.float32)
            w=(w*0.08838834764831845).to(tl.bfloat16)
            acc=tl.dot(w,k,acc)
        tl.store(A+addr,acc,i[:,None]<T)
    else:
        k=tl.load(K+i[:,None]*K2+f[None,:],i[:,None]<T,0.)
        v=tl.load(V+i[:,None]*V2+f[None,:],i[:,None]<T,0.)
        second=tl.full((B,128),0.,tl.float32)
        for r in range(block*B//C,tl.cdiv(T,C)):
            j=r*C+tl.arange(0,C)
            q=tl.load(Q+j[:,None]*Q2+f[None,:],j[:,None]<T,0.)
            g=tl.load(G+j[:,None]*G2+f[None,:],j[:,None]<T,0.)
            l=tl.load(L+j,j<T,0.)
            d=tl.load(D+j,j<T,0.)
            p=_prob(tl.dot(k,tl.trans(q)),l[None,:],(j[None,:]>=i[:,None])&(j[None,:]<T),MODE)
            w=(tl.dot(v,tl.trans(g))-d[None,:])*p.to(tl.float32)
            w=(w*0.08838834764831845).to(tl.bfloat16)
            second=tl.dot(p,g,second)
            acc=tl.dot(w,q,acc)
        tl.store(R+addr,acc,i[:,None]<T)
        tl.store(S+addr,second,i[:,None]<T)

def forward(q,k,v):
    return torch.ops.aten._scaled_dot_product_efficient_attention(q,k,v,None,True,0.,True,scale=128**-.5)
def base(q,k,v,g,o,l,seed,off):
    return torch.ops.aten._scaled_dot_product_efficient_attention_backward(g,q,k,v,None,o,l,seed,off,0.,[True,True,True,False],True,scale=128**-.5)[:3]
def sweep(q,k,v,g,o,l,mode=0,config=((64,64,4,1),(64,64,4,1)),order=False):
    t=q.shape[2]
    assert q.shape==(8,4,t,128) and l.shape[:2]==(8,4) and l.stride(-1)==1
    for x in (q,k,v,g,o):assert x.shape==q.shape and x.dtype==torch.bfloat16 and x.stride(-1)==1
    d=torch.empty((32,t),device=q.device,dtype=torch.float32)
    if order:
        import balance
        balance.delta(o,g,d,t)
    else:_delta[(triton.cdiv(t,64),32)](o,g,d,t,*o.stride()[:3],*g.stride()[:3],64,num_warps=1)
    outputs=[torch.empty((8,t,4,128),device=q.device,dtype=q.dtype).transpose(1,2) for _ in range(3)]
    for row,(b,c,n,s) in zip([True,False],config):
        grid=(32,triton.cdiv(t,b)) if order else (triton.cdiv(t,b),32)
        _both[grid](q,k,v,g,l,d,*outputs,t,*q.stride()[:3],*k.stride()[:3],*v.stride()[:3],*g.stride()[:3],*l.stride()[:2],
            row,b,c,mode,order,num_warps=n,num_stages=s,enable_fp_fusion=False)
    return outputs

def sample(t):
    from pad import rand
    q,g=[rand(t,8,4,128).permute(1,2,0,3) for _ in range(2)]
    k,v=[rand(t,8,128).transpose(0,1)[:,None].expand(8,4,t,128) for _ in range(2)]
    return q,k,v,g,*forward(q,k,v)

def diff(a,b):return [int((x.view(torch.int16)!=y.view(torch.int16)).sum())for x,y in zip(a,b)]

if __name__=='__main__':
    import os,json,sys
    from pathlib import Path
    from pad import start,time_ms,sha
    dst,inp=map(Path,sys.argv[1:3])
    mode=int(sys.argv[3])
    start(431)
    report=[]
    for t in (64,129,607,1349,1669):
        u=sample(t)
        expected=base(*u)
        def call():return sweep(*u[:6],mode)
        y=call()
        r=dict(t=t,diff=diff(expected,y),strides=[list(v.stride())for v in (*u[:6],*expected)],ms=[time_ms(lambda:base(*u)),time_ms(call)])
        print(t,r['diff'],r['ms'],flush=True)
        report.append(r)
    with dst.open('x')as f:json.dump(dict(code=sha(Path(__file__)),pad=sha(Path(__file__).with_name('pad.py')),mode=mode,rows=report,torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES']),f,indent=2)
