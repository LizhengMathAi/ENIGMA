"""Change the cut between the two contractions of the same probability adjoint.

The workspace is indexed by one group of independent (sample, head) pairs.
The reduction tree of dQ is imposed explicitly, independent of group width.
"""
import torch, triton
import triton.language as tl
import math,struct

@triton.jit
def _rows(D,O,R,N:tl.constexpr):
    r=tl.program_id(0)*16+tl.arange(0,16)
    lane=tl.arange(0,8)
    offsets=r[:,None]*128+lane[None,:]*8
    acc=tl.full((16,8),0.,tl.float32)
    for i in tl.static_range(16):
        j=offsets+(i//8)*64+i%8
        a=tl.load(D+j,r[:,None]<N,0.).to(tl.float32)
        b=tl.load(O+j,r[:,None]<N,0.).to(tl.float32)
        acc=acc+a*b
    for m in tl.static_range(3):
        even,odd=tl.split(tl.permute(tl.reshape(acc,(16,2,4>>m)),(0,2,1)))
        acc=even+odd
    tl.store(R+r,tl.reshape(acc,(16,)),r<N)

@triton.jit
def _columns(Q,K,V,D,L,R,DK,DV,A,base,
             N:tl.constexpr,P:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
             W:tl.constexpr):
    group=tl.program_id(1)
    h=base+group
    j=tl.program_id(0)*W+tl.arange(0,W)
    z=tl.arange(0,128)
    rows=h*N*128+j[:,None]*128+z[None,:]
    k=tl.load(K+rows,j[:,None]<N,0.)
    v=tl.load(V+rows,j[:,None]<N,0.)
    dk=tl.full((W,128),0.,tl.float32)
    dv=tl.full((W,128),0.,tl.float32)
    for rev in range(P//64):
        i=P-64-rev*64+tl.arange(0,64)
        offsets=h*N*128+i[:,None]*128+z[None,:]
        q=tl.load(Q+offsets,i[:,None]<N,0.)
        d=tl.load(D+offsets,i[:,None]<N,0.)
        ell=tl.inline_asm_elementwise('mul.rn.f32 $0, $1, 0f3fb8aa3b;',constraints='=f,f',
                                     args=[tl.load(L+h*N+i,i<N,0.)],dtype=tl.float32,is_pure=True,pack=1)
        rho=tl.load(R+h*N+i,i<N,0.)
        score=tl.dot(k,tl.trans(q))
        scaled=tl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;',constraints='=f,f,f',args=[score,tl.full((W,64),C,tl.float32)],dtype=tl.float32,is_pure=True,pack=1)
        p=tl.exp2(scaled-ell[None,:])
        dp=tl.dot(v,tl.trans(d))
        g=(p*(dp-rho[None,:])).to(tl.bfloat16)
        tl.store(A+(group*P+j[:,None])*P+i[None,:],g)
        dv=tl.dot(p.to(tl.bfloat16),d,dv)
        dk=tl.dot(g,q,dk)
    tl.store(DK+rows,dk*S,j[:,None]<N)
    tl.store(DV+rows,dv,j[:,None]<N)

@triton.jit
def _partials(A,K,T,base,N:tl.constexpr,P:tl.constexpr,G:tl.constexpr,BM:tl.constexpr,BD:tl.constexpr):
    seg=tl.program_id(1)
    group=tl.program_id(2)
    h=base+group
    i=tl.program_id(0)//(128//BD)*BM+tl.arange(0,BM)
    z=tl.program_id(0)%(128//BD)*BD+tl.arange(0,BD)
    accum=tl.full((BM,BD),0.,tl.float32)
    for col in range(seg,P//64,G):
        j=col*64+tl.arange(0,64)
        ds=tl.load(A+(group*P+j[:,None])*P+i[None,:])
        k=tl.load(K+h*N*128+j[:,None]*128+z[None,:],j[:,None]<N,0.)
        tile=tl.dot(tl.trans(ds),k)
        accum=tl.inline_asm_elementwise('add.ftz.f32 $0, $1, $2;',constraints='=f,f,f',args=[accum,tile],
                                         dtype=tl.float32,is_pure=True,pack=1)
    tl.store(T+((group*G+seg)*P+i[:,None])*128+z[None,:],accum)

@triton.jit
def _final(T,Y,base,N:tl.constexpr,P:tl.constexpr,G:tl.constexpr,S:tl.constexpr):
    ix=tl.program_id(0)*1024+tl.arange(0,1024)
    group=tl.program_id(1)
    total=tl.full((1024,),0.,tl.float32)
    for seg in tl.static_range(G):
        total+=tl.load(T+(group*G+seg)*P*128+ix)
    tl.store(Y+(base+group)*N*128+ix,total*S,ix<N*128)

def transform(d,q,k,v,o,l,group=3,w=64,warps=4,stages=2,bm=64,bd=128,parts=None):
    b,h,n,c=q.shape
    assert d.shape==k.shape==v.shape==o.shape==q.shape and c==128 and h==12 and (b*h)%group==0
    assert all(x.dtype==torch.bfloat16 and x.is_cuda for x in (d,q,k,v,o)) and l.shape==(b,h,n)
    assert w in (32,64) and bm in (32,64) and bd in (32,64,128) and n<=20280 and group<=4
    s=struct.unpack('f',struct.pack('f',128**-.5))[0]
    scale=128**-.5*math.log2(math.e)
    p=triton.cdiv(n,64)*64
    g=parts or triton.cdiv(torch.cuda.get_device_properties(q.device).multi_processor_count,b*h)
    d,q,k,v,o,l=[x.contiguous() for x in (d,q,k,v,o,l)]
    r=torch.empty_like(l)
    a=q.new_empty((group,p,p))
    t=r.new_empty((group,g,p,c))
    y,dk,dv=(torch.empty_like(q) for _ in range(3))
    _rows[(triton.cdiv(b*h*n,16),)](d,o,r,b*h*n)
    for start in range(0,b*h,group):
        _columns[(p//w,group)](q,k,v,d,l,r,dk,dv,a,start,n,p,s,scale,w,num_stages=stages,num_warps=warps)
        _partials[(p//bm*(128//bd),g,group)](a,k,t,start,n,p,g,bm,bd,num_warps=4,num_stages=3)
        _final[(triton.cdiv(n*c,1024),group)](t,y,start,n,p,g,s)
    return tuple(x.transpose(1,2).contiguous().transpose(1,2) for x in (y,dk,dv))
