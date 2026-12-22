"""Bound the live set on both sides of a global norm. One update in flight per instance."""
import os,sys
from pathlib import Path
from contextlib import contextmanager
from collections import defaultdict
import torch
from torch.optim.adamw import adamw
HERE=Path(__file__).resolve().parent
SECOND=HERE.parent/'p0-reconnect-20261221'
sys.path.insert(0,str(SECOND))
from common import PREV,OUT,digest,save,meta,snapshot
from update import clip,step

MiB=2**20

class Parcels:
    def __init__(self,ps,opt,*,evict=True,spill=True,chunk=48,lanes=3):
        self.ps=ps
        self.opt=opt
        self.device=ps[0].device
        self.chunk=chunk
        self.lanes=lanes
        self.evict=evict
        self.spill=spill
        self.out=torch.cuda.Stream(device=self.device)
        self.inc=torch.cuda.Stream(device=self.device)
        self.tiles=[]
        self.used=0
        self.groups=[]
        self.last={}
        self.indices={}
        self.grad={}
        self.capacity=0
        self.norm_order=[]
        self.nbytes=0
        assert len(opt.param_groups)==1 and all(p.is_contiguous() for p in ps)
        groups=clip._group_tensors_by_device_and_dtype([ps],with_indices=True)
        for (device,dtype),([params],idx) in groups.items():
            assert device==self.device and dtype in (torch.bfloat16,torch.float32)
            self.norm_order.extend(idx)
            for p,i in zip(params,idx):
                assert p is ps[i]
                self.indices[p]=i
            batch=[]
            size=0
            for p in params:
                if batch and (size+p.numel())*p.element_size()>chunk*MiB:
                    self.make(batch,size)
                    batch,size=[],0
                batch.append(p)
                size+=p.numel()
            if batch:
                self.make(batch,size)
        assert sorted(self.norm_order)==list(range(len(ps)))

    def make(self,batch,size):
        dtype=batch[0].dtype
        cpu=torch.empty((3 if self.spill else 2,size),dtype=dtype,device='cpu',pin_memory=True)
        self.capacity=max(self.capacity,cpu.nbytes)
        self.nbytes+=cpu.nbytes
        ix=0
        for p in batch:
            st=self.opt.state[p]
            m,v=[x[ix:ix+p.numel()].view_as(p) for x in cpu[:2]]
            if st:
                m.copy_(st['exp_avg'])
                v.copy_(st['exp_avg_sq'])
            else:
                m.zero_()
                v.zero_()
                st['step']=torch.zeros((),device='cpu')
            st.update(exp_avg=m,exp_avg_sq=v)
            if self.spill:
                self.grad[p]=cpu[2,ix:ix+p.numel()].view_as(p)
            ix+=p.numel()
        self.groups.append((batch,cpu))

    @torch.no_grad()
    def collect(self,p):
        i=self.indices[p]
        assert i not in self.last and p.grad is not None
        g=p.grad
        # All consumers of this version have finished accumulating. Retain its own norm.
        self.last[i]=torch._foreach_norm([g],2.)[0]
        self.out.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.out):
            self.grad[p].copy_(g,non_blocking=True)
            g.record_stream(self.out)
        p.grad=None

    def pack(self,x):
        # Only non-parameter dense temporary arrays; reconstruct the original strides.
        if not (self.evict and x.is_cuda and x.dtype==torch.bfloat16 and x.ndim>=2 and
                x.nbytes>=40*MiB and x.shape[-1] in (128,1536,8960) and
                x.numel()==x.untyped_storage().nbytes()//x.element_size() and
                x.untyped_storage().data_ptr() not in self.fixed):
            return x.detach()
        key=(tuple(x.shape),tuple(x.stride()),x.dtype)
        if self.used==len(self.tiles):
            target=torch.empty_strided(x.shape,x.stride(),device='cpu',dtype=x.dtype,pin_memory=True)
            self.tiles.append((key,target))
        kind,target=self.tiles[self.used]
        assert kind==key and target.stride()==x.stride()
        self.used+=1
        self.out.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.out):
            target.copy_(x.detach(),non_blocking=True)
            x.record_stream(self.out)
            event=self.out.record_event()
        return (target,event)

    def unpack(self,obj):
        if torch.is_tensor(obj):
            return obj
        tile,event=obj
        torch.cuda.current_stream().wait_event(event)
        return tile.to(self.device,non_blocking=True)

    @contextmanager
    def context(self):
        self.used=0
        self.last.clear()
        self.fixed={p.untyped_storage().data_ptr() for p in self.ps}
        hooks=[]
        try:
            if self.spill:
                hooks=[p.register_post_accumulate_grad_hook(self.collect) for p in self.ps]
            with torch.autograd.graph.saved_tensors_hooks(self.pack,self.unpack):
                yield
        finally:
            for h in hooks:
                h.remove()
            self.out.synchronize()
            self.inc.synchronize()

    @torch.no_grad()
    def advance(self,ps,opt):
        assert opt is self.opt and all(a is b for a,b in zip(ps,self.ps))
        if self.spill:
            assert len(self.last)==len(ps) and all(p.grad is None for p in ps)
            total=torch.linalg.vector_norm(torch.stack([self.last[i] for i in self.norm_order]),2.)
        else:
            total=clip._get_total_norm([p.grad for p in ps],foreach=True)
        compute=torch.cuda.current_stream()
        self.inc.wait_stream(self.out)
        windows=[torch.empty(self.capacity,dtype=torch.uint8,device=self.device) for _ in range(self.lanes)]
        self.inc.wait_stream(compute)
        done=[None]*self.lanes
        group,=opt.param_groups
        for j,(params,host) in enumerate(self.groups):
            idx=j%self.lanes
            dev=windows[idx][:host.nbytes].view(host.dtype).view_as(host)
            with torch.cuda.stream(self.inc):
                if done[idx] is not None:
                    self.inc.wait_event(done[idx])
                dev.copy_(host,non_blocking=True)
                ready=self.inc.record_event()
            compute.wait_event(ready)
            parts=[p.numel() for p in params]
            m,v=[list(y.view_as(p) for y,p in zip(row.split(parts),params)) for row in dev[:2]]
            if self.spill:
                for p,y in zip(params,dev[2].split(parts)):
                    p.grad=y.view_as(p)
            clip._clip_grads_with_norm_(params,1.,total,foreach=True)
            adamw(params,[p.grad for p in params],m,v,[],[opt.state[p]['step'] for p in params],
                  foreach=None,fused=False,amsgrad=False,beta1=.9,beta2=.99,lr=group['lr'],
                  eps=1e-8,weight_decay=1e-4,maximize=False)
            for p in params:
                p.grad=None
            self.out.wait_stream(compute)
            with torch.cuda.stream(self.out):
                host[:2].copy_(dev[:2],non_blocking=True)
                done[idx]=self.out.record_event()
        compute.wait_stream(self.out)
        opt._opt_called=True
        return total

    def report(self):
        return dict(groups=len(self.groups),windows=self.lanes,window_bytes=self.capacity,
                    pinned_state_and_gradients=self.nbytes,pinned_saved=sum(t.nbytes for _,t in self.tiles),
                    retained_arrays=self.used,evict=self.evict,spill=self.spill)
