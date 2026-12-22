"""Interleave resident products by the cumulative byte count of staged products."""
import torch
import numpy as np
from active import Active
from point import point
from joint import evaluate

class Route(Active):
    def __init__(self,capacity,w,slots,joint):
        super().__init__(capacity,w)
        self.slots=slots
        self.joint=joint
        self.data=None
    def bind(self,pending,create,scale):
        assert self.data is None
        self.data=pending,create,scale
    @torch.no_grad()
    def step(self,opt):
        original=opt.param_groups
        w=self.w
        group=original[0]
        recycle=hasattr(self,'retain')
        assert group['params'][0] is w and (w.grad is None)==recycle and not group['amsgrad']
        pending,create,scale=self.data
        self.data=None
        first=not self.stats
        if first:
            # Preserve the exact dictionary updated by the scheduler. A copy
            # would keep the first learning rate on later updates.
            params=group['params']
            group['params']=params[1:]
            try:self.prepare(opt)
            finally:group['params']=params
        assert all(any(g is o for o in original) for g,*_ in [*self.stay,*self.windows])
        ids=self.ids
        host=ids.cpu()
        part=w.index_select(0,ids)
        part.grad=self.compact if recycle else w.grad.index_select(0,ids)
        if recycle:del self.compact
        w.grad=None
        keys=('exp_avg','exp_avg_sq')
        state=opt.state[w]
        if first:
            assert not state and len(self.trace)==1
            state['step']=torch.zeros((),dtype=torch.float32)
            for k in keys:
                state[k]=torch.from_numpy(np.zeros(w.shape,dtype=np.uint16)).view(torch.bfloat16)
            self.stats.update(active_rows=self.trace,dense_host_bytes=2*w.nbytes)
        opt.state[part]=dict(step=state['step'],**{k:state[k].index_select(0,host).to(w.device) for k in keys})
        try:
            opt.param_groups=[dict(group,params=[part])]
            opt.step()
            w.mul_(1.-group['lr']*group['weight_decay'])
            w.index_copy_(0,ids,part)
            for k in keys:state[k].index_copy_(0,host,opt.state[part][k].cpu())
        finally:
            del opt.state[part]
            opt.param_groups=original
        def emit(group,p,slot=None):
            item=opt.state[p]
            if first:
                assert not item and group['betas']==(.9,.95) and group['eps']==1.e-8
                item['step']=torch.zeros((),dtype=torch.float32)
                if slot is None:
                    for k in keys:item[k]=torch.zeros_like(p)
            t=item['step']
            t.add_(1.)
            args=group['lr'],int(t.item()),group['weight_decay']
            m,v=slot.unbind() if slot is not None else (item[keys[0]],item[keys[1]])
            if self.joint and p in pending:
                plan,bag=pending.pop(p)
                assert p.grad is None and len(bag)==16
                evaluate(plan,p,m,v,scale,*args)
                bag.clear()
            else:
                create(p)
                point(p,p.grad,m,v,*args)
                p.grad=None
            self.counter['calls']+=1
            self.counter['coordinates']+=p.numel()
        resident=self.stay
        if recycle:
            largest=resident[0]
            assert largest[1].shape==w.shape and largest[1] is not w
            emit(*largest)
            resident=resident[1:]
        buffers=[torch.empty(self.max_size,dtype=torch.bfloat16,device='cuda') for _ in range(self.slots)]
        main=torch.cuda.current_stream()
        self.up.wait_stream(main)
        ready=[None]*self.slots
        # Use bytes for both independent summations to give large windows
        # more resident work and avoid stalling on an unbalanced last tile.
        all_local=sum(p.nbytes for _,p in resident)
        all_remote=sum(p.nbytes for _,p,_ in self.windows)
        local=0
        remote=0
        j=0
        for i,(g,p,cpu) in enumerate(self.windows):
            lane=i%self.slots
            gpu=buffers[lane][:cpu.numel()].view_as(cpu)
            if ready[lane] is not None:self.up.wait_event(ready[lane])
            with torch.cuda.stream(self.up):
                if first:gpu.zero_()
                else:gpu.copy_(cpu,non_blocking=True)
            remote+=p.nbytes
            while local*all_remote<remote*all_local:
                group,q=resident[j]
                emit(group,q)
                local+=q.nbytes
                j+=1
            main.wait_stream(self.up)
            emit(g,p,gpu)
            self.down.wait_stream(main)
            with torch.cuda.stream(self.down):
                cpu.copy_(gpu,non_blocking=True)
                ready[lane]=self.down.record_event()
            opt.state[p]['exp_avg'],opt.state[p]['exp_avg_sq']=cpu.unbind()
        self.down.synchronize()
        assert j==len(resident) and not pending
