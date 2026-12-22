"""Stripe complete per-coordinate AdamW states over GPU and bounded pinned slabs."""
from pathlib import Path
import torch


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('cannot check RAM budget')


class Windows:
    def __init__(self, capacity, interleave=False):
        self.interleave=interleave
        self.stats = {}
        self.capacity = capacity
        self.slots = 3

    def prepare(self, opt):
        assert not opt.state and not any(g['amsgrad'] or g['capturable'] or g['fused']
                                         for g in opt.param_groups)
        work = [(g,p) for g in opt.param_groups for p in g['params']]
        assert all(p.dtype == torch.bfloat16 and p.is_contiguous() for g,p in work)
        cap = int(self.capacity*2**30)
        self.stay, remote = [], []
        for g,p in sorted(work, key=lambda pair: -pair[1].nbytes):
            if p.nbytes*2 <= cap or not g['weight_decay']:
                self.stay.append((g,p))
                cap -= 2*p.nbytes
            else:
                remote.append((g,p))
        assert sum(map(len,(self.stay,remote))) == len(work)
        host = sum(2*p.nbytes for g,p in remote)
        assert available() > host + 18*2**30, 'insufficient physical memory'
        self.windows = []
        slab = None
        left = 0
        blocks = 0
        for g,p in remote:
            assert p.nbytes <= 96*2**20
            if left < p.numel()*2:
                assert available() > 16*2**30
                slab = torch.empty(2**29,dtype=torch.bfloat16,pin_memory=True)
                blocks += 1
                left = slab.numel()
            left -= 2*p.numel()
            views = slab[left:left+2*p.numel()].view(2,*p.shape)
            self.windows.append((g,p,views))
        max_size = max(t.numel() for _,_,t in self.windows)
        self.max_size = max_size
        self.up, self.down = torch.cuda.Stream(), torch.cuda.Stream()
        self.stats.update(pinned_bytes=blocks*2**30, moment_bytes_host=host,
                          moment_bytes_gpu=sum(2*p.nbytes for g,p in self.stay),
                          slots=self.slots, window_bytes=max_size*2, windows=len(remote),
                          free_after_pool=available())

    @torch.no_grad()
    def step(self,opt):
        first = not self.stats
        if first:
            self.prepare(opt)
        buffers = [torch.empty(self.max_size, dtype=torch.bfloat16,device='cuda') for _ in range(self.slots)]
        saved = opt.param_groups
        main = torch.cuda.current_stream()
        self.up.wait_stream(main)
        ready = [None]*self.slots
        # Disjoint, resident work can occupy the wait for inbound copies. Bound
        # each large parameter's scratch by splitting its flattened coordinate set.
        local=[]
        aliases=[]
        if self.interleave:
            for g,p in self.stay:
                if p.nbytes<=96*2**20:
                    local.append((g,p))
                    continue
                state=opt.state[p]
                if first:
                    state.update(step=torch.zeros((),dtype=torch.float32),
                                 exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
                blocks=[]
                for start in range(0,p.numel(),2**25):
                    def part(x):
                        return x.view(-1)[start:start+2**25]
                    q=part(p.detach())
                    q.grad=part(p.grad)
                    opt.state[q]=dict(step=state['step'].clone(),exp_avg=part(state['exp_avg']),
                                      exp_avg_sq=part(state['exp_avg_sq']))
                    local.append((g,q))
                    blocks.append(q)
                aliases.append((p,blocks))
        try:
            # Each original coordinate appears in exactly one call. The LR scheduler
            # and global clip operate outside this loop, once per logical update.
            for g,p in ([] if self.interleave else self.stay):
                opt.param_groups = [dict(g,params=[p])]
                opt.step()
            for i,(g,p,cpu) in enumerate(self.windows):
                lane = i % self.slots
                gpu = buffers[lane][:cpu.numel()].view_as(cpu)
                if ready[lane] is not None:
                    self.up.wait_event(ready[lane])
                with torch.cuda.stream(self.up):
                    if first:
                        gpu.zero_()
                    else:
                        gpu.copy_(cpu,non_blocking=True)
                if local:
                    lo=i*len(local)//len(self.windows)
                    hi=(i+1)*len(local)//len(self.windows)
                    for group,q in local[lo:hi]:
                        opt.param_groups=[dict(group,params=[q])]
                        opt.step()
                main.wait_stream(self.up)
                state = opt.state[p]
                if first:
                    state['step'] = torch.zeros((),dtype=torch.float32)
                state['exp_avg'], state['exp_avg_sq'] = gpu.unbind()
                opt.param_groups = [dict(g,params=[p])]
                opt.step()
                self.down.wait_stream(main)
                with torch.cuda.stream(self.down):
                    cpu.copy_(gpu,non_blocking=True)
                    ready[lane] = self.down.record_event()
                state['exp_avg'], state['exp_avg_sq'] = cpu.unbind()
            for p,blocks in aliases:
                opt.state[p]['step'].copy_(opt.state[blocks[0]]['step'])
                for q in blocks:
                    assert opt.state.pop(q)['step'].item()==opt.state[p]['step'].item()
            self.down.synchronize()
            main.wait_stream(self.down)
        finally:
            opt.param_groups = saved
