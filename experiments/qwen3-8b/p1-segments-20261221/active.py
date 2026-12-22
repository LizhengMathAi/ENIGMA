"""Dense AdamW state with sparse movement of coordinates having nonzero history."""
import numpy as np
import torch
from windows import Windows

class Active(Windows):
    def __init__(self,capacity,w):
        super().__init__(capacity,interleave=True)
        self.w=w
        self.ids=None
        self.trace=[]
    def include(self,keys):
        self.ids=keys if self.ids is None else torch.cat((self.ids,keys)).unique()
        self.trace.append((keys.numel(),self.ids.numel()))

    @torch.no_grad()
    def step(self,opt):
        w=self.w
        group=opt.param_groups[0]
        params=group['params']
        assert params[0] is w and w.grad is not None and group['weight_decay']==.1
        assert self.ids is not None and not group['amsgrad'] and not group['maximize']
        assert w.dtype==torch.bfloat16 and tuple(w.shape)==(151936,4096)
        group['params']=params[1:]
        try:
            super().step(opt)
        finally:
            group['params']=params
        original=opt.param_groups
        idx=self.ids
        host=idx.cpu()
        part=w.index_select(0,idx)
        part.grad=w.grad.index_select(0,idx)
        keys=('exp_avg','exp_avg_sq')
        state=opt.state[w]
        if not state:
            assert len(self.trace)==1
            state['step']=torch.zeros((),dtype=torch.float32)
            # Full dense contiguous CPU buffers. Inactive rows are ordinary
            # numerical zeros. The verifier reads every byte of both tensors.
            for k in keys:
                state[k]=torch.from_numpy(np.zeros(w.shape,dtype=np.uint16)).view(torch.bfloat16)
            self.stats.update(active_rows=self.trace,dense_host_bytes=2*w.nbytes)
        opt.state[part]=dict(step=state['step'],**{k:state[k].index_select(0,host).to(w.device) for k in keys})
        try:
            opt.param_groups=[dict(group,params=[part])]
            opt.step()
            # Apply decoupled decay even on rows outside the entire history.
            w.mul_(1-group['lr']*group['weight_decay'])
            w.index_copy_(0,idx,part)
            for k in keys:state[k].index_copy_(0,host,opt.state[part][k].cpu())
        finally:
            del opt.state[part]
            opt.param_groups=original

def verify(out):
    import os,json,hashlib
    from pathlib import Path
    torch.manual_seed(142)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    baseline=torch.randn((151936,4096),device='cuda',dtype=torch.bfloat16)
    w=baseline.clone()
    b=w.new_ones(128)
    def build(p):
        return torch.optim.AdamW([dict(params=[p,b],weight_decay=.1)],lr=.0001,betas=(.9,.95))
    opt=build(w)
    base=build(baseline)
    stage=Active(1.,w)
    # Isolated single-table proof. The dense remainder is tested at full scale.
    save=Windows.step
    Windows.step=lambda *args:None
    tests=[]
    def diff(a,b):
        return sum(int((i.view(torch.int16)!=j.to(i.device).view(torch.int16)).sum()) for i,j in zip(a.split(2048),b.split(2048)))
    try:
        for seq,lr in [([1,10,111,123],1e-4),([123,5,151935],9.99896e-5),([99,123],.1)]:
            ids=torch.tensor(seq,device='cuda')
            for o in [opt,base]:o.param_groups[0]['lr']=lr
            g=torch.zeros_like(w)
            g[ids]=torch.randn(len(seq),4096,dtype=w.dtype,device='cuda')
            w.grad=baseline.grad=g
            base.step()
            stage.include(ids)
            stage.step(opt)
            assert base.state[baseline]['step']==opt.state[w]['step']
            row=[diff(baseline,w)]+[diff(base.state[baseline][k],opt.state[w][k]) for k in ['exp_avg','exp_avg_sq']]
            tests.append(row)
            print(row,flush=True)
    finally:
        Windows.step=save
    with open(out,'x') as f:json.dump(dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],steps=tests,rows=stage.trace),f,indent=2)

if __name__=='__main__':
    import sys
    from pathlib import Path
    verify(sys.argv[1])
