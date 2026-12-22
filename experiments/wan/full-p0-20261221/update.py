"""Single-rank Wan full update. Frozen text and video preprocessing lives in inputs/."""
import math
import time
from collections import Counter
from pathlib import Path
import torch
import torch.distributed.tensor
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from diffusers import FlowMatchEulerDiscreteScheduler, WanTransformer3DModel
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from diffusers.training_utils import compute_loss_weighting_for_sd3
from upstream import CACHE, ROOT, REV, functions, digest, json, os, save

flow = functions('functional/diffusion', ['flow_match_xt','flow_match_target'])
wan = functions('models/wan/base_specification',['forward','_normalize_latents'],'WanModelSpecification',
                FF=flow, DiagonalGaussianDistribution=DiagonalGaussianDistribution)
wan.transformer_config = {}
sampling = functions('utils/diffusion',['prepare_sigmas','compute_density_for_timestep_sampling','prepare_loss_weights'],
                     FlowMatchEulerDiscreteScheduler=FlowMatchEulerDiscreteScheduler,
                     compute_loss_weighting_for_sd3=compute_loss_weighting_for_sd3, math=math)
clip = functions('utils/torch', ['clip_grad_norm_','_get_total_norm','_clip_grads_with_norm_',
                 '_get_foreach_kernels_supported_devices','_group_tensors_by_device_and_dtype',
                 '_device_has_foreach_support','_has_foreach_support'], math=math)
warmup = functions('optimizer',['get_constant_schedule_with_warmup']).get_constant_schedule_with_warmup(1000)
wrap = functions('utils/activation_checkpoint',['_apply_activation_checkpointing_blocks'],
                 DIFFUSERS_TRANSFORMER_BLOCK_NAMES=['blocks'],checkpoint_wrapper=checkpoint_wrapper)
DATA = ROOT/'inputs'
RUN = ROOT/'results'
REF = CACHE/'p0-20261221'
# B probes the end of warmup on fresh weights, not a resumed trajectory.
CASES = {'A':([3,4],42,0), 'B':([5,3],142,999), 'T':([0,1],242,0)}


def model():
    torch.manual_seed(42)
    net = WanTransformer3DModel.from_pretrained(CACHE/'model',subfolder='transformer',
            torch_dtype=torch.bfloat16,local_files_only=True).cuda().train().requires_grad_(True)
    counts = Counter()
    for p in net.parameters():
        counts[str(p.dtype)] += p.numel()
    print('weights', counts, 'buffers', [(b.shape,b.dtype) for b in net.buffers()])
    assert sum(counts.values()) == 1418996800
    return net


def optimizer(ps, offset):
    opt = torch.optim.AdamW(ps, lr=5e-5, betas=(0.9,0.99),eps=1e-8,weight_decay=1e-4,fused=False)
    lr = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=warmup)
    if offset:
        lr.last_epoch = offset
        lr._last_lr = [5e-5*warmup(offset)]
        opt.param_groups[0]['lr'] = lr._last_lr[0]
    return opt,lr


def load(part,i):
    r = json.loads((DATA/f'{part}.json').read_text())['rows'][i]
    path = DATA/f'{part}-{i}.pt'
    assert r['file']==path.name and r['sha256']==digest(path)
    return torch.load(path,weights_only=True,map_location='cpu')


class Feed:
    def __init__(self,frames,case):
        ids,self.seed,self.offset=CASES[case]
        self.rows = [(load(frames,i),load('text',i)['text']) for i in ids]
        self.scheduler=FlowMatchEulerDiscreteScheduler()
        self.sigmas=self.scheduler.sigmas.cuda().float()
        self.g=torch.Generator(device='cuda')
        self.reset()

    def reset(self):
        self.g.manual_seed(self.seed)

    def forward(self,index,net):
        fields,ctx=self.rows[index]
        cond={'encoder_hidden_states':ctx.to('cuda',torch.bfloat16).contiguous()}
        lat={k:x.to('cuda',torch.bfloat16).contiguous() for k,x in fields.items()}
        sigma=sampling.prepare_sigmas(self.scheduler,self.sigmas,1,1000,'logit_normal',
                  device=torch.device('cuda'),generator=self.g).view(1,1,1,1,1)
        pred,tgt,s=wan.forward(wan,net,cond,lat,sigma,generator=self.g)
        weights=sampling.prepare_loss_weights(self.scheduler,sigmas=s,flow_weighting_scheme='logit_normal')
        return pred,tgt,weights,s


def objective(pred,target,weights):
    error=weights.float()*(pred.float()-target.float()).pow(2)
    return error.mean(list(range(1,error.ndim))).mean()


def step(net,ps,opt,lr,feed,index,clipper=None):
    rate=opt.param_groups[0]['lr']
    pred,tgt,wt,s=feed.forward(index,net)
    loss=objective(pred,tgt,wt)
    loss.backward()
    if hasattr(clipper,'advance'):
        total=clipper.advance(ps,opt)
    else:
        total=clip.clip_grad_norm_(ps,1.,foreach=True) if clipper is None else clipper(ps)
        opt.step()
    lr.step()
    opt.zero_grad(set_to_none=True)
    return dict(loss=float(loss.detach()),sigma=float(s.item()),norm=float(total),lr=rate,next_lr=lr.get_last_lr()[0])


def snapshot(net,opt,lr,feed):
    ps=list(net.parameters())
    assert len(opt.state)==len(ps) and all(p.grad is None for p in ps)
    return dict(W=[p.detach() for p in ps],m=[opt.state[p]['exp_avg'] for p in ps],
                v=[opt.state[p]['exp_avg_sq'] for p in ps],k=[opt.state[p]['step'] for p in ps],
                buffers=list(net.buffers()),rng=[feed.g.get_state()],schedule=[torch.tensor(
                  [lr.last_epoch,lr._step_count,lr.get_last_lr()[0],opt.param_groups[0]['lr']],dtype=torch.float64)])


def reference(frames,case):
    REF.mkdir(exist_ok=True,parents=True)
    path=REF/f'{frames}-{case}.pt'
    if path.exists():
        raise FileExistsError(path)
    feed=Feed(frames,case)
    net=wrap._apply_activation_checkpointing_blocks(model())
    ps=list(net.parameters())
    opt,lr=optimizer(ps,feed.offset)
    rows=[]
    for i in range(2):
        torch.cuda.reset_peak_memory_stats()
        row=step(net,ps,opt,lr,feed,i)
        row['peak']=torch.cuda.max_memory_allocated()
        print('reference',row)
        rows.append(row)
    state=snapshot(net,opt,lr,feed)
    torch.save(state,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    save(RUN/f'ref-{frames}-{case}.json',dict(frames=frames,case=case,steps=rows,revision=REV,
         gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),source=digest(Path(__file__)),n=len(ps),
         state={k:dict(Counter(str(x.dtype) for x in xs)) for k,xs in state.items()},sha256=digest(path)))


if __name__=='__main__':
    import sys
    reference(int(sys.argv[1]),sys.argv[2])
