"""Cost from index lengths, without layer identifiers; lower to regional Inductor."""
from functools import partial
import torch
from torch.utils.checkpoint import CheckpointPolicy,create_selective_checkpoint_contexts
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from update import model,wrap

def policy(mode,ctx,op,*args,**kwargs):
    save=False
    if op in (torch.ops.aten._scaled_dot_product_flash_attention.default,
              torch.ops.aten._scaled_dot_product_efficient_attention.default):
        q,k,v=args[:3]
        # Work / retained byte proportional to length of the contracted key index.
        save=k.shape[-2]>=2048 or mode in ('wide','all')
    elif mode in ('wide','all') and op in (torch.ops.aten.mm.default,torch.ops.aten.addmm.default):
        a,b=args[:2] if op==torch.ops.aten.mm.default else args[1:3]
        save=(b.shape[0]>=b.shape[1] or mode=='all') and a.shape[0]>=512
    return CheckpointPolicy.MUST_SAVE if save else CheckpointPolicy.PREFER_RECOMPUTE


def context(mode):
    return create_selective_checkpoint_contexts(partial(policy,mode))


def prepare(net,mode):
    # Dynamo guards processor identity. Share only verified stateless instances.
    from diffusers.models.transformers.transformer_wan import WanAttnProcessor
    shared=WanAttnProcessor()
    for sub in net.modules():
        obj=getattr(sub,"processor",None)
        if type(obj) is WanAttnProcessor and not vars(obj):
            sub.processor=shared
    torch._dynamo.config.cache_size_limit=128
    if mode=='base':
        wrap._apply_activation_checkpointing_blocks(net)
    elif mode in ('quad','wide','all'):
        for key,block in net.blocks.named_children():
            net.blocks.register_module(key, checkpoint_wrapper(block,context_fn=partial(context,mode),
                                       preserve_rng_state=False))
    else:
        assert mode=='free'
    # One distinct Dynamo code object per policy. In torch 2.6 the guard for a
    # CheckpointWrapper can otherwise reuse the first context_fn across policies.
    import types
    def execute(self,*args,**kwargs):
        return self.inner(*args,**kwargs)
    fn=types.FunctionType(execute.__code__.replace(co_name='execute_'+mode),globals())
    class Region(torch.nn.Module):
        forward=fn
        def __init__(self,inner):
            super().__init__()
            self.inner=inner
    for key,block in net.blocks.named_children():
        net.blocks.register_module(key,torch.compile(Region(block),fullgraph=True,dynamic=False,backend='inductor'))
    return net


if __name__=='__main__':
    import sys,time,os
    from update import Feed,step,optimizer,save,RUN,digest,Path
    frames=int(sys.argv[1])
    mode=sys.argv[2]
    feed=Feed(frames,'T')
    net=prepare(model(),mode)
    ps=list(net.parameters())
    opt,lr=optimizer(ps,feed.offset)
    report=dict(frames=frames,mode=mode,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                source=digest(Path(__file__)),steps=[])
    for i in range(2):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        row=step(net,ps,opt,lr,feed,i)
        torch.cuda.synchronize()
        row.update(elapsed=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated(),warmup=i==0)
        print(mode,row)
        report['steps'].append(row)
        save(RUN/f'screen-{frames}-{mode}.json',report)
