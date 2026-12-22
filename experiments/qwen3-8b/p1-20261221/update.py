"""Single update, no model or optimizer copies. Only the verified P1 recipe is in scope."""
from types import SimpleNamespace,MethodType
from pathlib import Path
import time,torch,os
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from peft.tuners.lora.layer import Linear as PeftLinear
from swift.trainers import Seq2SeqTrainer
from torch.nn.utils import clip_grad_norm_

def left(self,x):
    a=self.lora_A['default'].weight
    b=self.lora_B['default'].weight
    main=self.base_layer(x)
    z=self.lora_dropout['default'](x.float())
    return main+F.linear(F.linear(z,a*4.),b)

def right(self,x):
    a=self.lora_A['default'].weight
    b=self.lora_B['default'].weight
    main=self.base_layer(x)
    z=self.lora_dropout['default'](x.float())
    return main+F.linear(F.linear(z,a),b*4.)

def cached(self,x):
    main=self.base_layer(x)
    z=self.lora_dropout['default'](x.float())
    return main+F.linear(F.linear(z,self.lora_A['default'].weight),self._factor4)

RELAY=os.environ.get('P1_ROUTE','host')=='host'

def move(x,dev):
    if x.device==dev:return x
    return x.cpu().to(dev) if RELAY else x.to(dev)

@torch.no_grad()
def relay_clip(ps):
    # Preserve torch 2.6 clip_grad_norm_ grouping and ordering, replace individual
    # remote scalar copies by an ordered vector. No scalar goes through Python float.
    from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype
    groups=_group_tensors_by_device_and_dtype([[p.grad for p in ps]])
    dev=ps[0].device
    parts=[]
    for ([grads],_) in groups.values():
        norms=torch.stack(torch._foreach_norm(grads,2.))
        parts.append(move(norms,dev))
    norm=torch.linalg.vector_norm(torch.cat(parts),2.)
    if not torch.isfinite(norm):raise RuntimeError('nonfinite norm before clipping')
    scale=torch.clamp(1./(norm+1e-6),max=1.)
    for (device,_),([grads],_) in groups.items():
        torch._foreach_mul_(grads,move(scale,device))
    return norm

def body(layer,x,cos,sin,mask):
    return Qwen3DecoderLayer.forward(layer,x,attention_mask=mask,position_embeddings=(cos,sin))

def install(net,base,mode,variant,backend):
    full=mode=='full'
    assert variant in (('stock','retain','support','joint') if full else ('stock','retain','left','right','cache','replay'))
    assert not base.config.use_cache and base.config._attn_implementation=='sdpa'
    assert len(base.model.layers)==36 and base.config.attention_dropout==0 and not base.config.tie_word_embeddings
    if not full:
        modules=[m for m in net.modules() if isinstance(m,PeftLinear)]
        assert len(modules)==252
        assert all(m.scaling=={'default':4.} and m.lora_dropout['default'].p==.05 and
            m.active_adapters==['default'] and not m.merged and not m.disable_adapters and
            m.lora_A['default'].weight.dtype==torch.float32 and m.lora_B['default'].weight.dtype==torch.float32 and
            not m.lora_variant and m.lora_A['default'].bias is None and m.lora_B['default'].bias is None for m in modules)
        if variant in ('left','right'):
            for m in modules:m.forward=MethodType(left if variant=='left' else right,m)
        if variant in ('cache','replay'):
            for m in modules:m.forward=MethodType(cached,m)
            base._fold_modules=tuple(modules)
    if variant in ('stock','support','replay'):
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':True})
        if not full and not hasattr(base,'_require_grads_hook'):base.enable_input_require_grads()
    elif not full: base.enable_input_require_grads()
    fn=body
    if backend=='inductor':
        torch._dynamo.config.cache_size_limit=64
        torch._inductor.config.pattern_matcher=False
        fn=torch.compile(body,dynamic=True,fullgraph=True,options={'fallback_random':True})
    if backend=='regional':
        # Identical compiled SwiGLU contraction in each of the 36 recurrences.
        # Leave the reduction and SDPA paths in the upstream implementation.
        from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP
        torch._dynamo.config.cache_size_limit=64
        torch._inductor.config.pattern_matcher=False
        mlp=torch.compile(Qwen3MLP.forward,dynamic=True,fullgraph=True,options={'fallback_random':True})
        for layer in base.model.layers:
            layer.mlp.forward=MethodType(mlp,layer.mlp)
    def run(layer,hidden_states,*args,position_embeddings,attention_mask=None,**kwargs):
        assert not args and kwargs.get('past_key_values') is None
        dev=layer.input_layernorm.weight.device
        cos,sin=position_embeddings
        return fn(layer,move(hidden_states,dev),move(cos,dev),move(sin,dev),None if attention_mask is None else move(attention_mask,dev))
    if full or backend!='native':
        for layer in base.model.layers:layer.forward=MethodType(run,layer)
    return variant in ('support','joint')

def window_step(opt):
    # AdamW acts independently on each coordinate after ONE global clip. Bound
    # foreach temporaries while sharing the original parameters and optimizer state.
    saved=opt.param_groups
    windows=[]
    for group in saved:
        buf=[];size=0
        for p in group['params']:
            if buf and size+p.nbytes>512*2**20:
                windows.append(dict(group,params=buf))
                buf=[];size=0
            buf.append(p);size+=p.nbytes
        if buf:windows.append(dict(group,params=buf))
    try:
        opt.param_groups=windows
        opt.step()
    finally:
        opt.param_groups=saved

def sync():
    for d in range(torch.cuda.device_count()):torch.cuda.synchronize(d)
def update(net,base,opt,schedule,records,compact):
    assert len(records)==16 and net.training
    ps=[p for p in net.parameters() if p.requires_grad]
    assert all(p.grad is None for p in ps)
    dev=base.lm_head.weight.device
    ctx=SimpleNamespace(template=SimpleNamespace(sequence_parallel_size=1,padding_free=False),
        args=SimpleNamespace(enable_dft_loss=False,enable_channel_loss=False,tuner_backend='peft',
            average_tokens_across_devices=False),label_smoother=None,_compute_acc=lambda *args,**kw:None)
    lr=opt.param_groups[0]['lr']
    sync()
    for d in range(torch.cuda.device_count()):torch.cuda.reset_peak_memory_stats(d)
    compiled_before=torch._dynamo.utils.counters["stats"]["unique_graphs"]
    start=time.perf_counter()
    folded=getattr(base,'_fold_modules',())
    if folded:
        targets=[m.lora_B['default'].weight for m in folded]
        with torch.no_grad():
            factors=torch._foreach_mul(targets,4.)
        for m,v in zip(folded,factors):m._factor4=v.requires_grad_()
    N=sum(sum(v!=-100 for v in row['labels']) for row in records)
    xs=[torch.tensor([r['ids']],device='cuda') for r in records]
    if compact:
        w=base.model.embed_tokens.weight
        indices,inverse=torch.cat(xs,1).flatten().unique(return_inverse=True)
        ids=inverse.view(1,-1).split([x.shape[1] for x in xs],dim=1)
        table=w.detach().index_select(0,indices).requires_grad_()
    losses=[]
    for j,(x,row) in enumerate(zip(xs,records)):
        batch={'labels':torch.tensor([row['labels']],device=dev)}
        Seq2SeqTrainer.prepare_logits_to_keep(ctx,batch)
        if compact:batch['inputs_embeds']=F.embedding(ids[j],table)
        else:batch['input_ids']=x
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=Seq2SeqTrainer.compute_loss(ctx,net,batch,num_items_in_batch=N)
        losses.append(loss.detach())
        loss.backward()
    if compact:
        assert w.grad is None
        w.grad=torch.zeros_like(w).index_copy_(0,indices,table.grad)
    if folded:
        grads=[m._factor4.grad for m in folded]
        with torch.no_grad():
            torch._foreach_mul_(grads,4.)
        for m,b,g in zip(folded,targets,grads):
            assert b.grad is None
            b.grad=g
            del m._factor4
    assert all(p.grad is not None for p in ps)
    norm=relay_clip(ps) if RELAY and dev.index!=0 else clip_grad_norm_(ps,1.0,error_if_nonfinite=True)
    if compact:window_step(opt)
    else:opt.step()
    schedule.step()
    opt.zero_grad(set_to_none=True)
    sync()
    elapsed=time.perf_counter()-start
    return dict(seconds=elapsed,new_graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"]-compiled_before,supervised=N,input_tokens=sum(x.numel() for x in xs),lr=lr,
        next_lr=opt.param_groups[0]['lr'],losses=[float(x) for x in losses],norm=float(norm),
        allocated=[torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())],
        reserved=[torch.cuda.max_memory_reserved(d) for d in range(torch.cuda.device_count())],
        rows=len(indices) if compact else None)
