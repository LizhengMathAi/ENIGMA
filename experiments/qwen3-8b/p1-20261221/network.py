"""Instantiate 36 actual Transformers layers without a CPU copy of the whole state."""
import json,torch
from safetensors import safe_open
from transformers import Qwen3Config,Qwen3ForCausalLM,Trainer,get_cosine_schedule_with_warmup
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
from swift.llm.train.tuner import TunerMixin,get_target_modules
from recipe import args,CACHE,sha
from restore import REV
from itertools import chain
BF=torch.bfloat16
def build(mode,source):
    a=args(mode)
    full=mode=='full'
    assert torch.cuda.device_count()==(2 if full else 1)
    conf=Qwen3Config.from_pretrained(str(CACHE/'model'),local_files_only=True)
    conf._attn_implementation='sdpa'
    conf.use_cache=False
    torch.manual_seed(42)
    with torch.device('meta'):
        net=Qwen3ForCausalLM(conf)
    assert len(net.model.layers)==36 and not conf.tie_word_embeddings
    def owner(name):
        if not full or name.startswith('model.embed_tokens'):return 0
        if name.startswith('model.layers.'):return int(int(name.split('.')[2])>=18)
        return 1
    weights=CACHE/'model'
    index=json.loads((weights/'model.safetensors.index.json').read_text())['weight_map']
    assert set(index)==set(dict(net.named_parameters()))
    if source=='pretrained':
        manifest=json.loads((CACHE/'model.json').read_text())
        assert manifest['revision']==REV
        for f in sorted(set(index.values())):
            assert sha(weights/f)==manifest['sha256'][f]
    else: assert source=='init'
    for name,param in list(net.named_parameters()):
        device='cuda:'+str(owner(name))
        if source=='init':
            v=torch.empty(param.shape,device=device,dtype=BF)
            if v.ndim==1:v.fill_(1)
            else:v.normal_(0,conf.initializer_range)
        else:
            with safe_open(str(weights/index[name]),framework='pt',device='cpu') as f:
                v=f.get_tensor(name).to(device)
        assert v.shape==param.shape and v.dtype==BF
        path,key=name.rsplit('.',1)
        setattr(net.get_submodule(path),key,torch.nn.Parameter(v))
    net.model.rotary_emb=Qwen3RotaryEmbedding(conf,device='cuda:0')
    net.model_meta=a.model_meta
    net.model_info=a.model_info
    net.model_dir=str(weights)
    torch.manual_seed(42)
    if not full:
        targets=sorted(get_target_modules(a,net))
        assert targets==sorted([k+'_proj' for k in ['q','k','v','o','up','down','gate']]),targets
    net=TunerMixin.prepare_model(a,net)
    net.train()
    trainable=[(k,p) for k,p in net.named_parameters() if p.requires_grad]
    if not full:
        assert len(trainable)==504 and all(p.dtype==torch.float32 for _,p in trainable)
    else: assert all(p.dtype==BF for _,p in trainable)
    names=set(Trainer.get_decay_parameter_names(None,net))
    groups=[dict(params=[p for k,p in trainable if (k in names)==flag],weight_decay=.1 if flag else 0.) for flag in (True,False)]
    cls,kw=Trainer.get_optimizer_cls_and_kwargs(a.training_args,net)
    assert cls==torch.optim.AdamW and kw['betas']==(.9,.95) and kw['eps']==1e-8 and kw['lr']==.0001
    opt=cls(groups,**kw)
    base=net if full else net.get_base_model()
    info=dict(parameters=sum(p.numel() for p in net.parameters()),updated=sum(p.numel() for _,p in trainable),
              trainable=[(k,str(p.dtype),list(p.shape),p.device.index,k in names)for k,p in trainable],
              groups=[len(g['params']) for g in groups],optimizer=kw,implementation=base.config._attn_implementation)
    print('model',mode,source,info['parameters'],info['updated'],info['groups'],kw,flush=True)
    return net,base,opt,info
def scheduler(opt,offset):
    for group in opt.param_groups:
        group['initial_lr']=1e-4
    return get_cosine_schedule_with_warmup(opt,num_warmup_steps=9,num_training_steps=163,last_epoch=offset-1)
if __name__=='__main__':
    import sys
    build(sys.argv[1],'init')
