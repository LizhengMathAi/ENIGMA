"""Single-device placement with logical per-shard initialization streams."""
from network import BF, Qwen3Config, Qwen3ForCausalLM, Qwen3RotaryEmbedding, Trainer, TunerMixin
from recipe import args, CACHE, sha
from restore import REV
from safetensors import safe_open
import torch, json


def build(source):
    assert torch.cuda.device_count() == 1
    a = args('full')
    device = 'cuda:0'
    weights = CACHE/'model'
    conf = Qwen3Config.from_pretrained(str(weights), local_files_only=True)
    conf._attn_implementation = 'sdpa'
    conf.use_cache = False
    torch.manual_seed(42)
    with torch.device('meta'):
        net = Qwen3ForCausalLM(conf)
    assert len(net.model.layers) == 36 and not conf.tie_word_embeddings
    index = json.loads((weights/'model.safetensors.index.json').read_text())['weight_map']
    assert set(index) == set(dict(net.named_parameters()))
    if source == 'pretrained':
        manifest = json.loads((CACHE/'model.json').read_text())
        assert manifest['revision'] == REV
        for f in sorted(set(index.values())):
            assert sha(weights/f) == manifest['sha256'][f]
    else:
        assert source == 'init'
    gen = [torch.Generator(device=device).manual_seed(42) for _ in range(2)]
    for name, param in list(net.named_parameters()):
        if source == 'init':
            first = name.startswith('model.embed_tokens') or (
                name.startswith('model.layers.') and int(name.split('.')[2]) < 18)
            v = torch.empty(param.shape, device=device, dtype=BF)
            if v.ndim == 1:
                v.fill_(1)
            else:
                v.normal_(0, conf.initializer_range, generator=gen[0 if first else 1])
        else:
            with safe_open(str(weights/index[name]), framework='pt', device='cpu') as f:
                v = f.get_tensor(name).to(device)
        assert v.shape == param.shape and v.dtype == BF
        path, key = name.rsplit('.', 1)
        setattr(net.get_submodule(path), key, torch.nn.Parameter(v))
    net.model.rotary_emb = Qwen3RotaryEmbedding(conf, device=device)
    net.model_meta, net.model_info, net.model_dir = a.model_meta, a.model_info, str(weights)
    torch.manual_seed(42)
    net = TunerMixin.prepare_model(a, net)
    net.train()
    trainable = list(net.named_parameters())
    assert all(p.requires_grad and p.dtype == BF for _, p in trainable)
    names = set(Trainer.get_decay_parameter_names(None, net))
    groups = [dict(params=[p for k, p in trainable if (k in names) == flag],
                   weight_decay=.1 if flag else 0.) for flag in (True, False)]
    cls, kw = Trainer.get_optimizer_cls_and_kwargs(a.training_args, net)
    assert cls == torch.optim.AdamW and kw['betas'] == (.9,.95) and kw['eps'] == 1e-8 and kw['lr'] == .0001
    opt = cls(groups, **kw)
    size = sum(p.numel() for p in net.parameters())
    info = dict(parameters=size, updated=size,
                trainable=[(k,str(p.dtype),list(p.shape),p.device.index,k in names) for k,p in trainable],
                groups=[len(g['params']) for g in groups], optimizer=kw,
                implementation=net.config._attn_implementation)
    return net, net, opt, info
