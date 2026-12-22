"""Shared recurrence with dynamic sequence length, fixed Qwen3-8B dimensions."""
from types import MethodType
from typing import List, Optional, Tuple
import torch
from torch import Tensor
import torch.nn.functional as F

Triple = Tuple[Tensor,Tensor,Tensor]


@torch.jit.script
def project(x: Tensor, p: Triple, thin: bool):
    w,a,b = p
    main = F.linear(x,w)
    z = F.dropout(x if thin else x.float(), .05, True)
    r = F.linear(z.to(torch.bfloat16), a.to(torch.bfloat16))
    return main + F.linear(r, b.to(torch.bfloat16)) * 4.


@torch.jit.script
def rms(x: Tensor,w: Tensor):
    f = x.float()
    return w * (f * torch.rsqrt(f.pow(2).mean(-1,keepdim=True) + 1.e-6)).to(torch.bfloat16)


@torch.jit.script
def turn(x: Tensor, c: Tensor, s: Tensor):
    return x*c + torch.cat((-x[...,64:], x[...,:64]),dim=-1)*s


@torch.jit.script
def replicate(x: Tensor):
    return x[:,:,None,:,:].expand(1,8,4,x.size(2),128).reshape(1,32,x.size(2),128)


@torch.jit.script
def recurrence(x: Tensor,c: Tensor,s: Tensor,mask: Optional[Tensor],p: List[Triple],
               g: List[Tensor],thin: bool):
    h = rms(x,g[0])
    q = rms(project(h,p[0],thin).view(1,-1,32,128),g[1]).transpose(1,2)
    k = rms(project(h,p[1],thin).view(1,-1,8,128),g[2]).transpose(1,2)
    v = project(h,p[2],thin).view(1,-1,8,128).transpose(1,2)
    q = turn(q,c,s)
    k = turn(k,c,s)
    if mask is None:
        o = F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=0.08838834764831845,enable_gqa=True)
    else:
        o = F.scaled_dot_product_attention(q,replicate(k),replicate(v),attn_mask=mask,
                                          scale=0.08838834764831845)
    j = x + project(o.transpose(1,2).contiguous().view(1,-1,4096),p[3],thin)
    r = rms(j,g[3])
    return j + project(F.silu(project(r,p[4],thin))*project(r,p[5],thin),p[6],thin)


def apply(base,thin):
    cfg = base.config
    assert (cfg.hidden_size,cfg.intermediate_size,cfg.num_attention_heads,cfg.num_key_value_heads,
            cfg.head_dim,cfg.rms_norm_eps,cfg.hidden_act) == (4096,12288,32,8,128,1.e-6,'silu')
    assert not base.model.has_sliding_layers
    torch._C._jit_set_autocast_mode(False)

    def run(layer,hidden_states,*args,position_embeddings,attention_mask=None,**kw):
        assert not args and kw.get('past_key_values') is None
        assert hidden_states.size(0) == 1 and hidden_states.size(1)>1
        assert hidden_states.dtype == torch.bfloat16
        c,s = position_embeddings
        with torch.autocast('cuda',enabled=False):
            return recurrence(hidden_states,c.unsqueeze(1),s.unsqueeze(1),attention_mask,
                              layer._proj,layer._rms,thin)

    for layer in base.model.layers:
        a,m = layer.self_attn,layer.mlp
        assert a.scaling == 128**-.5
        linears = (a.q_proj,a.k_proj,a.v_proj,a.o_proj,m.gate_proj,m.up_proj,m.down_proj)
        assert all(z.base_layer.bias is None for z in linears)
        layer._proj = [(z.base_layer.weight,z.lora_A['default'].weight,z.lora_B['default'].weight)
                       for z in linears]
        layer._rms = [r.weight for r in [layer.input_layernorm,a.q_norm,a.k_norm,layer.post_attention_layernorm]]
        layer.forward = MethodType(run,layer)
