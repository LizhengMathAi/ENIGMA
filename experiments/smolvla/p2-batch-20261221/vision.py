"""Pack independent output indices of three frozen projections. Validate rounding separately."""

from types import MethodType

import torch
import torch.nn.functional as F


def packed(self, hidden_states, attention_mask=None, **kwargs):
    b, n, c = hidden_states.shape
    q, k, v = (
        F.linear(hidden_states, self._weights, self._bias)
        .view(b, n, 3, self.num_heads, self.head_dim)
        .unbind(2)
    )
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=self.scale,
    )
    return self.out_proj(y.transpose(1, 2).contiguous().view(b, n, c)), None


def merge(encoder):
    for layer in encoder.layers:
        a = layer.self_attn
        modules = [a.q_proj, a.k_proj, a.v_proj]
        assert not a.training and all(not m.weight.requires_grad for m in modules)
        a._weights = torch.cat([m.weight for m in modules])
        a._bias = torch.cat([m.bias for m in modules])
        a.forward = MethodType(packed, a)
