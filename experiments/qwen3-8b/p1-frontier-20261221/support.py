"""Map a dense triangular bias into its exact index domain. Precondition: unpadded causal sequences."""
import copy
import torch
from triangle import lower


def install(base, grouped):
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS
    from transformers.integrations.sdpa_attention import repeat_kv

    def triangle(module, q, k, v, attention_mask, *, dropout, scaling, sliding_window, **kwargs):
        b,h,t,d=q.shape
        assert (b,h,d)==(1,32,128) and k.shape==v.shape==(1,8,t,128)
        assert dropout==0 and scaling==128**-.5 and sliding_window is None
        if module.layer_idx==0:
            # All 36 recurrences use the same mask. Abort on any padded/packed prefix.
            assert attention_mask.shape==(1,1,t,t) and attention_mask.dtype==torch.bool
            expected=torch.ones_like(attention_mask).tril_()
            torch._assert_async((attention_mask==expected).all(),'mask has holes')
        if grouped:
            def broadcast(x):
                return x[0,:,None].expand(8,4,t,d)
            y=lower(q[0].view(8,4,t,d),broadcast(k),broadcast(v)).reshape(1,32,t,d)
        else:
            y=lower(q,repeat_kv(k,4),repeat_kv(v,4))
        return y.transpose(1,2).contiguous(),None

    # Keep mask construction and every original projection, including rotary arithmetic.
    name='p1_causal_support'
    ALL_ATTENTION_FUNCTIONS.register(name,triangle)
    conf=copy.copy(base.config)
    conf._attn_implementation=name
    for layer in base.model.layers:
        layer.self_attn.config=conf
