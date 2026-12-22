"""Reuse actual residual outputs in the two frozen terminal pullbacks of each recurrence."""

import torch
from torch.nn import functional as F
from offload import Store, PLANS


class Joined(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, u, low, w, y):
        assert not w.requires_grad and u.dtype == w.dtype == y.dtype == torch.bfloat16
        ctx.save_for_backward(w)
        return y

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return g, (g.reshape(-1, w.size(0)) @ w).view(1, -1, w.size(1)), g, None, None


def branch(p):
    w = p.base_layer.weight
    a = p.lora_A["default"].weight
    assert not w.requires_grad and p.base_layer.bias is None

    def parts(u):
        main = (
            F.linear(u, w) if u.size(1) <= 192 or not torch.is_grad_enabled() else None
        )
        low = F.linear(F.linear(F.dropout(u, 0.05, True), a), p._factor4)
        return u, main, low

    p.forward = parts
    return w


def bind(layer, middle):
    m = layer.mlp
    attn = layer.self_attn
    wo = branch(attn.o_proj) if middle else None
    wd = branch(m.down_proj)
    saved = {}

    def join(x, pieces, w, key):
        u, main, low = pieces
        if main is None:
            y, version = saved.pop(key)
            assert version == w._version
            return Joined.apply(x, u, low, w, y)
        y = x + (main + low)
        if x.size(1) > 192:
            assert key not in saved
            saved[key] = (y.detach(), w._version)
        return y

    def block(x, *args, position_embeddings, attention_mask=None, **kw):
        assert not args and kw.get("past_key_values") is None
        out, _ = attn(
            layer.input_layernorm(x),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
        )
        r = join(x, out, wo, "o") if middle else x + out
        return join(r, m(layer.post_attention_layernorm(r)), wd, "d")

    layer.forward = block
    return saved


class Residual(Store):
    def __init__(self, plan, capacity):
        self.middle = plan != "last"
        PLANS.update(
            last=(),
            joined=(),
            both=PLANS["pair"],
            bundle=("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"),
        )
        super().__init__(plan, capacity)

    def attach(self, model):
        super().attach(model)
        self.refs = [bind(layer, self.middle) for layer in model.layers]

    def first_input(self, module, args):
        if self.keys:
            super().first_input(module, args)

    def stats(self):
        assert not any(self.refs)
        return super().stats()


if __name__ == "__main__":
    # Install only in this isolated trial; the original runner remains byte-identical.
    import runpy
    from pathlib import Path
    import offload

    offload.Store = Residual
    runpy.run_path(
        str(Path(__file__).with_name("trial_memory.py")), run_name="__main__"
    )
