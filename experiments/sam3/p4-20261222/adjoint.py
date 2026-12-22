"""Compute directly in either spatial index system around both contraction pairs."""

import torch
import triton
import triton.language as tl
from gates import IdentityWithZeros


@triton.jit
def _spatial(X, Y, G, R, D, WIN: tl.constexpr, MODE: tl.constexpr, RECORD: tl.constexpr):
    p = tl.program_id(0)
    c = tl.arange(0, 1024)
    a = p * 1024 + c
    if WIN:
        # Decompose the image index as (i,u,j,v) and swap u,j.
        b = (((p // 1728 * 3 + p % 72 // 24) * 24 + p // 72 % 24) * 24 + p % 24) * 1024 + c
    else:
        b = a
    if MODE == 0:
        tl.store(R + b, tl.load(X + a))
    elif MODE == 1:
        tl.store(R + a, tl.load(X + b))
    elif MODE == 2:
        x = tl.load(X + a).to(tl.float32)
        y = tl.load(Y + b).to(tl.float32)
        f = tl.load(G).to(tl.float32)
        d = (y * f).to(tl.bfloat16)
        tl.store(R + a, x + d.to(tl.float32))
        if RECORD:
            tl.store(D + a, d)
    else:
        x = tl.load(X + a).to(tl.bfloat16)
        f = tl.load(G).to(tl.float32)
        tl.store(R + b, x.to(tl.float32) * f)


class Enter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        assert x.shape == (1, 72, 72, 1024) and x.is_contiguous() and x.dtype == torch.float32
        y = x.new_empty((9, 24, 24, 1024), dtype=torch.bfloat16)
        _spatial[(5184,)](x, None, None, y, None, True, 0, False)
        return y

    @staticmethod
    def backward(ctx, g):
        y = g.new_empty((1, 72, 72, 1024), dtype=torch.float32)
        _spatial[(5184,)](g.contiguous(), None, None, y, None, True, 1, False)
        return y


class Leave(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, g, win, store):
        assert x.is_contiguous() and x.shape == (1, 72, 72, 1024) and x.dtype == torch.float32
        assert y.numel() == x.numel() and y.dtype == g.dtype == torch.bfloat16 and g.numel() == 1
        ctx.win, ctx.shape = win, y.shape
        ctx.save_for_backward(g)
        z = torch.empty_like(x)
        d = torch.empty_like(x, dtype=g.dtype) if store is not None else None
        _spatial[(5184,)](x, y.contiguous(), g, z, d, win, 2, d is not None, enable_fp_fusion=False)
        if d is not None:
            store(x, d)
        return z

    @staticmethod
    def backward(ctx, dz):
        (g,) = ctx.saved_tensors
        dy = g.new_empty(ctx.shape)
        _spatial[(5184,)](dz.contiguous(), None, g, dy, None, ctx.win, 3, False)
        return dz, dy, None, None, None


def install(trunk):
    from types import MethodType

    def call(self, x):
        if not self.training:
            return self._ordinary(x)
        u, v = self._factors
        if u is None:
            x = IdentityWithZeros.apply(x, *self.norm1.parameters(), *self.attn.parameters())
        else:
            a = self.norm1(x)
            assert self.window_size in (0, 24)
            win = bool(self.window_size)
            z = self.attn(Enter.apply(a) if win else a.bfloat16())
            store = getattr(self, "_record", None) if v is not None else None
            x = Leave.apply(x, z, u, win, store)
        if v is None:
            return IdentityWithZeros.apply(x, *self.norm2.parameters(), *self.mlp.parameters())
        return Leave.apply(x, self.mlp(self.norm2(x)), v, False, None)

    for b in trunk.blocks:
        assert hasattr(b, "_early_cast") and hasattr(b, "_ordinary")
        b.forward = MethodType(call, b)


def words(tr):
    m = tr.model.module.backbone.language_backbone
    original = m.forward

    def call(text, input_boxes=None, device=None):
        if not isinstance(text[0], str) or input_boxes:
            return original(text, input_boxes, device)
        enc = m.encoder
        assert enc.pool_type == "none" and enc.output_tokens
        ids = m.tokenizer(text, context_length=m.context_length).to(device, non_blocking=True)
        k = ids.shape[1]
        embed = enc.token_embedding(ids)
        attn = None if enc.attn_mask is None else enc.attn_mask[:k, :k]
        features = enc.transformer(embed + enc.positional_embedding[:k], attn_mask=attn)
        return ids.eq(0), m.resizer(enc.ln_final(features).transpose(0, 1)), embed.transpose(0, 1)

    m.forward = call
