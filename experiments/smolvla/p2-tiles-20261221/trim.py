"""Remove masked tails before the dependent contraction chain and keep the original value sum."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import context  # noqa: F401
from partition import angles
import readout


@triton.jit
def _route(
    X, S, C, Z, T: tl.constexpr, N: tl.constexpr, H: tl.constexpr, L: tl.constexpr, ROT: tl.constexpr
):
    p = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = p // 32
    d = p % 32
    b = row // (H * L)
    i = row % L
    h = (row // L) % H
    src = ((b * T + i) * H + h) * 64 + d
    x = tl.load(X + src, i < T, 0.0)
    y = tl.load(X + src + 32, i < T, 0.0)
    if ROT:
        s = tl.load(S + (b * N + i) * 32 + d)
        c = tl.load(C + (b * N + i) * 32 + d)
        a = (x.to(tl.float32) * c - y.to(tl.float32) * s).to(tl.bfloat16)
        w = (y.to(tl.float32) * c + x.to(tl.float32) * s).to(tl.bfloat16)
        tl.store(Z + row * 64 + d, a.to(tl.float32))
        tl.store(Z + row * 64 + d + 32, w.to(tl.float32))
    else:
        tl.store(Z + row * 64 + d, x)
        tl.store(Z + row * 64 + d + 32, y)


@triton.jit
def _soft(X, M, Y, SM: tl.constexpr, T: tl.constexpr, L: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    b = tl.program_id(0) * R // (15 * T)
    col = tl.arange(0, 32)
    high = tl.full((R, 32), -float("inf"), tl.float32)
    vals = ()
    for j in tl.static_range((T + 31) // 32):
        i = col + 32 * j
        x = tl.load(X + row[:, None] * T + i[None, :], i[None, :] < T, 0.0)
        live = tl.load(M + b * SM + i, i < T, 0)
        z = tl.where(live[None, :], x * 0.125, -float("inf"))
        high = tl.maximum(high, z)
        vals += (z,)
    top = tl.max(high, 1)
    total = tl.full((R, 32), 0.0, tl.float32)
    num = ()
    for j in tl.static_range((T + 31) // 32):
        z = libdevice.exp(vals[j] - top[:, None])
        total += z
        num += (z,)
    den = tl.sum(total, 1)
    for j in tl.static_range((T + 31) // 32):
        i = col + 32 * j
        tl.store(Y + row[:, None] * L + i[None, :], tl.div_rn(num[j], den[:, None]), i[None, :] < L)
    for j in tl.static_range((T + 31) // 32, (L + 31) // 32):
        i = col + 32 * j
        tl.store(Y + row[:, None] * L + i[None, :], 0.0, i[None, :] < L)


def attend(q, k, v, rot, mask, n):
    b, t = q.shape[:2]
    s, c = rot

    def pack(x, h, length, r):
        assert x.is_contiguous()
        z = x.new_empty((b * h, length, 64), dtype=torch.float32 if r else torch.bfloat16)
        _route[(b * h * length // 8,)](
            x, s, c, z, t, s.stride(0) // 32, h, length, r, enable_fp_fusion=False
        )
        return z

    a = pack(q, 15, t, True)
    z = pack(k, 5, t, True)
    u = pack(v, 5, n, False)
    score = torch.bmm(a.view(b * 5, -1, 64), z.transpose(1, 2))
    prob = q.new_empty((b * 5, 3 * t, n))
    _soft[(b * 15 * t // 4,)](score, mask, prob, mask.stride(0), t, n, 4, enable_fp_fusion=False)
    return torch.bmm(prob, u).view(b, 15, t, 64).transpose(1, 2).reshape(b, t, 960)


@torch.no_grad()
def frozen(joint, p, mask, ids, t=208, gate=None, layout=1, scale=readout.norm):
    b = len(p)
    assert b % 16 == 0 and 192 <= t <= 240 and t % 4 == 0
    if mask[:, 240, t:240].any().item():
        return readout.frozen(joint, p, mask, ids, True, True)
    p = p[:, :t].contiguous()
    rot = angles(ids, 64)
    table = p.new_empty((b, 16, 2, 240, 5, 64), dtype=torch.bfloat16)
    table[:, :, :, t:].zero_()
    for i, layer in enumerate(joint.get_vlm_model().text_model.layers):
        u = layer.self_attn
        h = scale(layer.input_layernorm, p)
        k = u.k_proj(h).view(b, t, 5, 64)
        v = u.v_proj(h).view(b, t, 5, 64)
        table[:, i, 0, :t].copy_(k)
        table[:, i, 1, :t].copy_(v)
        if i == 15:
            break
        q = u.q_proj(h).view(b, t, 15, 64)
        y = attend(q, k, v, rot, mask[:, 240, :240], 241 if i % 2 else 291)
        if layout and not i % 2:
            if layout == 1:
                y = torch.nn.functional.pad(y, (0, 0, 0, 1))[:, :t]
                o = u.o_proj(y)
            else:
                y = torch.nn.functional.pad(y, (0, 0, 0, 291 - t))[:, :241]
                o = u.o_proj(y)[:, :t].contiguous()
        else:
            o = u.o_proj(y)
        o += p
        m = layer.mlp
        x = scale(layer.post_attention_layernorm, o)
        g = m.gate_proj(x)
        v = m.up_proj(x)
        p = m.down_proj(m.act_fn(g) * v if gate is None else gate(g, v))
        p += o
    return table
