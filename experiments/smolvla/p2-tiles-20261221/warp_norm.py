"""Make the warp match the four-lane accumulators in the CUDA reduction over 960 numbers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ordered(X, W, Y, EPS: tl.constexpr, LOW: tl.constexpr, R: tl.constexpr, PACK: tl.constexpr):
    start = tl.program_id(0) * R * 960
    if PACK:
        p = tl.arange(0, 128 * R)
        base = start + (p // 128) * 960 + p % 128
        s = tl.full((R * 128,), 0.0, tl.float32)
        for v in tl.static_range(8):
            x = tl.load(X + base + v * 128, p % 128 + v * 128 < 960, 0.0).to(tl.float32)
            s += x * x
        ac, bd = tl.split(tl.reshape(s, (R * 32, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        acc = ((a + b) + c) + d
    else:
        p = tl.arange(0, 32 * R)
        base = start + (p // 32) * 960 + p % 32 * 4
        acc = tl.full((R * 32,), 0.0, tl.float32)
        for u in tl.static_range(4):
            s = tl.full((R * 32,), 0.0, tl.float32)
            for v in tl.static_range(8):
                x = tl.load(X + base + u + v * 128, p % 32 * 4 + v * 128 < 960, 0.0).to(tl.float32)
                s += x * x
            acc += s
    inv = tl.rsqrt(tl.sum(tl.reshape(acc, (R, 32)), 1) * (1.0 / 960.0) + EPS)
    i = tl.arange(0, R)
    j = tl.arange(0, 1024)
    addr = start + i[:, None] * 960 + j[None, :]
    x = tl.load(X + addr, j[None, :] < 960, 0.0).to(tl.float32)
    z = x * inv[:, None]
    if LOW:
        z = z.to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + j, j < 960, 0.0).to(tl.float32)
    tl.store(Y + addr, z * w[None, :], j[None, :] < 960)


def ordered(layer, x, r=4, pack=True):
    assert x.is_contiguous() and x.shape[-1] == 960 and x.numel() % (960 * r) == 0
    y = torch.empty_like(x, dtype=torch.bfloat16)
    _ordered[(x.numel() // 960 // r,)](
        x,
        layer.weight,
        y,
        layer.variance_epsilon,
        x.dtype == torch.bfloat16,
        r,
        pack,
        num_warps=r,
        enable_fp_fusion=False,
    )
    return y
