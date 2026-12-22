"""A four-lane vectorized sum of squares and a finite BF16 gating function."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _rms(X, W, Y, EPS: tl.constexpr, LOW: tl.constexpr, R: tl.constexpr, RT: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, 32)
    acc = tl.full((R, 32), 0.0, tl.float32)
    for u in tl.static_range(4):
        s = tl.full((R, 32), 0.0, tl.float32)
        for v in tl.static_range(8):
            d = j * 4 + u + v * 128
            x = tl.load(X + i[:, None] * 960 + d[None, :], d[None, :] < 960, 0.0).to(tl.float32)
            s += x * x
        acc += s
    a = tl.sum(acc, 1) * (1.0 / 960.0) + EPS
    if RT == 0:
        inv = tl.rsqrt(a)
    elif RT == 1:
        inv = libdevice.rsqrt(a)
    else:
        inv = tl.div_rn(1.0, libdevice.sqrt_rn(a))
    for v in tl.static_range(15):
        d = v * 64 + tl.arange(0, 64)
        idx = i[:, None] * 960 + d[None, :]
        z = tl.load(X + idx).to(tl.float32) * inv[:, None]
        if LOW:
            z = z.to(tl.bfloat16).to(tl.float32)
        w = tl.load(W + d).to(tl.float32)
        tl.store(Y + idx, z * w[None, :])


def norm(layer, x, rt=0):
    assert x.is_contiguous() and x.shape[-1] == 960
    out = torch.empty_like(x, dtype=torch.bfloat16)
    _rms[(x.numel() // 960 // 4,)](
        x,
        layer.weight,
        out,
        layer.variance_epsilon,
        x.dtype == torch.bfloat16,
        4,
        rt,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _gate(A, B, T, Y, N: tl.constexpr):
    p = tl.program_id(0) * N + tl.arange(0, N)
    a = tl.load(A + p).to(tl.uint16, bitcast=True).to(tl.int32)
    b = tl.load(B + p).to(tl.float32)
    tl.store(Y + p, tl.load(T + a).to(tl.float32) * b)


def gate(table, x, y):
    assert x.is_contiguous() and y.is_contiguous() and x.numel() % 1024 == 0
    out = torch.empty_like(x)
    _gate[(x.numel() // 1024,)](x, y, table, out, 1024)
    return out


def make_table(act):
    codes = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16)
    return act(codes)
