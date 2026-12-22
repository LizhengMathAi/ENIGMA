"""Mask, exponential normalization and its adjoint at the boundary of a weighted pair."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import torch


@triton.jit
def _normalize(
    X,
    M,
    P,
    G,
    Y,
    SB: tl.constexpr,
    ST: tl.constexpr,
    T: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    BACK: tl.constexpr,
    FMA: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, 32)
    mid = (row // (15 * T)) * SB + row % T * ST
    values = ()
    flags = ()
    weights = ()
    top = tl.full((R, 32), -float("inf"), tl.float32)
    total = tl.full((R, 32), 0.0, tl.float32)
    for j in tl.static_range((N + 31) // 32):
        s = j * 32 + c
        valid = tl.load(M + mid[:, None] + s[None, :], s[None, :] < N, 0)
        i = row[:, None] * N + s[None, :]
        if BACK:
            a = tl.load(P + i, s[None, :] < N, 0.0)
            v = tl.load(G + i, s[None, :] < N, 0.0).to(tl.float32) * a
            total += v
            weights += (a,)
            flags += (valid,)
        else:
            r = tl.load(X + i, s[None, :] < N, 0.0)
            v = tl.where(
                s[None, :] < N, tl.where(valid, r * 0.125, -3.4028234663852886e38), -float("inf")
            )
            top = tl.maximum(top, v)
        values += (v,)
    if not BACK:
        maxval = tl.max(top, 1)
        for j in tl.static_range((N + 31) // 32):
            e = libdevice.exp(values[j] - maxval[:, None])
            total += e
            weights += (e,)
    denom = tl.sum(total, 1)
    for j in tl.static_range((N + 31) // 32):
        s = j * 32 + c
        i = row[:, None] * N + s[None, :]
        if BACK:
            if FMA:
                z = tl.fma(-weights[j], denom[:, None], values[j])
            else:
                z = values[j] - weights[j] * denom[:, None]
            tl.store(Y + i, tl.where(flags[j], z * 0.125, 0.0), s[None, :] < N)
        else:
            tl.store(P + i, tl.div_rn(weights[j], denom[:, None]), s[None, :] < N)


def apply(x, mask, g=None, fma=True):
    b, h, t, n = x.shape
    assert h == 15 and x.is_contiguous() and mask.stride(-1) == 1 and b * h * t % 4 == 0
    output = torch.empty_like(x)
    _normalize[(b * h * t // 4,)](
        x,
        mask,
        output if g is None else x,
        g,
        output,
        *mask.stride()[:2],
        t,
        n,
        4,
        g is not None,
        fma,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
