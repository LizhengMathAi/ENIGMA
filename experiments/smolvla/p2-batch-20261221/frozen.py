"""Compact frozen readout. Preserve every softmax lane but suppress zero terms in the contractions."""

import triton
import triton.language as tl
import torch


@triton.jit
def _project(
    X, S, C, Z, T: tl.constexpr, H: tl.constexpr, N: tl.constexpr, G: tl.constexpr, ROT: tl.constexpr
):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = idx // 32
    d = idx % 32
    h = (row // N) % 15
    i = row % N
    b = row // (15 * N)
    dst = row * 64 + d
    base = ((b * 241 + i) * H + h // G) * 64 + d
    x = tl.load(X + base, mask=i < 240, other=0.0)
    y = tl.load(X + base + 32, mask=i < 240, other=0.0)
    if ROT:
        s = tl.load(S + (b * T + i) * 32 + d, mask=i < 240, other=0.0)
        c = tl.load(C + (b * T + i) * 32 + d, mask=i < 240, other=0.0)
        a = (x.to(tl.float32) * c - y.to(tl.float32) * s).to(tl.bfloat16)
        z = (y.to(tl.float32) * c + x.to(tl.float32) * s).to(tl.bfloat16)
        tl.store(Z + dst, a.to(tl.float32))
        tl.store(Z + dst + 32, z.to(tl.float32))
    else:
        tl.store(Z + dst, x)
        tl.store(Z + dst + 32, y)


@triton.jit
def _mask(X, M, Z, N: tl.constexpr, SM: tl.constexpr):
    # Eight consecutive rows per program. Only the first 240 columns have live sources.
    off = tl.program_id(0) * 8
    j = tl.arange(0, 512)
    i = off + tl.arange(0, 8)
    b = off // (15 * 240)
    keep = tl.load(M + b * SM + j, mask=j < 240, other=0)
    x = tl.load(X + i[:, None] * 240 + j[None, :], mask=j[None, :] < 240, other=0.0)
    z = tl.where(keep[None, :], x * 0.125, -3.4028234663852886e38)
    tl.store(Z + i[:, None] * N + j[None, :], z, mask=j[None, :] < N)


def compact(q, k, v, tables, mask, wide=False):
    b = q.shape[0]
    n = mask.shape[-1]
    s, c = tables

    def pack(x, nrows, rot):
        z = torch.empty(
            (b * 15, nrows, 64), device=x.device, dtype=torch.float32 if rot else torch.bfloat16
        )
        assert x.is_contiguous() and x.size(1) == 241 and x.size(-1) == 64 and b % 16 == 0
        _project[(b * 15 * nrows // 8,)](
            x,
            s,
            c,
            z,
            s.stride(0) // 32,
            x.shape[2],
            nrows,
            15 // x.shape[2],
            rot,
            enable_fp_fusion=False,
        )
        return z

    a = pack(q, 240, True)
    z = pack(k, 240, True)
    logits = torch.bmm(a, z.transpose(1, 2))
    valid = mask[:, 240, :240]
    masked = logits.new_empty(b * 15, 240, n)
    _mask[(b * 15 * 30,)](logits, valid, masked, n, valid.stride(0))
    p = masked.softmax(-1).bfloat16()
    count = n if wide else 240
    u = pack(v, count, False)
    y = torch.bmm(p[:, :, :count], u)
    out = y.view(b, 15, 240, 64).transpose(1, 2).reshape(b, 240, 960)
    # Retain original striding for the alternating batched projection.
    return torch.nn.functional.pad(out, (0, 0, 0, n - 240))[:, :241]
