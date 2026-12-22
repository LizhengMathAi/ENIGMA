"""Keep all three output panels live across the entire hidden summation."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def exact_g(q, a):
    z = q.to(tl.bfloat16).to(tl.float32) + a[None, :]
    return ((z * 0.5) * (1.0 + libdevice.tanh((z + (z * z * z) * 0.044715) * 0.7978845608028654))).to(
        tl.bfloat16
    )


@triton.jit
def _live(X, U, A, V, Y, M: tl.constexpr, J: tl.constexpr, K: tl.constexpr, VT: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 256)
    k = tl.arange(0, K)
    r0 = tl.full((M, 256), 0.0, tl.float32)
    r1 = tl.full((M, 256), 0.0, tl.float32)
    r2 = tl.full((M, 256), 0.0, tl.float32)
    for part in tl.range(3072 // J, num_stages=1):
        j = part * J + tl.arange(0, J)
        z = tl.full((M, J), 0.0, tl.float32)
        for t in range(768 // K):
            col = k + t * K
            h = tl.load(X + i[:, None] * 768 + col[None, :])
            f = tl.load(U + j[:, None] * 768 + col[None, :])
            z = tl.dot(h, tl.trans(f), z)
        g = exact_g(z, tl.load(A + j).to(tl.float32))
        if VT:
            p = V + j[:, None] * 768 + d[None, :]
            r0 = tl.dot(g, tl.load(p), r0)
            r1 = tl.dot(g, tl.load(p + 256), r1)
            r2 = tl.dot(g, tl.load(p + 512), r2)
        else:
            p = V + d[:, None] * 3072 + j[None, :]
            r0 = tl.dot(g, tl.trans(tl.load(p)), r0)
            r1 = tl.dot(g, tl.trans(tl.load(p + 256 * 3072)), r1)
            r2 = tl.dot(g, tl.trans(tl.load(p + 512 * 3072)), r2)
    p = Y + i[:, None] * 768 + d[None, :]
    tl.store(p, r0)
    tl.store(p + 256, r1)
    tl.store(p + 512, r2)


def metadata(kernel):
    ptx = kernel.asm["ptx"]
    return dict(
        registers=kernel.n_regs,
        spills=kernel.n_spills,
        shared=kernel.metadata.shared,
        mma=ptx.count("mma.sync."),
        store_ops=[line.strip() for line in ptx.splitlines() if "st.global" in line][:12],
    )


def live(x, u, a, v, cfg, meta=None):
    m, j, k, n, s, vt = cfg
    assert x.is_contiguous() and v.is_contiguous() and x.numel() % (768 * m) == 0
    y = torch.empty_like(x)
    fn = _live[(x.numel() // (m * 768),)](x, u, a, v, y, m, j, k, vt, num_warps=n, num_stages=s)
    if meta is not None:
        meta.update(metadata(fn))
    return y
