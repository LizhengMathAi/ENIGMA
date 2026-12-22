"""Seven-product tiles, including a streamed two-sided contraction around a normalized exponential."""

import torch
import triton
import triton.language as tl


@triton.jit
def _seven(a, b, c, d, e, f, g, h):
    p = tl.dot(a + d, e + h)
    q = tl.dot(c + d, e)
    r = tl.dot(a, f - h)
    s = tl.dot(d, g - e)
    t = tl.dot(a + b, h)
    u = tl.dot(c - a, e + f)
    v = tl.dot(b - d, g + h)
    return (p + s) + (v - t), r + t, q + s, (p + r) + (u - q)


@triton.jit
def _norm(a, b, m, den):
    mnew = tl.maximum(m, tl.maximum(tl.max(a, 1), tl.max(b, 1)))
    alpha = tl.exp2((m - mnew) * 0.18033688011112042)
    x = tl.exp2((a - mnew[:, None]) * 0.18033688011112042)
    y = tl.exp2((b - mnew[:, None]) * 0.18033688011112042)
    return x, y, mnew, den * alpha + (tl.sum(x, 1) + tl.sum(y, 1)), alpha


@triton.jit
def _stream(X, Y, M: tl.constexpr, N: tl.constexpr, MODE: tl.constexpr, HALF: tl.constexpr):
    # Each program visits two query and two key panels. Keep all seven products local.
    pid = tl.program_id(0)
    row = (pid % (512 // M)) * M + tl.arange(0, M)
    head = pid // (512 // M)
    b = head // 12
    h = head % 12
    d = tl.arange(0, 32)
    z = (b * 1024 + row[:, None]) * 2304 + h * 64 + d[None, :]
    kind: tl.constexpr = tl.float16 if HALF else tl.bfloat16
    a = tl.load(X + z).to(kind)
    q = tl.load(X + z + 32).to(kind)
    c = tl.load(X + z + 512 * 2304).to(kind)
    v = tl.load(X + z + 512 * 2304 + 32).to(kind)
    n = tl.arange(0, N)
    m0 = tl.full((M,), -float("inf"), tl.float32)
    m1 = tl.full((M,), -float("inf"), tl.float32)
    d0 = tl.full((M,), 0.0, tl.float32)
    d1 = tl.full((M,), 0.0, tl.float32)
    u00 = tl.full((M, 32), 0.0, tl.float32)
    u01 = tl.full((M, 32), 0.0, tl.float32)
    u10 = tl.full((M, 32), 0.0, tl.float32)
    u11 = tl.full((M, 32), 0.0, tl.float32)
    for block in range(512 // N):
        addr = (b * 1024 + block * N + n[:, None]) * 2304 + 768 + h * 64 + d[None, :]
        e = tl.load(X + addr).to(kind)
        f = tl.load(X + addr + 32).to(kind)
        g = tl.load(X + addr + 512 * 2304).to(kind)
        j = tl.load(X + addr + 512 * 2304 + 32).to(kind)
        if MODE & 1:
            l0, l1, l2, l3 = _seven(a, q, c, v, tl.trans(e), tl.trans(g), tl.trans(f), tl.trans(j))
        else:
            l0 = tl.dot(q, tl.trans(f), tl.dot(a, tl.trans(e)))
            l1 = tl.dot(q, tl.trans(j), tl.dot(a, tl.trans(g)))
            l2 = tl.dot(v, tl.trans(f), tl.dot(c, tl.trans(e)))
            l3 = tl.dot(v, tl.trans(j), tl.dot(c, tl.trans(g)))
        x0, x1, m0, d0, r0 = _norm(l0, l1, m0, d0)
        x2, x3, m1, d1, r1 = _norm(l2, l3, m1, d1)
        i = tl.load(X + addr + 768).to(kind)
        k = tl.load(X + addr + 768 + 32).to(kind)
        s = tl.load(X + addr + 768 + 512 * 2304).to(kind)
        t = tl.load(X + addr + 768 + 512 * 2304 + 32).to(kind)
        if MODE & 2:
            y0, y1, y2, y3 = _seven(x0.to(kind), x1.to(kind), x2.to(kind), x3.to(kind), i, k, s, t)
            u00 = u00 * r0[:, None] + y0
            u01 = u01 * r0[:, None] + y1
            u10 = u10 * r1[:, None] + y2
            u11 = u11 * r1[:, None] + y3
        else:
            u00 = tl.dot(x1.to(kind), s, tl.dot(x0.to(kind), i, u00 * r0[:, None]))
            u01 = tl.dot(x1.to(kind), t, tl.dot(x0.to(kind), k, u01 * r0[:, None]))
            u10 = tl.dot(x3.to(kind), s, tl.dot(x2.to(kind), i, u10 * r1[:, None]))
            u11 = tl.dot(x3.to(kind), t, tl.dot(x2.to(kind), k, u11 * r1[:, None]))
    dest = (b * 1024 + row[:, None]) * 768 + h * 64 + d[None, :]
    tl.store(Y + dest, u00 / d0[:, None])
    tl.store(Y + dest + 32, u01 / d0[:, None])
    tl.store(Y + dest + 512 * 768, u10 / d1[:, None])
    tl.store(Y + dest + 512 * 768 + 32, u11 / d1[:, None])


def stream(x, mode=3, half=True, cfg=(32, 32, 4, 2), meta=None):
    assert x.is_contiguous() and x.shape[1:] == (1024, 2304) and x.dtype == torch.bfloat16
    m, n, w, s = cfg
    y = x.new_empty((len(x), 1024, 768))
    kernel = _stream[(len(x) * 12 * (512 // m),)](x, y, m, n, mode, half, num_warps=w, num_stages=s)
    if meta is not None:
        ptx = kernel.asm["ptx"]
        meta.update(
            registers=kernel.n_regs,
            spills=kernel.n_spills,
            mma_in_ptx=ptx.count("mma.sync."),
            sample_mma=next((line.strip() for line in ptx.splitlines() if "mma.sync." in line), ""),
        )
    return y


@triton.jit
def _projection(
    X,
    W,
    Z,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid // (N // (2 * BN)) * BM + tl.arange(0, BM)
    j = (pid % (N // (2 * BN))) * BN + tl.arange(0, BN)
    idx = tl.arange(0, BK)
    kind: tl.constexpr = tl.float16 if HALF else tl.bfloat16
    p = tl.full((BM, BN), 0.0, tl.float32)
    q = tl.full((BM, BN), 0.0, tl.float32)
    z = tl.full((BM, BN), 0.0, tl.float32)
    s = tl.full((BM, BN), 0.0, tl.float32)
    t = tl.full((BM, BN), 0.0, tl.float32)
    u = tl.full((BM, BN), 0.0, tl.float32)
    v = tl.full((BM, BN), 0.0, tl.float32)
    for k in range(K // (2 * BK)):
        ix = r[:, None] * K + k * BK + idx[None, :]
        iw = j[:, None] * K + k * BK + idx[None, :]
        a = tl.load(X + ix).to(kind)
        b = tl.load(X + ix + K // 2).to(kind)
        c = tl.load(X + ix + M * K // 2).to(kind)
        d = tl.load(X + ix + M * K // 2 + K // 2).to(kind)
        e = tl.load(W + iw).to(kind)
        f = tl.load(W + iw + N * K // 2).to(kind)
        g = tl.load(W + iw + K // 2).to(kind)
        h = tl.load(W + iw + N * K // 2 + K // 2).to(kind)
        p = tl.dot(a + d, tl.trans(e + h), p)
        q = tl.dot(c + d, tl.trans(e), q)
        z = tl.dot(a, tl.trans(f - h), z)
        s = tl.dot(d, tl.trans(g - e), s)
        t = tl.dot(a + b, tl.trans(h), t)
        u = tl.dot(c - a, tl.trans(e + f), u)
        v = tl.dot(b - d, tl.trans(g + h), v)
    o = r[:, None] * N + j[None, :]
    tl.store(Z + o, (p + s) + (v - t))
    tl.store(Z + o + N // 2, z + t)
    tl.store(Z + o + M * N // 2, q + s)
    tl.store(Z + o + M * N // 2 + N // 2, (p + z) + (u - q))


def project(x, w, half=True, cfg=(32, 64, 32, 4, 2), meta=None):
    n, k = w.shape
    m = x.numel() // k
    a, b, c, d, e = cfg
    assert x.is_contiguous() and w.is_contiguous() and m % (2 * a) == n % (2 * b) == k % (2 * c) == 0
    z = x.new_empty((*x.shape[:-1], n))
    ker = _projection[(m // (2 * a) * (n // (2 * b)),)](
        x, w, z, m, n, k, a, b, c, half, num_warps=d, num_stages=e
    )
    if meta is not None:
        ptx = ker.asm["ptx"]
        meta.update(
            registers=ker.n_regs,
            spills=ker.n_spills,
            mma_in_ptx=ptx.count("mma.sync."),
            sample_mma=next((line.strip() for line in ptx.splitlines() if "mma.sync." in line), ""),
        )
    return z
