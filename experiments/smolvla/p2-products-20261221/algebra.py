"""Factor rowwise two-sided contractions on either side of the nonlinearity."""

import torch
import triton
import triton.language as tl


def quads(x):
    (a, b), (c, d) = [t.chunk(2, dim=1) for t in x.chunk(2, dim=0)]
    return a, b, c, d


def rights(weight, kind):
    # The actual coefficient matrix is the transpose of the checkpoint weight.
    e, f, g, h = quads(weight.T.to(kind))
    return [z.T.contiguous() for z in (e + h, e, f - h, g - e, h, e + f, g + h)]


def strassen(x, rhs, kind, wide=True):
    a, b, c, d = quads(x.to(kind))
    lhs = (a + d, c + d, a, d, a + b, c - a, b - d)

    def mul(left, r):
        if wide and kind in (torch.bfloat16, torch.float16):
            return torch.mm(left, r.T, out_dtype=torch.float32)
        return left @ r.T

    p, q, r, s, t, u, v = (mul(left, z) for left, z in zip(lhs, rhs, strict=True))
    return torch.cat(
        (torch.cat(((p + s) + (v - t), r + t), 1), torch.cat((q + s, (p + r) + (u - q)), 1)), 0
    )


def wino_rhs(w, scale, dtype):
    a = w.to(dtype) * scale
    u = a[:, 0::2].contiguous()
    v = a[:, 1::2].contiguous()
    return u, v, (u * v).sum(1)


@triton.jit
def _inner(
    X0,
    X1,
    W0,
    W1,
    C,
    D,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid // (N // BN) * BM + tl.arange(0, BM)
    j = pid % (N // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN, BK), 0.0, X0.dtype.element_ty)
    for tile in range(H // BK):
        ia = i[:, None] * H + tile * BK + k[None, :]
        ib = j[:, None] * H + tile * BK + k[None, :]
        a = tl.load(X0 + ia)
        b = tl.load(X1 + ia)
        u = tl.load(W0 + ib)
        v = tl.load(W1 + ib)
        acc += (a[:, None, :] + v[None, :, :]) * (b[:, None, :] + u[None, :, :])
    y = (tl.sum(acc, 2) - tl.load(C + i)[:, None] - tl.load(D + j)[None, :]) * (1.0 / S)
    tl.store(Y + i[:, None] * N + j[None, :], y)


def wino(x, rhs, scale, config=(8, 8, 32, 4)):
    u, v, d = rhs
    a = x[:, 0::2].to(u.dtype).contiguous()
    b = x[:, 1::2].to(u.dtype).contiguous()
    c = (a * b).sum(1)
    m, h = a.shape
    n = len(u)
    y = u.new_empty((m, n))
    bm, bn, bk, nw = config
    assert m % bm == n % bn == h % bk == 0
    _inner[(m // bm * (n // bn),)](
        a, b, u, v, c, d, y, m, n, h, scale, bm, bn, bk, num_warps=nw, enable_fp_fusion=True
    )
    return y


def gelu(x):
    return 0.5 * x * (1 + torch.tanh((x + x * x * x * 0.044715) * 0.7978845608028654))


def chain(x, ab, cd, a, c, method):
    if method.startswith("s"):

        def fn(y, r):
            return strassen(y, r, r[0].dtype, method != "s16")
    else:

        def fn(y, r):
            return wino(y, r, int(method[1:]))

    return fn(gelu(fn(x, ab) + a), cd) + c


def setup(u, v, method, dtype):
    if method.startswith("s"):
        return rights(u, dtype), rights(v, dtype)
    return wino_rhs(u, int(method[1:]), dtype), wino_rhs(v, int(method[1:]), dtype)
