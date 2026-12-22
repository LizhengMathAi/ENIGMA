"""Compute BF16 projections with a gate in the epilogue and no FP32 activation buffer."""

import triton
import triton.language as tl
from stream import metadata
from gates import gate


@triton.jit
def _push(
    X, U, A, Y, M: tl.constexpr, J: tl.constexpr, K: tl.constexpr, G: tl.constexpr, METHOD: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid // (G * (3072 // J)) * G + pid % G
    i = row * M + tl.arange(0, M)
    j = pid // G % (3072 // J) * J + tl.arange(0, J)
    z = tl.full((M, J), 0.0, tl.float32)
    for s in range(768 // K):
        k = s * K + tl.arange(0, K)
        x = tl.load(X + i[:, None] * 768 + k[None, :])
        u = tl.load(U + j[:, None] * 768 + k[None, :])
        z = tl.dot(x, tl.trans(u), z)
    bias = tl.load(A + j).to(tl.float32)
    x = z.to(tl.bfloat16).to(tl.float32) + bias[None, :]
    y = gate(x, METHOD)
    tl.store(Y + i[:, None] * 3072 + j[None, :], y)


def push(x, u, a, y, cfg, meta=None):
    m, j, k, g, n, s, method = cfg
    r = x.numel() // 768
    assert r % (m * g) == 3072 % j == 768 % k == 0
    ker = _push[(r * 3072 // (m * j),)](x, u, a, y, m, j, k, g, method, num_warps=n, num_stages=s)
    if meta is not None:
        meta.update(metadata(ker))
        del meta["store_ops"]
        ptx = ker.asm["ptx"]
        meta["ptx"] = {
            key: ptx.count(key) for key in ["bra", "fma.", "tanh.", "ex2.", "rcp.", "mul.f32"]
        }
    return y
