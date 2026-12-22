"""Merge partial normalized exponential sums, shortening the accumulation chains."""

import torch
import triton
import triton.language as tl
import os
import json
import sys
from pathlib import Path
from statistics import median
from layout import rows, matrix, spec
from sums import twin, _product
from probe import measure, stats


@triton.jit
def _pieces(
    X, U, L, H, N: tl.constexpr, B: tl.constexpr, M: tl.constexpr, T: tl.constexpr, KIND: tl.constexpr
):
    h = tl.program_id(1)
    g = tl.program_id(2)
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.arange(0, T)
    d = tl.arange(0, 64)
    base = h // 12 * N * 2304 + h % 12 * 64
    q = tl.load(X + base + 2304 * i[:, None] + d[None, :], i[:, None] < N, 0.0)
    peak = tl.full((M,), -float("inf"), tl.float32)
    num = tl.full((M, 64), 0.0, tl.float32)
    den = tl.full((M,), 0.0, tl.float32)
    for r in range(g, tl.cdiv(N, T), B):
        ix = r * T + j
        pos = base + 2304 * ix[:, None] + d[None, :]
        k = tl.load(X + pos + 768, ix[:, None] < N, 0.0)
        v = tl.load(X + pos + 1536, ix[:, None] < N, 0.0)
        x = _product(q, tl.trans(k), KIND) * 0.125
        x = tl.where(ix[None, :] < N, x, -float("inf"))
        ref = tl.maximum(tl.max(x, 1), peak)
        a = tl.exp(peak - ref)
        p = tl.exp(x - ref[:, None])
        den = den * a + tl.sum(p, 1)
        num = num * a[:, None] + _product(p, v, KIND)
        peak = ref
    out = (h * B + g) * N + i
    tl.store(U + out[:, None] * 64 + d[None, :], num, i[:, None] < N)
    tl.store(L + out, den, i < N)
    tl.store(H + out, peak, i < N)


@triton.jit
def _merge(U, L, H, Y, N: tl.constexpr, B: tl.constexpr, M: tl.constexpr):
    h = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 64)
    g = tl.arange(0, B)
    pos = (h * B + g[None, :]) * N + i[:, None]
    a = tl.load(H + pos, i[:, None] < N, 0.0)
    den = tl.load(L + pos, i[:, None] < N, 0.0)
    v = tl.load(U + pos[:, :, None] * 64 + d[None, None, :], i[:, None, None] < N, 0.0)
    weight = tl.exp(a - tl.max(a, 1)[:, None])
    z = tl.sum(v * weight[:, :, None], 1) / tl.sum(den * weight, 1)[:, None]
    tl.store(Y + (h // 12 * N + i[:, None]) * 768 + h % 12 * 64 + d[None, :], z, i[:, None] < N)


def tree(z, b, k):
    n = z.shape[1]
    assert z.is_contiguous() and z.shape[2] == 2304 and n >= 32 * b and z.dtype == torch.float32
    u = z.new_empty((len(z) * 12, b, n, 64))
    mass = z.new_empty(u.shape[:-1])
    h = torch.empty_like(mass)
    y = z.new_empty((len(z), n, 768))
    _pieces[(triton.cdiv(n, 128), len(z) * 12, b)](
        z, u, mass, h, n, b, 128, 32, k, num_warps=4, num_stages=2
    )
    _merge[(triton.cdiv(n, 16), len(z) * 12)](u, mass, h, y, n, b, 16, num_warps=4)
    return y


@torch.no_grad()
def main(s, dst):
    z = rows(s)
    ref = matrix(z, "plain", 0)
    target = spec(z)
    obj = dict(side=s, gpu=os.environ["CUDA_VISIBLE_DEVICES"], runs={})
    for k in (2, 3):
        for b in (0, 1, 2, 4, 8):

            def fn():
                return tree(z, b, k) if b else twin(z, (128, 32, k, 4, 2))

            t, y = measure(fn, 3)
            t.update(stats(y, ref))
            t["oracle"] = stats(y[:, :32].double(), target)
            print(k, b, median(t["ms"]), t["allocated"], t["oracle"]["relative"], flush=True)
            obj["runs"][f"{k}-{b}"] = t
            dst.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
            del y


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
