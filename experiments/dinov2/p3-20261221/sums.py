"""Tile the two dependent weighted sums. Include compensation terms and independently test accuracy."""

import triton
import triton.language as tl
import json
import sys
import os
from pathlib import Path
from layout import rows, matrix, spec
from probe import measure, stats
from statistics import median


@triton.jit
def _product(a, b, KIND: tl.constexpr):
    if KIND == 0:
        return tl.dot(a, b, input_precision="ieee")
    elif KIND == 1:
        return tl.dot(a, b, input_precision="tf32x3")
    else:
        x = a.to(tl.float16)
        y = b.to(tl.float16)
        dx = ((a - x.to(tl.float32)) * 2048.0).to(tl.float16)
        dy = ((b - y.to(tl.float32)) * 2048.0).to(tl.float16)
        main = tl.dot(x, y)
        cross = tl.dot(x, dy, tl.dot(dx, y))
        if KIND == 3:
            cross += tl.dot(dx, dy) * (1.0 / 2048.0)
        return main + cross * (1.0 / 2048.0)


@triton.jit
def _reduce(X, OUT, N: tl.constexpr, M: tl.constexpr, T: tl.constexpr, KIND: tl.constexpr):
    h = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 64)
    j = tl.arange(0, T)
    base = h // 12 * N * 2304 + h % 12 * 64
    q = tl.load(X + base + 2304 * i[:, None] + d[None, :], i[:, None] < N, 0.0)
    pivot = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0.0, tl.float32)
    num = tl.full((M, 64), 0.0, tl.float32)
    for r in range(0, tl.cdiv(N, T)):
        ix = r * T + j
        pos = base + 2304 * ix[:, None] + d[None, :]
        k = tl.load(X + pos + 768, ix[:, None] < N, 0.0)
        v = tl.load(X + pos + 1536, ix[:, None] < N, 0.0)
        x = _product(q, tl.trans(k), KIND) * 0.18033688011112042
        x = tl.where(ix[None, :] < N, x, -float("inf"))
        ref = tl.maximum(tl.max(x, 1), pivot)
        alpha = tl.exp2(pivot - ref)
        prob = tl.exp2(x - ref[:, None])
        den = den * alpha + tl.sum(prob, 1)
        num = num * alpha[:, None] + _product(prob, v, KIND)
        pivot = ref
    y = num / den[:, None]
    tl.store(OUT + (h // 12 * N + i[:, None]) * 768 + h % 12 * 64 + d[None, :], y, i[:, None] < N)


def twin(z, cfg, meta=None):
    m, t, k, w, s = cfg
    n = z.shape[1]
    y = z.new_empty((len(z), n, 768))
    if k < 0:
        return matrix(z, "plain", 0)
    op = _reduce[(triton.cdiv(n, m), len(z) * 12)](z, y, n, m, t, k, num_warps=w, num_stages=s)
    if meta is not None:
        meta.update(registers=op.n_regs, spills=op.n_spills, shared=op.metadata.shared)
    return y


def main(side, dst):
    z = rows(side)
    ref = matrix(z, "plain", 0)
    target = spec(z)
    raw = dict(side=side, gpu=os.environ["CUDA_VISIBLE_DEVICES"], runs=[])
    modes = (
        [(64, 64, -1, 4, 2)]
        + [
            (m, t, k, w, s)
            for k in (0, 1, 2, 3)
            for m, t, w, s in [(64, 32, 4, 2), (64, 64, 4, 2), (128, 32, 4, 2), (128, 64, 8, 2)]
        ]
        + [(64, 64, -1, 4, 2)]
    )
    for cfg in modes:
        rec = dict(cfg=cfg)
        try:
            t, a = measure(lambda: twin(z, cfg, rec), 2)
            rec.update(**t, **stats(a, ref), oracle=stats(a[:, :32].double(), target))
            print(
                cfg,
                round(median(t["ms"]), 3),
                rec["relative"],
                rec["oracle"]["relative"],
                rec.get("spills"),
                flush=True,
            )
            del a
        except triton.runtime.errors.OutOfResources as e:
            rec["error"] = str(e)
        raw["runs"].append(rec)
        dst.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
