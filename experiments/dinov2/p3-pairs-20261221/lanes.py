"""Prepack free axes, hoist the affine origin and distribute the row denominator."""

from statistics import median
import os
import sys
import json
from pathlib import Path
import torch
import triton
import triton.language as tl
from hoist import _pack
from probe import stats, measure
from layout import matrix, rows, spec


@triton.jit
def _lanes(
    A,
    Y,
    MEAN,
    N: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
    STYLE: tl.constexpr,
    SHIFT: tl.constexpr,
    U: tl.constexpr,
    P: tl.constexpr,
):
    h = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.arange(0, T)
    d = tl.arange(0, 64)
    stride: tl.constexpr = 24 * N * 64
    pos = (h * N + i[:, None]) * 64 + d[None, :]
    q = tl.load(A + pos, i[:, None] < N, 0.0)
    r = tl.load(A + pos + stride, i[:, None] < N, 0.0)
    den = tl.full((M,), 0.0, tl.float32)
    if STYLE == 2:
        masses = tl.full((M, T), 0.0, tl.float32)
    pivot = tl.full((M,), -float("inf"), tl.float32)
    num = tl.full((M, 64), 0.0, tl.float32)
    for g in range(0, tl.cdiv(N, T)):
        ix = g * T + j
        off = (h * N + ix[:, None]) * 64 + d[None, :]
        k = tl.load(A + off + 2 * stride, ix[:, None] < N, 0.0)
        t = tl.load(A + off + 3 * stride, ix[:, None] < N, 0.0)
        v = tl.load(A + off + 4 * stride, ix[:, None] < N, 0.0)
        w = tl.load(A + off + 5 * stride, ix[:, None] < N, 0.0)
        cross = tl.dot(r, tl.trans(k))
        cross = tl.dot(q, tl.trans(t), cross)
        x = tl.dot(q, tl.trans(k), cross)
        x = tl.where(ix[None, :] < N, x, -float("inf"))
        if STYLE == 1:
            m = tl.maximum(pivot, tl.max(x, 1))
            f = tl.exp2((pivot - m) * (0.18033688011112042 / (U * U)))
            p = tl.exp2((x - m[:, None]) * (0.18033688011112042 / (U * U)))
        else:
            m = tl.maximum(pivot, tl.max(x, 1) * (0.18033688011112042 / (U * U)))
            f = tl.exp2(pivot - m)
            p = tl.exp2(x * (0.18033688011112042 / (U * U)) - m[:, None])
        if STYLE == 2:
            masses = masses * f[:, None] + p
        else:
            den = den * f + tl.sum(p, 1)
        a = (p * P).to(tl.float16)
        b = (p * P - a.to(tl.float32)).to(tl.float16)
        term = tl.dot(b, v)
        term = tl.dot(a, w, term)
        if STYLE == 3:
            num = tl.dot(a, v, num * f[:, None] + term)
        else:
            num = num * f[:, None] + tl.dot(a, v, term)
        pivot = m
    if STYLE == 2:
        den = tl.sum(masses, 1)
    y = num / (den[:, None] * (U * P))
    if SHIFT:
        y += tl.load(MEAN + h // 12 * 1536 + 768 + h % 12 * 64 + d)[None, :]
    tl.store(Y + (h // 12 * N + i[:, None]) * 768 + h % 12 * 64 + d[None, :], y, i[:, None] < N)


def run(z, cfg, meta=None):
    m, t, w, s, style, shift = cfg
    n = z.size(1)
    assert tuple(z.shape) == (2, n, 2304) and z.is_contiguous() and z.dtype == torch.float32
    mean = z[:, :, 768:].mean(dim=1) if shift else z
    pack = torch.empty((6, 24, n, 64), device=z.device, dtype=torch.float16)
    y = z.new_empty((2, n, 768))
    _pack[(triton.cdiv(n, 32), 24, 3)](z, pack, mean, n, shift, 256.0, 32, num_warps=2)
    op = _lanes[(triton.cdiv(n, m), 24)](
        pack, y, mean, n, m, t, style, shift, 256.0, 16384.0, num_warps=w, num_stages=s
    )
    if meta is not None:
        meta.update(reg=op.n_regs, spill=op.n_spills)
    return y


def main(side, dest):
    z = rows(side)
    ref = matrix(z, "plain", 0)
    target = spec(z)
    obj = dict(side=side, gpu=os.environ["CUDA_VISIBLE_DEVICES"], runs=[])
    for cfg in [
        (m, t, w, s, style, shift)
        for style in (0, 1, 2, 3)
        for m, t, w, s in [
            (128, 32, 4, 2),
            (64, 32, 2, 2),
            (64, 32, 4, 2),
            (128, 32, 4, 1),
            (64, 64, 4, 2),
            (128, 64, 8, 2),
        ]
        for shift in (False, True)
    ]:
        rec = dict(cfg=cfg)
        try:
            tm, y = measure(lambda: run(z, cfg, rec), 2)
            rec.update(**tm, **stats(y, ref), oracle=stats(y[:, :32].double(), target))
            print(
                cfg,
                round(median(tm["ms"]), 2),
                rec["oracle"]["relative"],
                rec["reg"],
                rec["spill"],
                flush=True,
            )
            del y
        except triton.runtime.errors.OutOfResources as e:
            rec["error"] = str(e)
        obj["runs"].append(rec)
        (dest / f"s{side}.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
