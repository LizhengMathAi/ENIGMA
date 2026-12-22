"""Hoist a two-component representation to free indices. Screen several contraction trees."""

import torch
import triton
import triton.language as tl
from pathlib import Path
import json
import sys
import os
from statistics import median
from layout import rows, spec, matrix
from sums import twin
from probe import stats, measure


@triton.jit
def _pack(X, A, MEAN, N: tl.constexpr, SHIFT: tl.constexpr, UNIT: tl.constexpr, T: tl.constexpr):
    h = tl.program_id(1)
    part = tl.program_id(2)
    i = tl.program_id(0) * T + tl.arange(0, T)
    d = tl.arange(0, 64)
    pos = (h // 12 * N + i[:, None]) * 2304 + part * 768 + h % 12 * 64 + d[None, :]
    f = tl.load(X + pos, i[:, None] < N, 0.0)
    if SHIFT:
        if part > 0:
            f -= tl.load(MEAN + h // 12 * 1536 + (part - 1) * 768 + h % 12 * 64 + d)[None, :]
    x = (f * UNIT).to(tl.float16)
    r = (f * UNIT - x.to(tl.float32)).to(tl.float16)
    p = (part * 2 * 24 * N + h * N + i[:, None]) * 64 + d[None, :]
    tl.store(A + p, x, i[:, None] < N)
    tl.store(A + p + 24 * N * 64, r, i[:, None] < N)


@triton.jit
def _run(
    A,
    Y,
    MEAN,
    N: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
    MODE: tl.constexpr,
    SHIFT: tl.constexpr,
    U: tl.constexpr,
    P: tl.constexpr,
):
    h = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 64)
    j = tl.arange(0, T)
    stride: tl.constexpr = 24 * N * 64
    qpos = (h * N + i[:, None]) * 64 + d[None, :]
    q = tl.load(A + qpos, i[:, None] < N, 0.0)
    r = tl.load(A + qpos + stride, i[:, None] < N, 0.0)
    m = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0.0, tl.float32)
    acc = tl.full((M, 64), 0.0, tl.float32)
    for tile in range(0, tl.cdiv(N, T)):
        idx = tile * T + j
        pos = (h * N + idx[:, None]) * 64 + d[None, :]
        k = tl.load(A + pos + 2 * stride, idx[:, None] < N, 0.0)
        t = tl.load(A + pos + 3 * stride, idx[:, None] < N, 0.0)
        v = tl.load(A + pos + 4 * stride, idx[:, None] < N, 0.0)
        w = tl.load(A + pos + 5 * stride, idx[:, None] < N, 0.0)
        cross = tl.dot(r, tl.trans(k))
        if MODE != 3:
            cross = tl.dot(q, tl.trans(t), cross)
        if MODE == 2:
            cross = tl.dot(r, tl.trans(t), cross)
        if MODE == 1:
            val = tl.dot(q, tl.trans(k), cross)
        else:
            val = tl.dot(q, tl.trans(k)) + cross
        val = tl.where(idx[None, :] < N, val * (0.125 / (U * U)), -float("inf"))
        peak = tl.maximum(m, tl.max(val, 1))
        f = tl.exp(m - peak)
        prob = tl.exp(val - peak[:, None])
        den = den * f + tl.sum(prob, 1)
        a = (prob * P).to(tl.float16)
        b = (prob * P - a.to(tl.float32)).to(tl.float16)
        u = tl.dot(b, v)
        if MODE != 4:
            u = tl.dot(a, w, u)
        if MODE == 2:
            u = tl.dot(b, w, u)
        if MODE == 1:
            out = tl.dot(a, v, u)
        else:
            out = tl.dot(a, v) + u
        acc = acc * f[:, None] + out
        m = peak
    y = acc / (den[:, None] * (P * U))
    if SHIFT:
        y += tl.load(MEAN + h // 12 * 1536 + 768 + h % 12 * 64 + d)[None, :]
    tl.store(Y + (h // 12 * N + i[:, None]) * 768 + h % 12 * 64 + d[None, :], y, i[:, None] < N)


def run(z, config, meta=None):
    m, t, warps, stages, mode, shift = config
    assert z.is_contiguous() and len(z) == 2 and z.shape[-1] == 2304
    n = z.size(1)
    mean = z[:, :, 768:].mean(dim=1) if shift else z
    pack = torch.empty((6, 24, n, 64), device=z.device, dtype=torch.float16)
    y = z.new_empty((2, n, 768))
    _pack[(triton.cdiv(n, 32), 24, 3)](z, pack, mean, n, shift, 256.0, 32, num_warps=2)
    op = _run[(triton.cdiv(n, m), 24)](
        pack, y, mean, n, m, t, mode, shift, 256.0, 16384.0, num_warps=warps, num_stages=stages
    )
    if meta is not None:
        meta.update(reg=op.n_regs, spill=op.n_spills, shared=op.metadata.shared)
    return y


@torch.no_grad()
def main(side, out):
    z = rows(side)
    ref = matrix(z, "plain", 0)
    target = spec(z)
    raw = dict(side=side, gpu=os.environ["CUDA_VISIBLE_DEVICES"], runs=[])
    for cfg in (
        [None]
        + [
            (m, t, w, s, mode, True)
            for mode in (0, 1, 2, 3, 4)
            for m, t, w, s in (
                (128, 32, 4, 2),
                (128, 64, 4, 2),
                (128, 64, 8, 2),
                (64, 64, 4, 2),
                (128, 32, 4, 3),
                (64, 32, 4, 2),
            )
        ]
        + [None]
    ):
        rec = dict(cfg=cfg)
        try:
            tm, y = measure(lambda: run(z, cfg, rec) if cfg else twin(z, (128, 32, 2, 4, 2)), 2)
            rec.update(**tm, **stats(y, ref), oracle=stats(y[:, :32].double(), target))
            print(
                cfg,
                round(median(tm["ms"]), 3),
                rec["oracle"]["relative"],
                rec.get("reg"),
                rec.get("spill"),
                flush=True,
            )
            del y
        except triton.runtime.errors.OutOfResources as e:
            rec["error"] = str(e)
        raw["runs"].append(rec)
        (out / f"s{side}.json").write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
