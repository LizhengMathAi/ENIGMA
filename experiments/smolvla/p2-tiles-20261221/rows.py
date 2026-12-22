"""Find an execution of the one-row map and its adjoint without 192 identical rows."""

from pathlib import Path
import json
import sys
import statistics
import torch
import triton
import triton.language as tl
from context import init, measure
from partition import product


@triton.jit
def _mm(
    X,
    W,
    Y,
    SK: tl.constexpr,
    SN: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    SHIFT: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid // (960 // B) * A + tl.arange(0, A)
    j = pid % (960 // B) * B + tl.arange(0, B)
    k = tl.arange(0, C)
    v = tl.full((A, B), 0.0, tl.float32)
    for p in range(960 // C):
        off = (p * C + SHIFT) % 960 + k
        x = tl.load(X + i[:, None] * 960 + off[None, :])
        w = tl.load(W + off[:, None] * SK + j[None, :] * SN)
        v = tl.dot(x, w, v)
    tl.store(Y + i[:, None] * 960 + j[None, :], v)


def tile(x, w, c=32, shift=0):
    y = torch.empty_like(x)
    a, b = 16, 64
    assert x.is_contiguous() and len(x) % a == 0
    _mm[(len(x) // a * (960 // b),)](x, w, y, *w.stride(), a, b, c, shift, num_warps=2)
    return y


def group(x, w, g=4, t=192):
    b = len(x)
    y = torch.nn.functional.pad(x.reshape(b, 960), (0, 0, 0, g * t - b)).view(g, t, 960)
    out = torch.bmm(y, w.expand(g, -1, -1))
    return out.view(-1, 1, 960)[:b].clone()


@torch.no_grad()
def main():
    b = int(sys.argv[1])
    path = Path(sys.argv[2])
    init()
    torch.manual_seed(83014)
    raw = dict(batch=b, runs={})
    for trans in (True, False):
        table = {}
        for i in range(3):
            x = torch.randn((b, 1, 960), dtype=torch.bfloat16, device="cuda")
            w = torch.randn((960, 960), dtype=torch.bfloat16, device="cuda")
            w = w.T if trans else w
            ref = product(x, w, -192)

            def score(name, fn):
                info = table.setdefault(name, dict(errors=[]))
                info["errors"].append(int((ref.view(torch.int16) != fn().view(torch.int16)).sum()))
                if i == 2 and not any(info["errors"]):
                    info["ms"] = measure(fn)
                    print(trans, name, statistics.median(info["ms"]), flush=True)

            score("old", lambda: product(x, w, -192))
            for t in [16, 32, 64, 128, 144, 160, 176, 192, 208, 240, 256]:
                for g in (1, 2, 4, 8, 16, 24, 32):
                    if g * t >= b:
                        score(f"group_{g}_{t}", lambda: group(x, w, g, t))
            for c in (16, 32, 64):
                for k in (0, 64, 128, 192, 320, 480):
                    if k % c == 0:
                        score(f"tile_{c}_{k}", lambda: tile(x, w, c, k))
        raw["runs"]["forward" if trans else "adjoint"] = table
        path.write_text(json.dumps(raw, indent=2) + "\n")


if __name__ == "__main__":
    main()
