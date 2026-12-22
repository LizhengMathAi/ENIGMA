"""Choose a covering of the free row axis. The final rectangle may overlap an earlier one."""

import torch
import sys
import json
import os
from pathlib import Path
from statistics import median
from types import MethodType
from probe import measure, stats
from body import model, setup, backbone
from ribbon import ring


@torch.library.custom_op("adep3::cover", mutates_args=(), device_types="cuda")
def cover(
    x: torch.Tensor, u: torch.Tensor, a: torch.Tensor, v: torch.Tensor, rows: int
) -> torch.Tensor:
    h = x.view(-1, 768)
    n = len(h)
    assert n >= rows and h.is_contiguous()
    y = torch.empty_like(h)
    for t in range(0, n, rows):
        i = min(t, n - rows)
        y[i : i + rows].copy_(ring(h[i : i + rows], u, a, v, rows))
    return y.view_as(x)


@cover.register_fake
def _(x, u, a, v, rows):
    return torch.empty_like(x)


def inner(self, x):
    return self.fc2.bias + cover(x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self._limit)


def attach(enc, width):
    for m in enc.blocks:
        m.mlp._limit = width
        m.mlp.forward = MethodType(inner, m.mlp)


@torch.no_grad()
def main(s, dst):
    setup()
    m = model(False)
    x = torch.randn(2, 3, s, s, device="cuda")
    n = 2 * (((s + 13) // 14) ** 2 + 1)
    z = torch.randn(n, 768, device="cuda")
    a = m.blocks[1].mlp
    w = a.fc1.weight, a.fc1.bias, a.fc2.weight
    ref = ring(z, *w, n)
    out = dict(side=s, source="init", gpu=os.environ["CUDA_VISIBLE_DEVICES"], n=n, tests=[], runs={})
    for r in sorted(
        set(range(1024, n // 2 + 256, 256)) | {(n + q - 1) // q for q in range(2, 11)} | {n}
    ):
        t = ring(z[:r], *w, r)
        err = int((t[:256] != ref[:256]).sum())
        out["tests"].append(dict(rows=r, diff=err, overlap=((n + r - 1) // r) * r - n))
        del t
    candidates = [r for r in out["tests"] if not r["diff"] and r["rows"] < n]
    choices = sorted(candidates, key=lambda r: (r["overlap"] + r["rows"] * 0.02 + n / r["rows"] * 32))
    for c in choices[:4]:
        r = c["rows"]
        t, y = measure(lambda z=z: cover(z, *w, r), 3)
        c.update(full=stats(y, ref), local_ms=median(t["ms"]))
        print(r, c, flush=True)
        del y
    ok = [c for c in choices[:4] if not c["full"]["diff"]]
    sizes = [0]
    if ok:
        sizes.append(min(ok, key=lambda r: r["local_ms"])["rows"])
    out["widths"] = sizes
    del z, ref
    for r in sizes:
        if r:
            attach(m, r)
        run = backbone(m, "last")
        t, a = measure(lambda: run(x), 2)
        if not r:
            base = a[-1]
        t.update(stats(a[-1], base))
        out["runs"][str(r)] = t
        print("body", r, t, flush=True)
        dst.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
