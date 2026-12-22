"""Share the four outgoing branches of each low resolution rectangle."""

import ctypes as ct
from functools import lru_cache
import os
import subprocess
import sys
import torch
import tempfile
import json
from pathlib import Path
from statistics import median
from pixel import table, terms
from probe import sample, measure, stats
from torch.autograd import Function
from types import MethodType


@lru_cache(None)
def module():
    with tempfile.TemporaryDirectory() as temp:
        name = Path(temp) / "quad.so"
        subprocess.run(
            [
                os.environ.get("CUDACXX", "nvcc"),
                "-std=c++17",
                "--shared",
                "-arch=sm_86",
                "-O3",
                "-Xcompiler=-fPIC",
                "--cudart=static",
                "-Xptxas=-v",
                str(Path(__file__).with_suffix(".cu")),
                "-o",
                str(name),
            ],
            check=True,
        )
        lib = ct.CDLL(str(name))
        lib.compute.argtypes = [ct.c_void_p] * 10 + [ct.c_int] * 7 + [ct.c_void_p]
        return lib


@lru_cache(24)
def geometry(s, p, block, device):
    f, a, r, _ = table(s, p, block, device)
    # a(y) is constant on disjoint half-open intervals. Keep the last two in one strip.
    cuts = list(range(0, p, block))
    if cuts[-1] == p - 1:
        cuts.pop()
    pos = r[cuts, 0].tolist() + [s]
    cuts.append(p)
    bounds = [(x, b, (u - t) * s, t) for x, b, t, u in zip(cuts, cuts[1:], pos, pos[1:])]
    return f, a, r, bounds


def quad(z, y, block):
    n, c, p, q = z.shape
    s = y.size(-1)
    assert n == 2 and c == 150 and p == q == (s + 13) // 14 and y.shape == (n, s, s)
    assert (
        z.dtype == torch.float32 and y.dtype == torch.long and z.is_contiguous() and y.is_contiguous()
    )
    assert z.is_cuda and z.device == y.device and z.device.index == torch.cuda.current_device()
    f, a, r, bounds = geometry(s, p, block, z.device)
    loss = z.new_empty(y.shape)
    hits = torch.empty_like(y, dtype=torch.int32)
    g = torch.empty_like(z)
    scratch = z.new_empty((z.numel(), 4))
    d = z.new_empty((n * c * max(t[2] for t in bounds),))
    for start, end, count, lo in bounds:
        err = module().compute(
            *(x.data_ptr() for x in (z, y, f, a, r, loss, hits, d, scratch, g)),
            n,
            s,
            p,
            lo,
            count,
            start,
            end,
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(err)
    eps = torch.finfo(torch.float32).eps
    valid = (y != 255).sum()
    acc = (hits.sum().float().view(1) + eps) * (100.0 / (valid.double() + eps)).float()
    return loss.mean(), acc, g


class Joint(Function):
    @staticmethod
    def forward(ctx, z, y, b):
        loss, acc, g = quad(z, y, b)
        ctx.save_for_backward(g)
        ctx.mark_non_differentiable(acc)
        return loss, acc

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad, _):
        return ctx.saved_tensors[0] * grad, None, None


def losses(self, z, y):
    loss, acc = Joint.apply(z, y[:, 0], self._stripe)
    return dict(loss_ce=loss, acc_seg=acc)


def attach(net):
    net.decode_head.losses = MethodType(losses, net.decode_head)


def main(side, dir):
    from body import setup

    setup()
    z, y = sample(side)
    ref = terms(z, y, 8)
    data = dict(side=side, gpu=os.environ["CUDA_VISIBLE_DEVICES"], runs=[])
    for b in (0, 8, 4, 2, 16, 32, 0):
        tm, o = measure(lambda: quad(z, y, b) if b else terms(z, y, 8), 5)
        diff = [stats(v, p) for v, p in zip(o, ref)]
        print(b, median(tm["ms"]), [v["diff"] for v in diff], flush=True)
        data["runs"].append(dict(b=b, **tm, compare=diff))
        (dir / f"s{side}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        assert all(x["diff"] == 0 for x in diff)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
