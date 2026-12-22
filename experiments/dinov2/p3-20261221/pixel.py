"""Pixel adjoint on the static, single-GPU FP32 ADE20K training signature."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import tempfile
import subprocess
import os
import torch


@lru_cache(None)
def module():
    with tempfile.TemporaryDirectory() as td:
        file = Path(td) / "pixel.so"
        subprocess.run(
            [
                os.environ.get("CUDACXX", "nvcc"),
                "-O3",
                "-Xcompiler=-fPIC",
                "--shared",
                "--cudart=static",
                "-arch=sm_86",
                "-Xptxas=-v",
                str(Path(__file__).with_name("pixels.cu")),
                "-o",
                str(file),
            ],
            check=True,
        )
        lib = ct.CDLL(str(file))
    lib.compute.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 8 + [ct.c_void_p]
    return lib


@lru_cache(24)
def table(s, p, block, device):
    v = ((torch.arange(s, dtype=torch.float32) + 0.5) * (p / s) - 0.5).clamp_min(0)
    a = v.long()
    b = (a + 1).clamp_max(p - 1)
    f = v - a
    coord = torch.arange(p)
    edges = torch.stack([torch.searchsorted(x, coord + u) for x in (a, b) for u in (0, 1)], 1).int()
    strips = []
    for start in range(0, p, block):
        end = min(p, start + block)
        low = int(edges[start, 2])
        high = int(edges[end - 1, 1])
        strips.append((start, end, low, (high - low) * s))
    return f.to(device), a.int().to(device), edges.to(device), strips


def kernel(z, y, block, mode=0, d=None):
    n, c, p, q = z.shape
    s = y.shape[-1]
    assert c == 150 and p == q == (s + 13) // 14 and n == 2 and y.shape == (2, s, s)
    assert (
        z.dtype == torch.float32 and z.is_contiguous() and y.is_contiguous() and y.dtype == torch.long
    )
    assert z.is_cuda and z.device == y.device and z.device.index == torch.cuda.current_device()
    f, a, r, strips = table(s, p, block, z.device)
    loss = torch.empty_like(y, dtype=z.dtype)
    hits = torch.empty_like(y, dtype=torch.int32)
    g = z.new_empty((4, *z.shape)) if mode == 3 else torch.empty_like(z)
    if d is None:
        d = z.new_empty((n * c * max(t[3] for t in strips),))
    else:
        assert (
            d.shape == (n, c, s, s)
            and d.device == z.device
            and d.dtype == z.dtype
            and d.is_contiguous()
            and block >= p
        )
    for start, end, lo, count in strips:
        status = module().compute(
            *(m.data_ptr() for m in (z, y, f, a, r, loss, hits, d, g)),
            n,
            s,
            p,
            lo,
            count,
            start,
            end,
            mode,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(status)
    return loss, hits, g, d


def terms(z, y, block):
    loss, hits, g, _ = kernel(z, y, block)
    eps = torch.finfo(torch.float32).eps
    valid = (y != 255).sum()
    acc = (hits.sum().float().view(1) + eps) * (100.0 / (valid.double() + eps)).float()
    return loss.mean(), acc, g
