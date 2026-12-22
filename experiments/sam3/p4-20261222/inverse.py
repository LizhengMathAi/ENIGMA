"""Specialized pullback for official 1008-square semantic and instance mask losses."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path
import torch
import torch.nn.functional as F


@lru_cache
def setup(device):
    lib = ct.CDLL(str(Path(os.environ["ENIGMA_SAM3_LIB"]) / "transpose.so"))
    lib.backward.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
    s, p = 1008, 288
    z = ((torch.arange(s, dtype=torch.float32) + 0.5) * (p / s) - 0.5).clamp_min(0)
    a = z.long()
    b = (a + 1).clamp_max(p - 1)
    taps = torch.arange(p)
    runs = torch.stack([torch.searchsorted(x, taps + t) for x in (a, b) for t in (0, 1)], 1).int()
    assert (runs[:, 1::2] - runs[:, ::2]).max().item() <= 5
    return lib, runs.to(device), (z - a).to(device)


class Pull(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return F.interpolate(x, (1008, 1008), mode="bilinear", align_corners=False)

    @staticmethod
    def backward(ctx, g):
        g = g.contiguous()
        out = g.new_empty((*g.shape[:2], 288, 288))
        lib, r, f = setup(g.device)
        rc = lib.backward(
            g.data_ptr(),
            r.data_ptr(),
            f.data_ptr(),
            out.data_ptr(),
            g.shape[0] * g.shape[1],
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(rc)
        return out


def install():
    if (
        not torch.are_deterministic_algorithms_enabled()
        or torch.is_deterministic_algorithms_warn_only_enabled()
    ):
        raise ValueError("Deterministic CUDA only")
    from sam3.train.loss import loss_fns

    def intercept(fn):
        def resize(input, size=None, **kw):
            if (
                size is not None
                and tuple(size) == (1008, 1008)
                and input.ndim == 4
                and input.shape[-2:] == (288, 288)
                and input.dtype == torch.float32
                and input.is_cuda
                and input.numel() > 0
                and kw == dict(mode="bilinear", align_corners=False)
            ):
                return Pull.apply(input)
            return fn(input, size=size, **kw)

        return resize

    class Local:
        interpolate = staticmethod(intercept(F.interpolate))

        def __getattr__(self, k):
            return getattr(F, k)

    loss_fns.F = Local()
    loss_fns.interpolate = intercept(loss_fns.interpolate)


if __name__ == "__main__":
    import sys
    import json

    torch.manual_seed(758)
    torch.use_deterministic_algorithms(True)
    results = []
    for n in (1, 2, 3, 6, 9):
        x = torch.randn(n, 1, 288, 288, device="cuda", requires_grad=True)
        y = F.interpolate(x, (1008, 1008), mode="bilinear", align_corners=False)
        d = torch.randn_like(y)
        u = torch.autograd.grad(y, x, d)[0]
        v = torch.autograd.grad(Pull.apply(x), x, d)[0]
        results.append(dict(n=n, neq=int((u != v).sum()), maximum=float((u - v).abs().max())))
    print(results)
    Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
