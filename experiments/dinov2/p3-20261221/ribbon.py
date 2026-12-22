"""Bound the live rows between two frozen contractions while keeping both biases at their consumers."""

import torch
from types import MethodType
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _inplace(Z, A, T: tl.constexpr):
    j = tl.program_id(0) * T + tl.arange(0, T)
    x = tl.load(A + j % 3072) + tl.load(Z + j)
    tl.store(Z + j, (x * 0.5) * (1.0 + libdevice.erf(x * 0.7071067811865476)))


@torch.library.custom_op("adep3::ring", mutates_args=(), device_types="cuda")
def ring(x: torch.Tensor, u: torch.Tensor, a: torch.Tensor, v: torch.Tensor, rows: int) -> torch.Tensor:
    assert x.is_contiguous() and x.dtype == torch.float32
    h = x.view(-1, 768)
    y = torch.empty_like(h)
    tile = x.new_empty((min(rows, len(h)), 3072))
    for start in range(0, len(h), rows):
        r = h[start : start + rows]
        z = tile[: len(r)]
        torch.mm(r, u.T, out=z)
        _inplace[(z.numel() // 512,)](z, a, 512, num_warps=4)
        torch.mm(z, v.T, out=y[start : start + rows])
    return y.view_as(x)


@ring.register_fake
def _(x, u, a, v, rows):
    return torch.empty_like(x)


def bounded(self, x):
    return self.fc2.bias + ring(x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self._size)


def install(enc, rows):
    for layer in enc.blocks:
        layer.mlp._size = rows
        layer.mlp.forward = MethodType(bounded, layer.mlp)
