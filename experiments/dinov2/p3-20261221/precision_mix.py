"""Reassemble chunked exponent sums after centering. Numeric research only, off by default."""

import torch
from types import MethodType
import triton
import triton.language as tl
from sums import twin, _product
from training import install_training


@triton.jit
def _plus(x, y):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[x, y],
    )


@triton.jit
def _step(a, error, coef, term):
    x = a * coef
    y = _plus(term, -error * coef)
    new = _plus(x, y)
    return new, _plus(_plus(new, -x), -y)


@triton.jit
def _compensated(X, OUT, N: tl.constexpr, M: tl.constexpr, T: tl.constexpr):
    h = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 64)
    j = tl.arange(0, T)
    base = h // 12 * N * 2304 + h % 12 * 64
    q = tl.load(X + base + 2304 * i[:, None] + d[None, :], i[:, None] < N, 0.0)
    pivot = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0.0, tl.float32)
    num = tl.full((M, 64), 0.0, tl.float32)
    e = tl.full((M, 64), 0.0, tl.float32)
    f = tl.full((M,), 0.0, tl.float32)
    for r in range(0, tl.cdiv(N, T)):
        ix = r * T + j
        pos = base + 2304 * ix[:, None] + d[None, :]
        k = tl.load(X + pos + 768, ix[:, None] < N, 0.0)
        v = tl.load(X + pos + 1536, ix[:, None] < N, 0.0)
        x = _product(q, tl.trans(k), 3) * 0.18033688011112042
        x = tl.where(ix[None, :] < N, x, -float("inf"))
        ref = tl.maximum(tl.max(x, 1), pivot)
        alpha = tl.exp2(pivot - ref)
        prob = tl.exp2(x - ref[:, None])
        den, f = _step(den, f, alpha, tl.sum(prob, 1))
        num, e = _step(num, e, alpha[:, None], _product(prob, v, 3))
        pivot = ref
    y = num / den[:, None]
    tl.store(OUT + (h // 12 * N + i[:, None]) * 768 + h % 12 * 64 + d[None, :], y, i[:, None] < N)


def compute(z, mode):
    if mode in (7, 8):
        from forest import tree

        return tree(z, 4, mode - 5)
    n = z.shape[1]
    if mode in (4, 5):
        mean = z[:, :, 768:].mean(dim=1, keepdim=True)
        z = torch.cat((z[:, :, :768], z[:, :, 768:] - mean), -1)
    if mode in (5, 6):
        y = z.new_empty((len(z), n, 768))
        _compensated[(triton.cdiv(n, 64), len(z) * 12)](z, y, n, 64, 32, num_warps=4, num_stages=2)
    else:
        y = twin(z, (128, 32, mode if mode <= 3 else 3, 4, 2))
    if mode in (4, 5):
        y = y + mean[:, :, 768:]
    return y


@torch.library.custom_op("adep3::combined", mutates_args=(), device_types="cuda")
def merged(z: torch.Tensor, mode: int) -> torch.Tensor:
    assert z.is_contiguous() and z.dtype == torch.float32 and z.shape[2] == 2304
    return compute(z, mode)


@merged.register_fake
def _(z, mode):
    return z.new_empty((len(z), z.shape[1], 768))


def weighted(self, x, attn_bias=None):
    assert attn_bias is None and not self.training
    return self.proj(merged(self.qkv(x), self._choice))


MODES = dict(three=2, four=3, offset=4, center=5, correct=6, forest3=7, forest4=8)


def install(net, enc, arm, *, combine=True):
    for group in enc.blocks:
        group.attn._choice = MODES[arm]
        group.attn.forward = MethodType(weighted, group.attn)
    if combine:
        install_training(net, enc)
    else:
        from body import backbone

        net.backbone.forward = backbone(enc, "all")
