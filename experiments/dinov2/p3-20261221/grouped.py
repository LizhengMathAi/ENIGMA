"""Evaluate independent 64-channel families in pairs, with every key retained."""

from types import MethodType
import torch
from layout import matrix
from training import install_training


@torch.library.custom_op("adep3::grouped", mutates_args=(), device_types="cuda")
def grouped(z: torch.Tensor) -> torch.Tensor:
    assert z.dtype == torch.float32 and z.shape[2] == 2304 and z.is_contiguous()
    return matrix(z, "plain", -2)


@grouped.register_fake
def _(z):
    return z.new_empty((len(z), z.shape[1], 768))


def weighted(self, x, attn_bias=None):
    assert not self.training and attn_bias is None
    return self.proj(grouped(self.qkv(x)))


def install_grouped(net, enc, side, *, bounded=False):
    if side not in (1536, 2048):
        raise ValueError("Use only the high resolution signatures")
    if bounded:
        from window import attach

        attach(enc, {1536: 6144, 2048: 21760}[side])
    for layer in enc.blocks:
        layer.attn.forward = MethodType(weighted, layer.attn)
    install_training(net, enc)
