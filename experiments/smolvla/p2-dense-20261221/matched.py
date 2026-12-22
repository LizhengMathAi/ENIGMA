"""Keep the two output biases in their respective normalized consumers.
Use a descriptor per device and shape, never retain the input or model tensors.
"""

from functools import lru_cache
from types import MethodType

import torch
from base8 import vision
from lt8 import Layout
from connect import forward_gate

TARGETS = {768: [6, 24, 1, 0, 0, 0, 9], 3072: [21, 24, 1, 0, 0, 0, 9], 2048: [21, 23, 1, 0, 0, 0, 9]}


@lru_cache(maxsize=24)
def plan(device, m, k):
    # No bias or weight pointer is attached to these descriptors.
    with torch.cuda.device(device):
        w = torch.empty((768, k), device=device, dtype=torch.bfloat16)
        algo = Layout(m, w)
        algo.weight = None
        if TARGETS[k] not in algo.codes:
            raise RuntimeError(f"Missing verified algorithm for {m}x{k}. Use entry instead.")
        return algo, algo.codes.index(TARGETS[k])


@torch.library.custom_op("p2dense::matched", mutates_args=(), device_types="cuda")
def mat(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    assert w.shape == (768, x.shape[-1]) and not w.requires_grad
    algo, i = plan(x.device, x.numel() // x.shape[-1], x.shape[-1])
    return algo.apply(x, i, w)


@mat.register_fake
def _(x, w):
    return x.new_empty((*x.shape[:-1], 768))


def out(self, x):
    return self.bias + mat(x, self.weight)


def down(self, hidden_states):
    g = forward_gate(hidden_states, self.fc1.weight, self.fc1.bias, 1)
    return self.fc2.bias + mat(g, self.fc2.weight)


def install(policy, batch, with_out):
    for k in (2048, 3072, 768):
        plan(torch.device("cuda", torch.cuda.current_device()), batch * 1024, k)
    for layer in vision(policy).encoder.layers:
        layer.mlp.forward = MethodType(down, layer.mlp)
        if with_out:
            u = layer.self_attn.out_proj
            u.forward = MethodType(out, u)
