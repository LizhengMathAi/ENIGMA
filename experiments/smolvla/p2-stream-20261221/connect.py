"""Reconnect the pair to the measured vision graph without moving the outer bias."""

from types import MethodType
import torch
import torch.nn.functional as F
from archive import history, vision
from push import push
from stream import live


def config(route):
    return (128, 128, 32, 16, 8 if route in (2, 4) else 4, 3, 3)


@torch.library.custom_op("p2stream::forward_gate", mutates_args=(), device_types="cuda")
def forward_gate(x: torch.Tensor, u: torch.Tensor, a: torch.Tensor, route: int) -> torch.Tensor:
    assert x.is_contiguous() and x.dtype == u.dtype == a.dtype == torch.bfloat16
    return push(x, u, a, x.new_empty(*x.shape[:-1], 3072), config(route))


@forward_gate.register_fake
def _(x, u, a, route):
    return x.new_empty(*x.shape[:-1], 3072)


@torch.library.custom_op("p2stream::pair", mutates_args=(), device_types="cuda")
def pair(
    x: torch.Tensor, u: torch.Tensor, a: torch.Tensor, v: torch.Tensor, route: int
) -> torch.Tensor:
    assert x.is_contiguous() and x.dtype == u.dtype == a.dtype == v.dtype == torch.bfloat16
    if route == 5:
        return live(x, u, a, v, (32, 64, 32, 8, 3, False))
    rows = 49152 if len(x) in (96, 144) else 32768
    z = x.view(-1, 768)
    y = torch.empty_like(z)
    g = x.new_empty(rows, 3072)
    assert len(z) % rows == 0
    for i in range(0, len(z), rows):
        push(z[i : i + rows], u, a, g, config(route))
        torch.mm(g, v.T, out=y[i : i + rows])
    return y.view(x.shape)


@pair.register_fake
def _(x, u, a, v, route):
    return torch.empty_like(x)


def project(self, hidden_states):
    x = hidden_states
    u, a = self.fc1.weight, self.fc1.bias
    v, c = self.fc2.weight, self.fc2.bias
    if self._panel < 3:
        return F.linear(forward_gate(x, u, a, self._panel), v, c)
    return pair(x, u, a, v, self._panel) + c


def install(policy, batch, route):
    history(policy, batch=batch)
    for layer in vision(policy).encoder.layers:
        layer.mlp._panel = route
        layer.mlp.forward = MethodType(project, layer.mlp)
