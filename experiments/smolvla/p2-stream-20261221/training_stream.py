"""SmolVLA training adapter. All paths retain the original parameter objects and LR policy."""

from types import MethodType
from connect import install, pair
from archive import vision


def biased(self, hidden_states):
    # Preserve the bias-first operand order emitted by the pinned addmm lowering.
    return self.fc2.bias + pair(
        hidden_states, self.fc1.weight, self.fc1.bias, self.fc2.weight, self._panel
    )


def install_training(policy, *, batch, plan="gate"):
    """Install once after loading the frozen weights. Use only on the archived training signature."""
    route = {"gate": 1, "rolling": 3, "stream": 5}[plan]
    install(policy, batch, route)
    if route != 1:
        for layer in vision(policy).encoder.layers:
            layer.mlp.forward = MethodType(biased, layer.mlp)
