"""Push one-sample stochastic factors before the factors' expensive finite producers."""

from types import MethodType
import torch
from sam3.model.vitdet import window_partition, window_unpartition


class IdentityWithZeros(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *weights):
        ctx.save_for_backward(*weights)
        return x

    @staticmethod
    def backward(ctx, g):
        # None would skip both decay and optimizer clocks.
        return (g, *(torch.zeros_like(p) for p in ctx.saved_tensors))


def install(tr, trunk):
    # Frozen 1008 single-image configuration. The only stochastic operations
    # between these gates are the other gates, consumed in original order.
    assert not trunk.use_act_checkpoint and not hasattr(tr, "skips")
    tr.skips = []

    def begin(_, args):
        if not trunk.training:
            return
        x = args[0]
        assert x.shape[0] == 1 and torch.get_autocast_dtype("cuda") == torch.bfloat16
        one = x.new_ones((1, 1, 1, 1), dtype=torch.bfloat16)
        gates = [b.drop_path(one) for b in trunk.blocks for _ in (0, 1)]
        active = torch.cat(gates).flatten().bool().tolist()
        tr.skips.append([i for i, k in enumerate(active) if not k])
        for i, block in enumerate(trunk.blocks):
            block._factors = [gates[j] if active[j] else None for j in (2 * i, 2 * i + 1)]

    trunk.register_forward_pre_hook(begin)

    def forward(self, x):
        if not self.training:
            return self._ordinary(x)
        u, v = self._factors
        if u is None:
            x = IdentityWithZeros.apply(x, *self.norm1.parameters(), *self.attn.parameters())
        else:
            shortcut = x
            h, w = x.shape[1:3]
            y = self.norm1(x)
            if getattr(self, "_early_cast", False):
                y = y.to(u.dtype)
            if self.window_size:
                y, pad = window_partition(y, self.window_size)
            y = self.attn(y)
            if self.window_size:
                y = window_unpartition(y, self.window_size, pad, (h, w))
            assert y.dtype == u.dtype
            inc = y * u
            if hasattr(self, "_record") and v is not None:
                self._record(shortcut, inc)
            x = shortcut + inc
        if v is None:
            return IdentityWithZeros.apply(x, *self.norm2.parameters(), *self.mlp.parameters())
        y = self.mlp(self.norm2(x))
        assert y.dtype == v.dtype
        return x + y * v

    for block in trunk.blocks:
        assert all(isinstance(m, torch.nn.Identity) for m in (block.ls1, block.ls2))
        assert all(m.p == 0 for m in block.modules() if isinstance(m, torch.nn.Dropout))
        block._ordinary = block.forward
        block.forward = MethodType(forward, block)
