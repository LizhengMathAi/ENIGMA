"""Placement alternatives for a single rank and the current input's residual intermediates."""

import torch
from torch.utils.checkpoint import checkpoint


class Direct(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, batch):
        return self.module(batch)

    def back_convert(self, target):
        return self.module.back_convert(target)


def local(tr):
    assert isinstance(tr.model, torch.nn.parallel.DistributedDataParallel)
    assert torch.distributed.get_world_size() == tr.gradient_accumulation_steps == 1
    tr.model = Direct(tr.model.module)


def rematerialize(trunk, interval):
    # Draws and thresholds are materialized by gates.py and do not change
    # between evaluation and its adjoint. Keep the expensive global pairs.
    assert not trunk.use_act_checkpoint

    def wrap(block):
        assert hasattr(block, "_ordinary")
        f = block.forward

        def run(x):
            u, v = block._factors

            def bound(inp):
                assert block._factors[0] is u and block._factors[1] is v
                return f(inp)

            return checkpoint(bound, x, use_reentrant=False, preserve_rng_state=False)

        block.forward = run

    for i, block in enumerate(trunk.blocks):
        if (i + 1) % interval:
            wrap(block)
