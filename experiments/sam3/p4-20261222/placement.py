"""Keep global contractions and detach dead casts before moving on to the loss."""

from types import SimpleNamespace
import torch
import reconnect
import storage


def place(tr, trunk, cut):
    # A single checkpoint boundary cannot share a saved-tensor hook with
    # the specialized reconstruction. Allocate disjoint producer sets.
    assert not trunk.use_act_checkpoint and 0 <= cut <= 32
    retained = []
    recalc = []
    for i, b in enumerate(trunk.blocks):
        if b.window_size and i >= cut:
            recalc.append(b)
        else:
            retained.append(b)
    reconnect.install(tr, SimpleNamespace(blocks=retained), "delta")
    if recalc:
        storage.rematerialize(SimpleNamespace(blocks=recalc, use_act_checkpoint=False), len(recalc) + 1)
    # All branches leave the trunk before we release the AMP cache's references.
    trunk.register_forward_hook(lambda *args: torch.clear_autocast_cache())
