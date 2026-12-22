"""Strict SmolVLA training route for the pinned A6000 runtime. Install on a fresh policy once."""

from functools import partial
from install import install_training as _install
from live import Reduced
from warp_norm import ordered


def install_training(policy, *, replay=False):
    """Keep parameter objects, upstream loss, clipping, optimizer and schedule unchanged."""

    def check(module, args, kwargs):
        batch = args[0] if args else kwargs["batch"]
        n = len(batch["observation.state"])
        if n not in (64, 96, 128, 144) or batch["observation.language.attention_mask"].shape != (n, 48):
            raise ValueError("Expected a tested physical batch and 48 positions in the language mask")

    _install(
        policy,
        replay=replay,
        lookup=False,
        model_factory=Reduced,
        normalization=partial(ordered, r=1, pack=True),
    )
    policy.register_forward_pre_hook(check, with_kwargs=True)
