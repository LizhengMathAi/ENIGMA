"""Training-only adapter for the archived SmolVLA configuration on A6000."""

from rotation import install_training as install_cut
from suffix import install_training as install_suffix, probe


def install_training(policy, *, batch, suffix=True):
    """Install once on a fresh loaded policy with the original optimizer and schedule."""
    if batch not in (64, 96, 128, 144):
        raise ValueError("Unsupported batch")

    def check(module, args, kwargs):
        x = args[0] if args else kwargs["batch"]
        if len(x["observation.state"]) != batch:
            raise ValueError("The physical batch must match the installed shape")

    if suffix:
        w = policy.model.vlm_with_expert.lm_expert.layers[1].self_attn.k_proj.weight
        install_suffix(policy, {batch: probe(batch, w)})
    else:
        install_cut(policy)
    policy.register_forward_pre_hook(check, with_kwargs=True)
