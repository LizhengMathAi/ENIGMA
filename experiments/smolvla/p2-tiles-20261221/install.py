"""Adapt a fully loaded policy once, keeping the original loss and all parameter identities."""

from functools import partial
from transformers.activations import SiLUActivation
import torch
from context import rewrite
import readout
from partition import Frontier
from trim import frozen
from fused import gate, make_table, norm


def install_training(
    policy,
    *,
    replay=False,
    rows=208,
    layout=1,
    lookup=True,
    rms=False,
    model_factory=Frontier,
    normalization=None,
):
    if rows not in (208, 216, 224, 240) or layout not in (1, 2):
        raise ValueError("Unsupported row count or layout")
    rewrite.install_training(policy, replay=replay)
    joint = policy.model.vlm_with_expert
    model = model_factory(joint)
    layers = joint.get_vlm_model().text_model.layers
    if lookup:
        assert all(isinstance(layer.mlp.act_fn, (torch.nn.SiLU, SiLUActivation)) for layer in layers)
        activation = partial(gate, make_table(layers[0].mlp.act_fn))
    else:
        activation = None
    scale = normalization or (norm if rms else readout.norm)
    capture = None

    def forward(attention_mask, position_ids, inputs_embeds, past_key_values=None, use_cache=False):
        nonlocal capture
        if not joint.training or use_cache or past_key_values is not None:
            raise ValueError("Training only")
        p, x = inputs_embeds
        kv = frozen(joint, p, attention_mask, position_ids, rows, activation, layout, scale)
        args = p[:, -1:].contiguous(), x, attention_mask, position_ids, kv
        if replay and capture is None:
            fixed = tuple(v.detach().clone().requires_grad_(v.requires_grad) for v in args)
            capture = torch.cuda.make_graphed_callables(model, fixed, num_warmup_iters=2)
        return [None, (capture or model)(*args)], None

    joint.forward = forward
