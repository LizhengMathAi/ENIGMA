"""Frozen visual computation, for SmolVLA single-device training only."""

import sys
from pathlib import Path
from types import MethodType

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2-batch-20261221"))
import bench
from partition import TILES
from contractions import expand


# Forward/adjoint row counts selected by extend.py for this GPU and software stack.
EXTRA_ROWS = {
    80: ((4, 4), (8, 4), (2, 4), (4, 2)),
    96: ((3, 3), (7, 3), (2, 3), (3, 2)),
    128: ((3, 3), (5, 3), (2, 3), (3, 2)),
    144: ((2, 2), (5, 2), (2, 2), (2, 2)),
}


@torch.library.custom_op("p2v::project_act", mutates_args=(), device_types="cuda")
def project_act(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, route: int) -> torch.Tensor:
    assert x.is_contiguous() and w.is_contiguous() and b.is_contiguous()
    assert x.dtype == w.dtype == b.dtype == torch.bfloat16 and x.shape[-1] == 768
    assert w.shape == (3072, 768) and b.shape == (3072,)
    return expand(
        x, w, b, ((128, 128, 32, 1, 4, 3), (128, 128, 32, 8, 4, 4), (64, 256, 32, 1, 4, 3))[route]
    )


@project_act.register_fake
def _(x, w, b, route):
    return x.new_empty((*x.shape[:-1], 3072))


def direct(self, hidden_states):
    return self.fc2(project_act(hidden_states, self.fc1.weight, self.fc1.bias, self._route))


def configure(policy, mode):
    if mode == "ref":
        return bench.configure(policy, "ref", True)
    opts = set(mode.split("+"))
    assert opts <= set(
        "prior act act1 act2 merge plain grid8 tile8 tile16 warp scale group scatter".split()
    )
    if any(v.startswith("act") for v in opts):
        vision = policy.model.vlm_with_expert.get_vlm_model().vision_model
        assert not vision.training and len(vision.encoder.layers) == 12
        assert vision.config.hidden_act == "gelu_pytorch_tanh", vision.config.hidden_act
        for layer in vision.encoder.layers:
            layer.mlp._route = 1 if "act1" in opts else 2 if "act2" in opts else 0
            layer.mlp.forward = MethodType(direct, layer.mlp)
    base = "linear+wide+split" + ("+merge" if "merge" in opts else "")
    if "grid8" in opts:
        from lattice import install_grid

        bench.configure(policy, base + ("" if "plain" in opts else "+replay"), True)
        if "warp" in opts:
            from readout import install

            install(policy.model.vlm_with_expert, "plain" not in opts, "scale" in opts, "group" in opts)
        return install_grid(
            policy, 8, 8 if "tile8" in opts else 16 if "tile16" in opts else 0, "scatter" in opts
        )
    return bench.configure(policy, base + ("" if "plain" in opts else "+grid+replay"), True)


def install_training(policy, *, replay=False):
    """Install once after loading the frozen weights. Keep the upstream training loop and optimizer."""
    if (
        not torch.are_deterministic_algorithms_enabled()
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise ValueError("This patch matches deterministic PyTorch with FP32 matrix precision highest")
    config = policy.config
    joint = policy.model.vlm_with_expert
    if not (
        policy.training
        and config.freeze_vision_encoder
        and config.train_expert_only
        and config.train_state_proj
        and not config.use_amp
        and not config.compile_model
        and config.n_obs_steps == 1
        and config.chunk_size == 50
        and config.tokenizer_max_length == 48
        and not config.add_image_special_tokens
        and config.prefix_length == 0
        and tuple(config.resize_imgs_with_padding) == (512, 512)
        and len(config.image_features) == 3
        and config.attention_mode == "cross_attn"
        and joint.num_vlm_layers == joint.num_expert_layers == 16
        and joint.self_attn_every_n_layers == 2
        and not joint.vlm.training
        and not any(p.requires_grad for p in joint.vlm.parameters())
    ):
        raise ValueError("Only the pinned SmolVLA base training configuration is supported")
    if hasattr(joint, "_compact"):
        raise RuntimeError("Use a fresh policy for a different patch")
    fixed_batch = None

    def check(module, args, kwargs):
        nonlocal fixed_batch
        batch = args[0] if args else kwargs["batch"]
        b = len(batch["observation.state"])
        if (
            not module.training
            or (b not in TILES and b not in EXTRA_ROWS)
            or (fixed_batch is not None and b != fixed_batch)
            or batch["observation.state"].shape != (b, 6)
            or batch["action"].shape != (b, 50, 6)
            or batch["observation.language.tokens"].shape != (b, 48)
        ):
            raise ValueError("Unsupported or changed training signature")
        for key in config.image_features:
            x = batch[key]
            if (
                x.shape != (b, 3, 256, 256)
                or key + "_padding_mask" in batch
                or x.requires_grad
                or not x.is_cuda
                or not x.is_contiguous()
                or x.dtype != torch.float32
            ):
                raise ValueError("Expected fixed full RGB tensors without input gradients")
        if b in EXTRA_ROWS:
            if TILES.setdefault(b, EXTRA_ROWS[b]) != EXTRA_ROWS[b]:
                raise RuntimeError("Row selection changed. Revalidate the complete update.")
        fixed_batch = b

    policy.register_forward_pre_hook(check, with_kwargs=True)

    configure(policy, "act+merge+grid8+warp+scale+group" + ("" if replay else "+plain"))
