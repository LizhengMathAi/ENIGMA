"""DINOv2-B/14 frozen training path for the single-device ADE20K experiment."""

from types import MethodType
import torch
from training import install_training

MODES = {
    "hoist": 1,
    "staged": 2,
    "fixed": 3,
    "strict": 3,
    "mixed": 1,
    "affine": 4,
    "plain": 5,
    "separate": 6,
    "quad_strict": 3,
    "quad_mix": 4,
    "quad_native": 3,
}


@torch.library.custom_op("adep32::pairs", mutates_args=(), device_types="cuda")
def merged(z: torch.Tensor, mode: int) -> torch.Tensor:
    if (
        z.ndim != 3
        or z.size(0) != 2
        or z.size(2) != 2304
        or z.size(1) not in (12101, 21610, 33490)
        or not z.is_contiguous()
        or z.dtype != torch.float32
        or not z.is_cuda
        or z.device.index != torch.cuda.current_device()
    ):
        raise ValueError("Use the validated two-image FP32 signature on the current device")
    if mode == 1:
        from hoist import run

        return run(z, (128, 32, 4, 2, 1, True))
    if mode in (2, 3):
        from order import run

        return run(z, 0, "staged" if mode == 2 else "fixed1")
    if mode in (4, 5, 6):
        from lanes import run

        return run(z, (128, 32, 4, 2, 2 if mode == 6 else 0, mode != 5))
    raise ValueError(mode)


@merged.register_fake
def _(z, mode):
    return z.new_empty((len(z), z.shape[1], 768))


def weighted(self, x, attn_bias=None):
    assert not self.training and attn_bias is None
    return self.proj(merged(self.qkv(x), self._choice))


def install(net, enc, arm="fixed"):
    """Install once, before wrapping, compiling or constructing any optimizer."""
    if arm not in MODES:
        raise ValueError(arm)
    if (
        not net.training
        or enc.training
        or any(t.requires_grad for t in enc.parameters())
        or len(enc.blocks) != 12
        or enc.embed_dim != 768
        or enc.num_register_tokens
        or enc.patch_size != 14
        or next(enc.parameters()).dtype != torch.float32
        or not next(enc.parameters()).is_cuda
        or torch.cuda.get_device_capability() != (8, 6)
        or any(hasattr(layer.attn, "_choice") for layer in enc.blocks)
    ):
        raise ValueError("Expected a fresh, frozen FP32 B/14 with no register tokens on SM86")
    if (
        not torch.are_deterministic_algorithms_enabled()
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise ValueError("Use the same deterministic FP32 settings as the paired runs")
    if arm in ("strict", "mixed", "affine", "plain", "separate", "quad_strict", "quad_mix"):
        for layer in enc.blocks:
            for linear in (layer.attn.qkv, layer.mlp.fc1, layer.mlp.fc2):
                linear.weight = torch.nn.Parameter(
                    linear.weight.detach().T.contiguous().T, requires_grad=False
                )
    for layer in enc.blocks:
        layer.attn.forward = MethodType(weighted, layer.attn)
        layer.attn._choice = MODES[arm]
    install_training(net, enc)
    if arm.startswith("quad_"):
        from quad import attach

        attach(net)


def choose(side, precision="strict"):
    """Validated family for this frozen signature. Return the raw experiment ID."""
    if side not in (1536, 2048, 2560) or precision not in ("strict", "mixed"):
        raise ValueError("Use 1536, 2048 or 2560 with precision='strict' or 'mixed'")
    if precision == "strict":
        # A changed GEMM layout fails the 1536 regression despite equal attention outputs.
        return {1536: "quad_native", 2048: "quad_strict", 2560: "strict"}[side]
    return "separate" if side == 2560 else "quad_mix"


def install_pairs(net, enc, side, precision="strict"):
    """Select once for a fixed crop before constructing the single-device optimizer."""
    arm = choose(side, precision)
    install(net, enc, arm)
    forward = net.backbone.forward

    def bound(x):
        if (
            x.shape != (2, 3, side, side)
            or x.dtype != torch.float32
            or not x.is_cuda
            or torch.is_autocast_enabled()
            or not torch.are_deterministic_algorithms_enabled()
        ):
            raise ValueError(
                "Expected two square FP32 RGB images at the selected resolution without AMP"
            )
        return forward(x)

    net.backbone.forward = bound
    return arm
