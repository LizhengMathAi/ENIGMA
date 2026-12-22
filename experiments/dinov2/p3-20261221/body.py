"""One frozen DINOv2-B/14 backbone. Views are chosen from the consumer indices."""

import os
from pathlib import Path
import torch
import torch.nn.functional as F
from dinov2.hub.backbones import dinov2_vitb14
from types import MethodType

CACHE = Path(os.environ.get("P3_CACHE", Path.home() / ".cache/gradient-agent/p3"))


def setup(deterministic=True):
    torch.use_deterministic_algorithms(deterministic)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(209652396)


def model(pretrained=True):
    m = dinov2_vitb14(pretrained=False)
    if pretrained:
        m.load_state_dict(
            torch.load(CACHE / "backbone.pth", map_location="cpu", weights_only=True), strict=True
        )
    return m.eval().requires_grad_(False).cuda()


def center(x):
    assert x.shape[2] == x.shape[3]
    k = (-x.shape[-1]) % 14
    return F.pad(x, (k // 2, k - k // 2) * 2)


@torch.library.custom_op("adep3::slices", mutates_args=(), device_types="cuda")
def slices(
    x: torch.Tensor, u: torch.Tensor, a: torch.Tensor, v: torch.Tensor, b: torch.Tensor, chunk: int
) -> torch.Tensor:
    y = torch.empty_like(x)
    assert x.is_contiguous()
    out = y.view(-1, 768)
    src = x.view(-1, 768)
    for i in range(0, len(src), chunk):
        z = F.linear(src[i : i + chunk], u, a)
        torch.addmm(b, F.gelu(z), v.T, out=out[i : i + chunk])
    return y


@slices.register_fake
def _(x, u, a, v, b, chunk):
    return torch.empty_like(x)


def limited(self, x):
    return slices(x, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, self.rows)


def backbone(m, kind="all", compiled=True):
    if kind.startswith("piece"):
        for layer in m.blocks:
            layer.mlp.rows = int(kind[5:])
            layer.mlp.forward = MethodType(limited, layer.mlp)
    if kind == "all":

        def fn(x):
            return m.get_intermediate_layers(center(x), n=[8, 9, 10, 11], reshape=True)
    elif kind == "last" or kind.startswith("piece"):

        def fn(x):
            return m.get_intermediate_layers(center(x), n=[11], reshape=True)
    elif kind == "static":
        position = {}

        def fn(x):
            b, _, h, w = x.shape
            side = (h + 13) // 14
            h = m.patch_embed(center(x))
            q = torch.cat((m.cls_token.expand(b, -1, -1), h), 1)
            z = q + position[side]
            for layer in m.blocks:
                z = layer(z)
            return (m.norm(z)[:, 1:].view(b, side, side, 768).permute(0, 3, 1, 2).contiguous(),)

        for side in (37, 74, 110, 147):
            a = m.pos_embed.new_empty((1, side**2 + 1, 768))
            position[side] = m.interpolate_pos_encoding(a, side * 14, side * 14)
    else:
        raise ValueError(kind)
    return torch.compile(fn, dynamic=False, fullgraph=True) if compiled else fn
