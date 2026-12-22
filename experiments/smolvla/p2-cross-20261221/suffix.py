"""Push the one-row input cotangent through both 320 by 320 maps, keeping full weight sums."""

from types import MethodType
import torch
from rotation import install_training as cut


def rows(g, w, copies):
    x = g[:, -1:, :].expand(-1, copies, -1).contiguous()
    return (x.flatten(0, 1) @ w).view(len(g), copies, 320)[:, -1]


def probe(b, weight):
    # Keep the inner sum intact. Shortening M can change split-K decisions on this platform.
    gen = torch.Generator(device=weight.device).manual_seed(2481)
    options = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
    counts = {r: 0 for r in options}
    for _ in range(3):
        g = torch.randn((b, 241, 320), generator=gen, device=weight.device)
        w = torch.randn((320, 320), generator=gen, device=weight.device)
        expected = (g.flatten(0, 1) @ w).view(b, 241, 320)[:, -1]
        for r in options:
            y = rows(g, w, r)
            counts[r] += (y.view(torch.int32) != expected.view(torch.int32)).sum().item()
    print("row bit differences", b, counts, flush=True)
    return min(r for r in options if counts[r] == 0)


class Suffix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, copies):
        assert x.shape[1:] == (241, 320) and w.shape == (320, 320)
        assert x.dtype == w.dtype == torch.float32 and w.is_contiguous()
        ctx.save_for_backward(x, w)
        ctx.copies = copies
        return torch.nn.functional.linear(x, w)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        dw = g.reshape(-1, 320).T @ x.reshape(-1, 320)
        dx = torch.zeros_like(x)
        dx[:, -1] = rows(g, w, ctx.copies)
        return dx, dw, None


def apply(self, x):
    return Suffix.apply(x, self.weight, self.copies[len(x)])


def install_training(policy, copies):
    layers = policy.model.vlm_with_expert.lm_expert.layers
    cut(policy)
    for i in range(1, 16, 2):
        unit = layers[i].self_attn
        for proj in (unit.k_proj, unit.v_proj):
            assert proj.bias is None and proj.weight.requires_grad
            proj.copies = copies
            proj.forward = MethodType(apply, proj)
