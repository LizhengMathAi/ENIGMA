"""256 -> 512 bilinear pullback of the sample indices, then normalize and convert once."""

import torch
import triton
import triton.language as tl


@triton.jit
def _twice(X, Y, ORDER: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = idx // 262144
    j = idx % 512
    i = idx // 512 % 512
    u = tl.maximum((j + 1) // 2 - 1, 0)
    v = tl.maximum((i + 1) // 2 - 1, 0)
    x = tl.minimum(u + 1, 255)
    y = tl.minimum(v + 1, 255)
    a = tl.load(X + z * 65536 + v * 256 + u)
    b = tl.load(X + z * 65536 + v * 256 + x)
    c = tl.load(X + z * 65536 + y * 256 + u)
    d = tl.load(X + z * 65536 + y * 256 + x)
    wx = tl.where(j == 0, 0.0, tl.where(j % 2 == 0, 0.75, 0.25))
    wy = tl.where(i == 0, 0.0, tl.where(i % 2 == 0, 0.75, 0.25))
    if ORDER % 2 == 0:
        hi = tl.fma(1.0 - wx, a, wx * b)
        lo = tl.fma(1.0 - wx, c, wx * d)
    else:
        hi = tl.fma(wx, b, (1.0 - wx) * a)
        lo = tl.fma(wx, d, (1.0 - wx) * c)
    if ORDER < 2:
        r = tl.fma(1.0 - wy, hi, wy * lo)
    else:
        r = tl.fma(wy, lo, (1.0 - wy) * hi)
    if ORDER == 4:
        hi = a + (b - a) * wx
        lo = c + (d - c) * wx
        r = hi + (lo - hi) * wy
    tl.store(Y + idx, r * 2.0 - 1.0)


def twice(x, order=0):
    assert x.is_cuda and x.dtype == torch.float32 and x.is_contiguous() and x.shape[1:] == (3, 256, 256)
    y = x.new_empty((len(x), 3, 512, 512), dtype=torch.bfloat16)
    _twice[(y.numel() // 512,)](x, y, order, 512, enable_fp_fusion=False)
    return y


def prepare(policy, order=4):
    def images(batch):
        keys = policy.config.image_features
        pixels = [twice(batch[k], order) for k in keys]
        masks = [
            batch[k + "_padding_mask"].bool()
            if k + "_padding_mask" in batch
            else torch.ones(len(x), device=x.device, dtype=torch.bool)
            for k, x in zip(keys, pixels)
        ]
        return pixels, masks

    policy.prepare_images = images


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    for x in (
        torch.randint(256, (16, 3, 256, 256), device="cuda").float() / 255,
        torch.rand((16, 3, 256, 256), device="cuda"),
    ):
        ref = (
            F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False) * 2.0 - 1.0
        ).bfloat16()
        for order in range(5):
            y = twice(x, order)
            print(order, (ref != y).sum().item(), (ref - y).abs().max().item())
