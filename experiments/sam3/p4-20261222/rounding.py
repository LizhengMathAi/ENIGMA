"""Move the two inner rounding boundaries past the nonlinearity and its pullback."""

import torch


def product(x, w):
    return torch.mm(x, w, out_dtype=torch.float32)


class Smooth(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, u, c, v, b):
        with torch.autocast("cuda", enabled=False):
            a = x.reshape(5184, 1024).bfloat16()
            u, v = u.bfloat16(), v.bfloat16()
            z = product(a, u.t()) + c
            h = ((0.5 * z) * torch.erfc(-0.7071067811865476 * z)).bfloat16()
            ctx.save_for_backward(a, u, v, z, h)
            return (product(h, v.t()) + b).bfloat16().reshape(1, 72, 72, 1024)

    @staticmethod
    def backward(ctx, g):
        a, u, v, z, h = ctx.saved_tensors
        g = g.reshape(5184, 1024)
        hprime = 0.5 * torch.erfc(-0.7071067811865476 * z) + z * (
            torch.exp(-0.5 * z * z) * 0.3989422804014327
        )
        dz = (product(g, v) * hprime).bfloat16()
        return (
            product(dz, u).view(1, 72, 72, 1024),
            product(dz.t(), a),
            dz.sum(0, dtype=torch.float32),
            product(g.t(), h),
            g.sum(0, dtype=torch.float32),
        )


def smooth(x, u, c, v, b):
    return Smooth.apply(x, u, c, v, b)


def install(trunk):
    fn = torch.compile(smooth, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def swap(m):
        m.forward = lambda x: fn(x, m.fc1.weight, m.fc1.bias, m.fc2.weight, m.fc2.bias)

    for b in trunk.blocks:
        swap(b.mlp)
