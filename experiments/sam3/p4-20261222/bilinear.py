"""Seven products with the transposed linear forms shared by both cotangents."""

import torch


def quadrants(x):
    a, b = x.chunk(2, dim=0)
    return (*a.chunk(2, dim=1), *b.chunk(2, dim=1))


def join(a, b, c, d):
    return torch.cat([torch.cat([a, b], 1), torch.cat([c, d], 1)])


def lhs(x):
    a, b, c, d = quadrants(x)
    return torch.stack([a + d, c + d, a, d, a + b, c - a, b - d])


def rhs(x):
    a, b, c, d = quadrants(x)
    return torch.stack([a + d, a, b - d, c - a, d, a + b, c + d])


def out(x):
    a, b, c, d, e, f, g = x.unbind()
    return join(a + d - e + g, c + e, b + d, a - b + c + f)


def pull_out(x):
    a, b, c, d = quadrants(x)
    return torch.stack([a + d, c - d, b + d, a + c, b - a, d, a])


def pull_l(x):
    a, b, c, d, e, f, g = x.unbind()
    return join(a + c + e - f, e + g, b + f, a + b + d - g)


def pull_r(x):
    a, b, c, d, e, f, g = x.unbind()
    return join(a + b - d + f, c + f, d + g, a - c + e + g)


def mm(a, b):
    if a.dtype == torch.float64:
        return torch.bmm(a, b)
    return torch.bmm(a, b, out_dtype=torch.float32)


class Products(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        left, r = lhs(x), rhs(w.t())
        ctx.save_for_backward(left, r)
        return (out(mm(left, r)) + b).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        left, r = ctx.saved_tensors
        h = pull_out(g)
        return (
            pull_l(mm(h, r.transpose(1, 2))).to(g.dtype),
            pull_r(mm(left.transpose(1, 2), h)).t().to(g.dtype),
            g.sum(0),
        )


def install(trunk, kind):
    def linear(x, w, b):
        return Products.apply(x.reshape(-1, x.shape[-1]).bfloat16(), w.bfloat16(), b.bfloat16()).view(
            *x.shape[:-1], w.shape[0]
        )

    def wrap(m):
        m.forward = lambda x: linear(x, m.weight, m.bias)

    for layer in trunk.blocks:
        if kind != "last7":
            wrap(layer.mlp.fc1)
        if kind != "first7":
            wrap(layer.mlp.fc2)


if __name__ == "__main__":
    from pathlib import Path
    import sys
    import json

    torch.manual_seed(844)

    def compare(dtype, sizes):
        m, k, n = sizes
        x, w, b, g = [
            torch.randn(*s, device="cuda", dtype=dtype, requires_grad=True)
            for s in [(m, k), (n, k), (n,), (m, n)]
        ]
        z = Products.apply(x, w, b)
        v = torch.nn.functional.linear(x, w, b)
        zs = (z, *torch.autograd.grad(z, (x, w, b), g))
        vs = (v, *torch.autograd.grad(v, (x, w, b), g))
        ref = [
            x.double() @ w.double().t() + b.double(),
            g.double() @ w.double(),
            g.double().t() @ x.double(),
            g.double().sum(0),
        ]

        def relative(a):
            return [
                float(
                    torch.linalg.norm(u.detach().double() - r.detach()) / torch.linalg.norm(r.detach())
                )
                for u, r in zip(a, ref)
            ]

        return dict(dense=relative(vs), seven=relative(zs))

    tests = dict(identity=compare(torch.float64, (96, 48, 80)))
    assert max(tests["identity"]["seven"]) < 1.0e-13
    for k, n in ((1024, 4736), (4736, 1024)):
        tests[str(k)] = compare(torch.bfloat16, (5184, k, n))
    print(tests)
    Path(sys.argv[1]).write_text(json.dumps(tests, indent=2) + "\n")
