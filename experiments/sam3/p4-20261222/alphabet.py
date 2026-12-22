"""Finite BF16 alphabet with separate primal and analytic pullback tables for SAM3."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _terms(X, H, D, FMA: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(X + i).to(tl.float32)
    p = 1.0 + libdevice.erf(x * 0.7071067811865476)
    s = libdevice.exp(x * x * (-0.5)) * 0.3989422804014327
    tl.store(H + i, (x * 0.5) * p)
    if FMA:
        tl.store(D + i, tl.fma(x, s, p * 0.5))
    else:
        tl.store(D + i, p * 0.5 + x * s)


def tables(kind):
    x = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16)
    if kind == "tails":
        t = x.double()
        p = torch.special.erfc(-t * 0.7071067811865476) * 0.5
        return (t * p).bfloat16(), (p + t * (torch.exp(-0.5 * t * t) * 0.3989422804014327)).float()
    h = torch.empty_like(x)
    d = torch.empty_like(x, dtype=torch.float32)
    _terms[(256,)](x, h, d, kind != "splitLUT", enable_fp_fusion=False)
    return h, d


class Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h, d):
        assert x.dtype == torch.bfloat16
        ctx.save_for_backward(x, d)
        return h[x.view(torch.int16).int() & 65535]

    @staticmethod
    def backward(ctx, g):
        x, d = ctx.saved_tensors
        return (g.float() * d[x.view(torch.int16).int() & 65535]).bfloat16(), None, None


def install(trunk, kind):
    h, d = tables(kind)

    def apply(x):
        return Pair.apply(x, h, d)

    for b in trunk.blocks:
        assert isinstance(b.mlp.act, torch.nn.GELU) and b.mlp.act.approximate == "none"
        b.mlp.act.forward = apply


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    torch.manual_seed(123)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    full = torch.arange(65536, device="cuda").short().view(torch.bfloat16)
    full[~torch.isfinite(full)] = 0.0
    x = torch.cat([full, torch.randn(65536, device="cuda", dtype=torch.bfloat16)]).requires_grad_()
    g = torch.randn_like(x)
    a = torch.compile(torch.nn.GELU(), fullgraph=True)(x)
    b = torch.autograd.grad(a, x, g)[0]
    logs = {}
    for kind in ("LUT", "splitLUT", "tails"):
        h, d = tables(kind)
        y = Pair.apply(x, h, d)
        z = torch.autograd.grad(y, x, g)[0]
        logs[kind] = dict(
            fwd=int((a.view(torch.int16) != y.view(torch.int16)).sum()),
            bwd=int((b.view(torch.int16) != z.view(torch.int16)).sum()),
        )
    print(logs)
    Path(sys.argv[1]).write_text(json.dumps(logs, indent=2) + "\n")
