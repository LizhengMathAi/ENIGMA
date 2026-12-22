"""Reduce primal local pair contractions, then restore the full ordered adjoint."""

from types import SimpleNamespace
import torch
from rotate import Rotated, _pairs


def unfold(x, rep):
    # Flash expects contiguous head coordinates with sequence-major physical layout.
    return x.transpose(1, 2).index_select(0, rep).transpose(1, 2)


class Tied(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, c, v, b, phase, take, rep):
        assert x.shape == (9, 24, 24, 1024) and x.dtype == torch.bfloat16
        assert take.shape == (7,) and not phase.requires_grad
        u = x.index_select(0, take).reshape(-1, 1024)
        w, v = w.bfloat16(), v.bfloat16()
        z = torch.addmm(c.bfloat16(), u, w.t()).reshape(7, 24, 24, 3072)
        q, k, val = Rotated.apply(z, phase, 0, 0)
        t, lse, seq1, seq2, m, n, rng, extra, _ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, val
        )
        assert m == n == 576 and seq1 is None and seq2 is None
        h = t.transpose(1, 2).reshape(-1, 1024)
        y = torch.addmm(b.bfloat16(), h, v.t())
        ctx.save_for_backward(x, w, v, phase, q, k, val, t, lse, rng, extra, rep)
        return y.view(7, 24, 24, 1024).index_select(0, rep)

    @staticmethod
    def backward(ctx, dy):
        x, w, v, phase, q, k, val, t, lse, rng, extra, rep = ctx.saved_tensors
        q, k, val, t = [unfold(a, rep) for a in (q, k, val, t)]
        g = dy.reshape(5184, 1024)
        dt = (g @ v).reshape(9, 576, 16, 64).transpose(1, 2)
        dv = g.t() @ t.transpose(1, 2).reshape(5184, 1024)
        grads = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            dt, q, k, val, t, lse.index_select(0, rep), None, None, 576, 576, 0.0, False, rng, extra
        )
        dz = x.new_empty(5184, 3072)
        assert all(r.stride(-1) == 1 for r in grads)
        _pairs[(5184 * 4,)](
            None,
            torch.view_as_real(phase),
            dz,
            *grads,
            576,
            5184,
            *(tuple(r.stride()) for r in grads),
            True,
            0,
            0,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return (
            (dz @ w).view_as(x),
            (dz.t() @ x.reshape(5184, 1024)).float(),
            dz.sum(0).float(),
            dv.float(),
            g.sum(0).float(),
            None,
            None,
            None,
        )


def replace(m, plan):
    ordinary = m.forward

    def run(x):
        if not plan:
            return ordinary(x)
        return Tied.apply(
            x,
            m.qkv.weight,
            m.qkv.bias,
            m.proj.weight,
            m.proj.bias,
            m.freqs_cis,
            plan["pick"],
            plan["win"],
        )

    m.forward = run


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    from rotate import install
    from torch import nn

    torch.manual_seed(19)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    m = nn.Module()
    m.qkv = nn.Linear(1024, 3072, device="cuda")
    m.proj = nn.Linear(1024, 1024, device="cuda")
    m.num_heads = 16
    m.use_rel_pos = False
    m.use_rope = True
    m.freqs_cis = torch.polar(torch.ones(576, 32, device="cuda"), torch.randn(576, 32, device="cuda"))
    install(SimpleNamespace(blocks=[SimpleNamespace(attn=m)]))
    take = torch.arange(7, device="cuda")
    rep = torch.tensor([0, 1, 2, 3, 4, 5, 6, 1, 1], device="cuda")
    x = torch.randn(7, 24, 24, 1024, dtype=torch.bfloat16, device="cuda")[rep].requires_grad_()
    g = torch.randn_like(x)

    def apply():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        return (y, *torch.autograd.grad(y, (x, *m.parameters()), g))

    ref = apply()
    replace(m, dict(pick=take, win=rep))
    got = apply()
    diff = [int((a != b).sum()) for a, b in zip(ref, got, strict=True)]
    print(diff)
    Path(sys.argv[1]).write_text(json.dumps(dict(diff=diff)) + "\n")
