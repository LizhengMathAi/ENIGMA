"""Complete planar pairs and their adjoints in the layout of the two surrounding contractions."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pairs(
    X,
    F,
    R,
    Q,
    K,
    V,
    N: tl.constexpr,
    S: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    BACK: tl.constexpr,
    REAL: tl.constexpr,
    IMAG: tl.constexpr,
):
    # One program maps four entire 64-coordinate heads at one spatial location.
    t = tl.program_id(0)
    i = t // 4
    j = t % 4 * 128 + tl.arange(0, 128)
    h = j // 32
    p = 2 * (j % 32)
    f = (i % N) * 64 + p
    a = tl.load(F + f)
    b = tl.load(F + f + 1)
    if BACK:
        b = -b
    for r in tl.static_range(2):
        if BACK:
            if r == 0:
                d = i // N * SQ[0] + h * SQ[1] + i % N * SQ[2] + p
                u = tl.load(Q + d).to(tl.float32)
                v = tl.load(Q + d + 1).to(tl.float32)
            else:
                d = i // N * SK[0] + h * SK[1] + i % N * SK[2] + p
                u = tl.load(K + d).to(tl.float32)
                v = tl.load(K + d + 1).to(tl.float32)
        else:
            d = i * 3072 + r * 1024 + j * 2
            u = tl.load(X + d).to(tl.float32)
            v = tl.load(X + d + 1).to(tl.float32)
        if REAL == 0:
            x = tl.fma(u, a, -(v * b))
        elif REAL == 1:
            x = tl.fma(-v, b, u * a)
        else:
            x = u * a - v * b
        if IMAG == 0:
            y = tl.fma(u, b, v * a)
        elif IMAG == 1:
            y = tl.fma(v, a, u * b)
        else:
            y = u * b + v * a
        if BACK:
            z = i * 3072 + r * 1024 + j * 2
        else:
            z = (r * S + i) * 1024 + j * 2
        tl.store(R + z, x)
        tl.store(R + z + 1, y)
    if BACK:
        offset = i // N * SV[0] + h * SV[1] + i % N * SV[2] + p
        z = i * 3072 + 2048 + j * 2
        tl.store(R + z, tl.load(V + offset))
        tl.store(R + z + 1, tl.load(V + offset + 1))


class Rotated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, f, real, imag):
        n = x.numel() // 3072
        b = x.shape[0]
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        assert f.shape == (n // b, 32) and f.is_contiguous() and f.dtype == torch.complex64
        out = x.new_empty(2, b, n // b, 16, 64)
        ctx.save_for_backward(f)
        ctx.meta = x.shape, n, n // b, real, imag
        _pairs[(n * 4,)](
            x,
            torch.view_as_real(f),
            out,
            None,
            None,
            None,
            n // b,
            n,
            None,
            None,
            None,
            False,
            real,
            imag,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return (
            out[0].transpose(1, 2),
            out[1].transpose(1, 2),
            x.view(b, n // b, 3, 16, 64)[:, :, 2].transpose(1, 2),
        )

    @staticmethod
    def backward(ctx, q, k, v):
        (f,) = ctx.saved_tensors
        shape, n, m, real, imag = ctx.meta
        grads = [g if g.stride(-1) == 1 else g.contiguous() for g in (q, k, v)]
        out = q.new_empty(shape)
        _pairs[(n * 4,)](
            None,
            torch.view_as_real(f),
            out,
            *grads,
            m,
            n,
            *(tuple(g.stride()) for g in grads),
            True,
            real,
            imag,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out, None, None, None


def install(trunk):
    from types import MethodType

    def forward(self, x):
        assert x.ndim == 4 and not self.use_rel_pos and self.use_rope and self.num_heads == 16
        q, k, v = Rotated.apply(self.qkv(x), self.freqs_cis, 0, 0)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(x.shape))

    for layer in trunk.blocks:
        layer.attn.forward = MethodType(forward, layer.attn)


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    from sam3.model.vitdet import apply_rotary_enc

    torch.manual_seed(991)
    logs = []
    for length in (576, 5184):
        x = torch.randn(1, length, 3, 16, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        f = torch.polar(torch.ones(length, 32, device="cuda"), torch.randn(length, 32, device="cuda"))
        q, k, v = x.permute(2, 0, 3, 1, 4).unbind()
        ref = (*apply_rotary_enc(q, k, f), v)
        g = [torch.randn_like(t) for t in ref]
        dx = torch.autograd.grad(ref, x, g)[0]
        for a in range(3):
            for b in range(3):
                got = Rotated.apply(x, f, a, b)
                grad = torch.autograd.grad(got, x, g)[0]
                err = [(u != w).sum().item() for u, w in zip((*ref, dx), (*got, grad), strict=True)]
                logs.append(dict(length=length, a=a, b=b, errors=err))
                print(length, a, b, err)
    Path(sys.argv[1]).write_text(json.dumps(logs, indent=2) + "\n")
