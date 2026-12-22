"""Carry the support of the key Jacobian through both rotation consumers."""

from functools import partial
import triton
import triton.language as tl
import torch
import bootstrap  # noqa: F401
from install import install_training as configure
from live import Frontier, project, TILES, step, angles, left, finish
from front import read
from warp_norm import ordered


@triton.jit
def _rot(
    X,
    S,
    C,
    Y,
    T: tl.constexpr,
    H: tl.constexpr,
    SB: tl.constexpr,
    SKIP: tl.constexpr,
    ADJ: tl.constexpr,
):
    v = tl.program_id(0) * 256 + tl.arange(0, 256)
    j = v % 32
    i = v // 32
    t = i // H % T
    b = i // (H * T)
    src = i * 64 + j
    coeff = b * SB + t * 32 + j
    use = t >= SKIP
    a = tl.load(X + src, use, 0.0).to(tl.float32)
    d = tl.load(X + src + 32, use, 0.0).to(tl.float32)
    s = tl.load(S + coeff, use, 0.0)
    c = tl.load(C + coeff, use, 0.0)
    if ADJ:
        tl.store(Y + src, a * c + d * s)
        tl.store(Y + src + 32, d * c - a * s)
    else:
        tl.store(Y + src, a * c - d * s)
        tl.store(Y + src + 32, d * c + a * s)


def compute(x, s, c, adjoint):
    b, t, h, d = x.shape
    assert d == 64 and b % 16 == 0 and s.shape == c.shape == (b, t, 1, 32)
    assert s.stride() == c.stride() and s.stride(1) == 32 and s.stride(-1) == 1
    x = x.contiguous()
    y = torch.empty_like(x)
    skip = 240 if adjoint and h == 5 and t in (241, 291) else 0
    _rot[(x.numel() // 512,)](x, s, c, y, t, h, s.stride(0), skip, adjoint, enable_fp_fusion=False)
    return y


class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, c):
        ctx.save_for_backward(s, c)
        return compute(x, s, c, False)

    @staticmethod
    def backward(ctx, g):
        s, c = ctx.saved_tensors
        return compute(g, s, c, True), None, None


def spin(x, pair):
    return Rotate.apply(x, *pair)


class Cut(Frontier):
    def forward(self, p, x, mask, ids, kv):
        joint = self.joint
        b = len(p)
        assert p.shape[1] == 1 and x.shape[1] == 50 and not kv.requires_grad
        t = TILES[b]
        d = 64
        full = angles(ids, d)
        pt = tuple(a[:, :241] for a in full)
        pos = ids[:, 241:]
        xt = angles(pos - pos.min(1, keepdim=True).values, d)
        pad = self.pad
        for i, (layer, e) in enumerate(
            zip(joint.get_vlm_model().text_model.layers, joint.lm_expert.layers, strict=True)
        ):
            last = i == 15
            u, w = layer.self_attn, e.self_attn
            hp = layer.input_layernorm(p).to(u.q_proj.weight.dtype)
            if not last:
                qs = project(u.q_proj, hp, t[0]).view(b, 1, -1, d)
            ks = project(u.k_proj, hp, t[1]).view(b, 1, -1, d)
            vs = project(u.v_proj, hp, t[1]).view(b, 1, -1, d)
            hx = e.input_layernorm(x).to(w.q_proj.weight.dtype)
            qx = w.q_proj(hx).view(b, 50, -1, d)
            if i % 2 == 0:
                kx = w.k_proj(hx).view(b, 50, -1, d)
                vx = w.v_proj(hx).view(b, 50, -1, d)
                q = left(torch.cat((qs, qx), 1), pad)
                qr = spin(q, tuple(a[:, -51 - pad :] for a in full))
                kr = spin(torch.cat((kv[:, i, 0], ks, kx), 1), full)
                y = read(mask[:, -51 - pad :], b, d, qr, kr, torch.cat((kv[:, i, 1], vs, vx), 1), 4)
                py, xy = y[:, pad : pad + 1], y[:, -50:]
            else:
                rk = spin(torch.cat((kv[:, i, 0], ks), 1), pt)
                v = torch.cat((kv[:, i, 1], vs), 1)
                if not last:
                    qr = spin(left(qs, pad), tuple(a[:, -1 - pad :] for a in pt))
                    py = read(mask[:, 240 - pad : 241, :241], b, d, qr, rk, v, 4)[:, -1:]
                kx = w.k_proj(rk.to(w.k_proj.weight.dtype).reshape(b, 241, -1)).view(b, 241, -1, d)
                vx = w.v_proj(v.to(w.v_proj.weight.dtype).reshape(b, 241, -1)).view(b, 241, -1, d)
                xy = read(mask[:, 241:, :241], b, d, spin(qx, xt), kx, vx, 4)
            if not last:
                p = step(layer, p, py, t, i % 2 == 0)
            x = finish(e, x, xy, True)
        return joint.lm_expert.norm(x)


def install_training(policy):
    def check(module, args, kwargs):
        batch = args[0] if args else kwargs["batch"]
        n = len(batch["observation.state"])
        if n not in (64, 96, 128, 144) or batch["observation.language.attention_mask"].shape != (n, 48):
            raise ValueError("Use a validated physical batch and 48 text positions")

    configure(policy, lookup=False, normalization=partial(ordered, r=1, pack=True), model_factory=Cut)
    policy.register_forward_pre_hook(check, with_kwargs=True)
