"""Separate the invariant rows from the differentiable frontier of a SmolVLA update."""

from pathlib import Path
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2-20261221"))
from rewrites import angles, rotate, finish

# Rows of padding to preserve GEMM rounding on the measured PyTorch/cuBLAS build.
# Order: 960->960, 960->320, 960->2560, 2560->960. Each pair is (forward, adjoint).
TILES = {
    16: ((17, 17), (38, 3), (5, 17), (17, 5)),
    32: ((9, 9), (19, 3), (3, 9), (22, 3)),
    48: ((6, 6), (13, 6), (3, 6), (6, 3)),
    64: ((5, 5), (10, 5), (3, 5), (5, 3)),
}


def product(x, w, rows):
    if rows < 0:
        a = x.expand(-1, -rows, -1).contiguous()
        return torch.bmm(a, w.expand(x.shape[0], -1, -1))[:, -1:].contiguous()
    a = x.expand(-1, rows, -1).contiguous()
    return (a @ w)[:, -1:, :].contiguous()


class Live(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, tiles):
        assert not w.requires_grad and x.shape[1] == 1
        ctx.save_for_backward(w)
        ctx.rows = tiles[1]
        return product(x, w.T, tiles[0])

    @staticmethod
    def backward(ctx, dy):
        return product(dy, ctx.saved_tensors[0], ctx.rows), None, None


def project(layer, x, tiles):
    assert layer.bias is None
    return Live.apply(x, layer.weight, tiles)


def advance(layer, h, attended, t, even):
    # The full projection sees a noncontiguous [B,241,D] slice every other layer.
    # Negative counts select a batched product with the original batch stride class.
    o = project(layer.self_attn.o_proj, attended, (-192, -192) if even else t[0]).clone()
    o += h
    skip = o.clone()
    z = layer.post_attention_layernorm(o)
    m = layer.mlp
    g = m.act_fn(project(m.gate_proj, z, t[2]))
    u = project(m.up_proj, z, t[2])
    y = project(m.down_proj, g * u, t[3]).clone()
    y += skip
    return y


def left(x, count):
    if count == 0:
        return x
    return F.pad(x, (0, 0, 0, 0, count, 0))


@torch.no_grad()
def invariant(joint, p, mask, ids):
    """Compute pre-rotation K,V at all fixed positions. Never read the live state."""
    p = p.detach().clone()
    p[:, -1] = 0
    b, n = p.shape[:2]
    assert n == 241 and ids.shape[1] == 291
    fixed = []
    d = 64
    rot = angles(ids, d)
    for i, layer in enumerate(joint.get_vlm_model().text_model.layers):
        u = layer.self_attn
        h = layer.input_layernorm(p).to(u.q_proj.weight.dtype)
        k = u.k_proj(h).view(b, n, -1, d)
        v = u.v_proj(h).view(b, n, -1, d)
        fixed.append(torch.stack([k[:, :-1], v[:, :-1]], 1))
        if i == 15:
            break
        q = u.q_proj(h).view(b, n, -1, d)
        length = n if i % 2 else ids.shape[1]
        if getattr(joint, "_compact", False):
            from frozen import compact

            y = compact(q, k, v, rot, mask[:, :length, :length], wide=joint._compact == "wide")
        else:
            if length > n:
                q, k, v = [F.pad(a, (0, 0, 0, 0, 0, length - n)) for a in (q, k, v)]
            tables = (rot[0][:, :length], rot[1][:, :length])
            y = joint.eager_attention_forward(
                mask[:, :length, :length], b, d, rotate(q, tables, True), rotate(k, tables, True), v
            )
        p = finish(layer, p, y[:, :n], True)
    return torch.stack(fixed, 1)


class Frontier(torch.nn.Module):
    def __init__(self, joint, pad=16, tiles="tuned", flat=False):
        super().__init__()
        self.joint = joint
        self.pad = pad
        self.tiles = tiles
        self.flat = flat

    def forward(self, p, x, mask, ids, kv):
        joint = self.joint
        b = p.shape[0]
        n = 241
        d = 64
        assert p.shape[1] == 1 and x.shape[1] == 50
        t = TILES[b] if self.tiles == "tuned" else ((int(self.tiles), int(self.tiles)),) * 4
        full = angles(ids, d)
        pt = (full[0][:, :n], full[1][:, :n])
        pos = ids[:, n:]
        xt = angles(pos - pos.min(1, keepdim=True).values, d)
        pad = self.pad
        att = joint.eager_attention_forward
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
            k = torch.cat((kv[:, i, 0], ks), 1)
            v = torch.cat((kv[:, i, 1], vs), 1)
            hx = e.input_layernorm(x).to(w.q_proj.weight.dtype)
            qx = w.q_proj(hx).view(b, 50, -1, d)
            if i % 2 == 0:
                kx = w.k_proj(hx).view(b, 50, -1, d)
                vx = w.v_proj(hx).view(b, 50, -1, d)
                q = left(torch.cat((qs, qx), 1), pad)
                qr = rotate(q, (full[0][:, -51 - pad :], full[1][:, -51 - pad :]), True)
                kr = rotate(torch.cat((k, kx), 1), full, True)
                y = att(mask[:, -51 - pad :], b, d, qr, kr, torch.cat((v, vx), 1))
                py = y[:, pad : pad + 1]
                xy = y[:, -50:]
            else:
                rk = rotate(k, pt, True)
                if not last:
                    qr = rotate(left(qs, pad), (pt[0][:, -1 - pad :], pt[1][:, -1 - pad :]), True)
                    py = att(mask[:, n - 1 - pad : n, :n], b, d, qr, rk, v)[:, -1:]
                kx = w.k_proj(rk.to(w.k_proj.weight.dtype).reshape(b, n, -1)).view(b, n, -1, d)
                vx = w.v_proj(v.to(w.v_proj.weight.dtype).reshape(b, n, -1)).view(b, n, -1, d)
                xy = att(mask[:, n:, :n], b, d, rotate(qx, xt, True), kx, vx)
            if not last:
                p = advance(layer, p, py, t, i % 2 == 0 and not self.flat)
            x = finish(e, x, xy, True)
        return joint.lm_expert.norm(x)


def specialize(joint, pad=16, tiles="tuned", replay=False):
    model = Frontier(joint, pad, tiles)
    captured = None

    def forward(attention_mask, position_ids, inputs_embeds, past_key_values=None, use_cache=False):
        nonlocal captured
        if not joint.training or use_cache or past_key_values is not None:
            raise ValueError("Training only")
        p, x = inputs_embeds
        saved = getattr(joint, "_precomputed", None)
        kv = invariant(joint, p, attention_mask, position_ids) if saved is None else saved
        values = (p[:, -1:].contiguous(), x, attention_mask, position_ids, kv)
        if replay and captured is None:
            fixed = tuple(v.detach().clone().requires_grad_(v.requires_grad) for v in values)
            captured = torch.cuda.make_graphed_callables(model, fixed, num_warmup_iters=2)
        out = (captured or model)(*values)
        return [None, out], None

    joint.forward = forward
