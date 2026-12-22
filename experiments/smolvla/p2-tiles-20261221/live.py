"""Regroup the 192-fold state replication. Frontier equations follow p2-batch-20261221/partition.py."""

import torch
from context import rewrite  # noqa: F401
from partition import Frontier, TILES, project, angles, rotate, left, finish
from rows import group


class Shared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        assert x.size(1) == 1 and not w.requires_grad
        ctx.save_for_backward(w)
        return group(x, w.T, 8, 32)

    @staticmethod
    def backward(ctx, delta):
        return group(delta, ctx.saved_tensors[0], 8, 32), None


def step(layer, h, attended, t, even):
    p = layer.self_attn.o_proj
    o = (Shared.apply(attended, p.weight) if even else project(p, attended, t[0])).clone()
    o += h
    skip = o.clone()
    z = layer.post_attention_layernorm(o)
    m = layer.mlp
    g = m.act_fn(project(m.gate_proj, z, t[2]))
    u = project(m.up_proj, z, t[2])
    y = project(m.down_proj, g * u, t[3]).clone()
    y += skip
    return y


class Reduced(Frontier):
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
                p = step(layer, p, py, t, i % 2 == 0 and not self.flat)
            x = finish(e, x, xy, True)
        return joint.lm_expert.norm(x)
