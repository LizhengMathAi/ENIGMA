"""Local tests of a complete residual map, 12 actual sets of coefficients on fresh official samples."""

import json
import sys
import statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from context import build, bench, vision, measure
from bilinear import project, stream
from lattice import pull
from algebra import gelu, strassen, rights


def splits(z):
    return tuple(u.transpose(1, 2) for u in z.view(len(z), 1024, 3, 12, 64).unbind(2))


def canonical(z):
    q, k, v = splits(z)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(len(z), 1024, 768)


def head(z, method):
    q, k, v = splits(z)
    if method == "seven":

        def product(x, y):
            a, b = x.chunk(2, -2)
            e, g = y.chunk(2, -2)
            a, b, c, d = (*a.chunk(2, -1), *b.chunk(2, -1))
            e, f, g, h = (*e.chunk(2, -1), *g.chunk(2, -1))
            p = (a + d) @ (e + h)
            k = (c + d) @ e
            r = a @ (f - h)
            s = d @ (g - e)
            t = (a + b) @ h
            u = (c - a) @ (e + f)
            v = (b - d) @ (g + h)
            return torch.cat(
                (torch.cat(((p + s) + (v - t), r + t), -1), torch.cat((k + s, (p + r) + (u - k)), -1)),
                -2,
            )
    else:

        def product(a, b):
            return a @ b

    prob = (product(q, k.transpose(-1, -2)) * 0.125).softmax(-1)
    return product(prob, v).transpose(1, 2).reshape(len(z), 1024, 768)


def coefficients(layer):
    u = layer.self_attn
    mats = [u.q_proj, u.k_proj, u.v_proj]
    return (
        (torch.cat([m.weight for m in mats]), torch.cat([m.bias for m in mats])),
        (u.out_proj.weight, u.out_proj.bias),
        (layer.mlp.fc1.weight, layer.mlp.fc1.bias),
        (layer.mlp.fc2.weight, layer.mlp.fc2.bias),
    )


def block64(layer, h, co, method="dense"):
    originally = h.shape
    h = h.view(-1, 768).double()
    (w, a), (o, b), (u, c), (v, d) = [(x.double(), z.double()) for x, z in co]

    def norm(layer, x):
        return F.layer_norm(x, (768,), layer.weight.double(), layer.bias.double(), layer.eps)

    def dot(x, m):
        if method == "seven":
            return strassen(x, rights(m, x.dtype), x.dtype)
        return x @ m.T

    x = norm(layer.layer_norm1, h)
    if method == "shift":
        # Remove the two biases invisible to row-normalized attention, transfer the value part to O.
        b = b + o @ a[1536:]
        a[768:] = 0
    y = head((dot(x, w) + a).view(len(h) // 1024, 1024, 2304), method)
    r = h + (dot(y.reshape(-1, 768), o) + b)
    z = norm(layer.layer_norm2, r)
    return (r + (dot(gelu(dot(z, u) + c), v) + d)).view(originally)


def execute(layer, h, co, plan):
    (w, a), (o, b), (u, c), (v, d) = co
    fp16 = not plan.endswith("bf")

    def mm(x, r):
        return project(x, r, fp16) if plan.startswith(("all", "linear")) else x @ r.T

    x = layer.layer_norm1(h)
    z = mm(x, w) + a
    y = stream(z, 3, fp16) if plan.startswith(("all", "stream")) else canonical(z)
    r = h + (mm(y, o) + b)
    q = F.gelu(mm(layer.layer_norm2(r), u) + c, approximate="tanh")
    return r + (mm(q, v) + d)


def screen(layer, h, co):
    x = layer.layer_norm1(h)
    (w, a), (o, b), (u, c), (v, d) = co
    z = x @ w.T + a
    y = canonical(z)
    t = layer.layer_norm2(h + (y @ o.T + b))
    g = F.gelu(t @ u.T + c, approximate="tanh")
    rows = {}

    def record(key, op, ref=None):
        meta = {}
        try:
            val = op(meta)
            meta["ms"] = measure(lambda: op(None))
            if ref is not None:
                meta["different"] = int((val.view(torch.int16) != ref.view(torch.int16)).sum())
                meta["finite"] = bool(val.isfinite().all())
            print(
                key,
                round(statistics.median(meta["ms"]), 4),
                meta.get("spills"),
                meta.get("different"),
                flush=True,
            )
        except Exception as err:
            meta["error"] = str(err)[:750]
            print(key, type(err).__name__, str(err)[:160], flush=True)
        rows[key] = meta

    record("sdpa", lambda m: canonical(z))
    for mode in (0, 1, 2, 3):
        for cfg in (
            [
                (32, 32, 4, 2),
                (64, 32, 4, 2),
                (32, 64, 4, 2),
                (64, 64, 8, 2),
                (16, 32, 4, 2),
                (32, 16, 4, 2),
                (32, 32, 8, 2),
            ]
            if mode == 3
            else [(32, 32, 4, 2)]
        ):
            record(f"stream_{mode}_{cfg}", lambda m: stream(z, mode, True, cfg, m), y)
    for tag, left, r in [("qkv", x, w), ("output", y, o), ("up", t, u), ("down", g, v)]:
        ref = left @ r.T
        record(tag, lambda m: left @ r.T)
        for cfg in [(32, 64, 32, 4, 2), (64, 64, 32, 8, 2), (32, 32, 32, 4, 3)]:
            record(f"{tag}_{cfg}", lambda m: project(left, r, True, cfg, m), ref)
    return rows


@torch.no_grad()
def main():
    b = int(sys.argv[1])
    path = Path(sys.argv[2])
    net = build()
    model = vision(net)
    emb = model.embeddings
    data = bench.inputs(net, b, 23)
    raw = dict(batch=b, inputs=bench.digest(data.items()), layers={})
    pix = data[next(iter(net.config.image_features))]
    w = F.pad(emb.patch_embedding.weight.permute(0, 2, 3, 1), (0, 5)).reshape(768, 2048).contiguous()
    h = pull(pix, 2) @ w.T + emb.patch_embedding.bias + emb.position_embedding.weight
    for i, layer in enumerate(model.encoder.layers):
        coeff = coefficients(layer)
        if i == 0:
            raw["screen"] = screen(layer, h, coeff)
            path.write_text(json.dumps(raw, indent=2) + "\n")
            h = h[:1].clone()
        target = block64(layer, h, coeff)
        row = {}
        for method in ("shift", "seven"):
            diff = block64(layer, h, coeff, method) - target
            row[method] = float(diff.abs().max())
            assert row[method] < 2e-8
        ref = execute(layer, h, coeff, "dense")
        for method in ("dense", "linear", "stream", "all", "all_bf"):
            val = execute(layer, h, coeff, method)
            err = val.double() - target
            row[method] = dict(
                different=int((ref.view(torch.int16) != val.view(torch.int16)).sum()),
                rel=float(err.norm() / target.norm()),
                maximum=float(err.abs().max()),
            )
        raw["layers"][i] = row
        h = ref
        print(i, row["seven"], row["all"], flush=True)
        path.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
