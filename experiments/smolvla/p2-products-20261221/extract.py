"""Capture only sampled rows at a real compiled producer, including cross-view positions."""

import sys
import os
import json
import resource
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2-vision-20261221"))
import rewrite
from rewrite import bench


def init():
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.set_float32_matmul_precision("highest")


@torch.no_grad()
def capture(b, source, idx=23, observe=None):
    init()
    net = bench.build(source, bench.DEFAULT)
    joint = net.model.vlm_with_expert
    vision = joint.get_vlm_model().vision_model
    layers = vision.encoder.layers
    rewrite.install_training(net, replay=False)
    data = bench.inputs(net, b, idx)
    rows = []
    original = rewrite.expand

    def save(x, w, bias, cfg):
        y = original(x, w, bias, cfg)
        if observe is not None:
            observe(layers[len(rows) % 12].mlp, x, y)
        rows.append(
            (x.reshape(-1, 768)[:: len(x) * 2].clone(), y.reshape(-1, 3072)[:: len(x) * 2].clone())
        )
        return y

    rewrite.expand = save
    try:
        for k in net.config.image_features:
            joint.embed_image(data[k])
    finally:
        rewrite.expand = original
    assert len(rows) == 36, len(rows)
    records = []
    for i, layer in enumerate(layers):
        x, y = (torch.cat([rows[j][c] for j in range(i, 36, 12)]) for c in (0, 1))
        a = layer.mlp.fc1
        z = layer.mlp.fc2
        records.append((x, a.weight, a.bias, y, z.weight, z.bias))
    return net, records, bench.digest(data.items())


def stat(w):
    i = w.abs().view(torch.int16).long().contiguous()
    max4 = w.ne(0).view(len(w), -1, 4).sum(-1) > 2
    unique = (i.sort(dim=1).values.diff(dim=1) != 0).sum().item() + len(i)
    return dict(
        shape=list(w.shape),
        zeros=int((w == 0).sum()),
        over_two_per_four=int(max4.sum()),
        distinct_magnitudes=unique,
        column_products=int((i.T.sort(dim=1).values.diff(dim=1) != 0).sum()) + w.shape[1],
        min=float(w.min()),
        max=float(w.max()),
    )


def report(b, path, source):
    net, recs, h = capture(b, source)
    out = dict(
        source=source, batch=b, inputs=h, device=os.environ.get("CUDA_VISIBLE_DEVICES"), layers={}
    )
    for i, (x, u, a, y, v, c) in enumerate(recs):
        z = (x @ u.T).float() + a.float()
        # A real even remainder can be shared only if these affine forms coincide up to sign.
        rows = torch.cat((u, a[:, None]), dim=1)
        signs = rows.gather(1, rows.abs().argmax(dim=1, keepdim=True)).sign()
        canonical = (rows * signs).contiguous().cpu().view(torch.int16).numpy()
        count = len({r.tobytes() for r in canonical})
        # Full row/column rank certificate mod 2 via odd determinant would not follow from SVD.
        sigma = [torch.linalg.svdvals(t.double()) for t in (u, v)]
        st = dict(
            weights=bench.digest(zip(["u", "a", "v", "c"], [u, a, v, c])),
            x=stat(x),
            u=stat(u),
            v=stat(v),
            y=stat(y),
            sample=bench.digest([("x", x), ("y", y)]),
            offsets=[int(torch.count_nonzero(t)) for t in (a, c)],
            unique_up_to_sign=count,
            smallest_sv=[float(s[-1]) for s in sigma],
            largest_sv=[float(s[0]) for s in sigma],
            positive_saturated=int((torch.tanh((z + z**3 * 0.044715) * 0.7978845608028654) == 1).sum()),
        )
        out["layers"][i] = st
        print(
            i,
            count,
            st["offsets"],
            st["smallest_sv"],
            st["y"]["zeros"],
            st["u"]["column_products"],
            st["v"]["column_products"],
            flush=True,
        )
    out["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    report(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
