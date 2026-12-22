"""Paired isolated updates. No cached image features in complete trials."""

import torch
import hashlib
import os
import sys
import json
import time
import gc
import resource
from pathlib import Path
from statistics import median
from body import model, setup, backbone
from training import install_training, attach_head
from official import head, runner, images, step

STAGES = {
    "history_init": (["det", "joint", "cover", "last", "fuse", "three_only", "three"], 1, 2),
    "centering": (["native", "det", "offset", "center"], 2, 2),
    "partition": (["det", "joint", "grouped", "bounded"], 2, 2),
    "mix_init": (["det", "three", "four", "offset", "center", "correct"], 1, 2),
    "mix": (["det", "three", "four", "offset", "center", "correct"], 1, 2),
    "speed": (["native", "det", "joint", "four", "three"], 2, 2),
    "heads": (["det", "joint", "all_pixels", "native"], 1, 3),
    "screen": (["det", "last", "fuse", "joint"], 1, 2),
    "final": (["native", "det", "joint"], 2, 2),
    "weights": (["det", "joint"], 1, 2),
    "eager": (["native", "det", "joint"], 1, 2),
    "cross": (["det", "last", "fuse", "joint", "cover", "three_only", "three"], 1, 2),
    "stream_init": (["det", "joint", "split", "forest3", "forest4"], 1, 2),
    "control": (["det", "sliced", "joint", "cover"], 1, 2),
    "trees": (["native", "det", "joint", "forest3", "forest4", "correct"], 2, 2),
}


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def digest_model(m):
    return hashlib.sha256(
        json.dumps([(k, digest(v)) for k, v in m.state_dict().items()]).encode()
    ).hexdigest()


def audit(run):
    state = run.optimizer.state_dict()
    assert len(state["state"]) == 4 and all(p.grad is None for p in run.model.parameters())
    return dict(
        weights={k: digest(v) for k, v in run.model.named_parameters()},
        buffers={k: digest(v) for k, v in run.model.named_buffers()},
        moments=[{k: digest(x) for k, x in s.items()} for s in state["state"].values()],
        groups=state["param_groups"],
        iteration=run.iter,
        base_lr=run.scheduler.base_lr,
        regular_lr=run.scheduler.regular_lr,
        rng=[digest(torch.get_rng_state()), digest(torch.cuda.get_rng_state())],
    )


def configure(net, enc, arm, compiled, side=None):
    if enc is None:
        net.backbone.forward = lambda x: (x,) * 4
        if arm in ("joint", "all_pixels"):
            attach_head(net.decode_head, 8 if arm == "joint" else 999)
    elif arm in ("three", "four", "offset", "center", "correct", "three_only", "forest3", "forest4"):
        from precision_mix import install

        install(net, enc, arm.removesuffix("_only"), combine=not arm.endswith("_only"))
    elif arm == "split":
        install_training(net, enc, compiled=compiled)
        fn = net.backbone.forward

        def split(x):
            left = fn(x[:1])[0]
            right = fn(x[1:].contiguous())[0]
            return (torch.cat([left, right], dim=0),)

        net.backbone.forward = split
    elif arm.startswith("aot_"):
        from lowered import install

        install(net, enc)
    elif arm == "sliced":
        from sliced import install

        install(net, enc)
    elif arm in ("grouped", "bounded"):
        from grouped import install_grouped

        install_grouped(net, enc, side, bounded=arm == "bounded")
    elif arm == "cover":
        from window import attach

        if side > 512:
            attach(enc, {1024: 5632, 1536: 6144, 2048: 21760}[side])
        install_training(net, enc)
    elif arm == "joint":
        install_training(net, enc, compiled=compiled)
    else:
        if arm == "last":
            net.decode_head.in_index = [0]
        if arm == "fuse":
            attach_head(net.decode_head, 8)
        net.backbone.forward = backbone(enc, "last" if arm == "last" else "all", compiled)


def make_batch(side, index, partial):
    batch = images(side, index)
    if partial:
        generator = torch.Generator(device="cuda").manual_seed(1921 + index)
        n = (side + 13) // 14
        batch["img"] = torch.randn(2, 768, n, n, generator=generator, device="cuda")
    return batch


def run_arm(side, stage, arm, r, steps):
    partial = stage == "heads"
    setup(arm not in ("native", "aot_native"))
    enc = (
        None
        if partial
        else model(
            stage
            not in (
                "screen",
                "mix_init",
                "stream_init",
                "control",
                "large_init",
                "lower_init",
                "history_init",
            )
        )
    )
    published = stage in ("heads", "weights", "history_init")
    net = head(published)
    configure(net, enc, arm, stage != "eager", side)
    initial = digest_model(net)
    frozen = None if partial else digest_model(enc)
    info = dict(arm=arm, round=r, initial=initial, frozen=frozen, updates=[])
    start = 0 if not r else 1499
    # Warm up on an isolated training state. Restore buffers and optimizer afterwards.
    snapshot = {k: t.clone() for k, t in net.state_dict().items()}
    warm = runner(net, start)
    first = 10 * r + (22 if published else 0)
    batch = make_batch(side, first, partial)
    step(warm, batch)
    torch.cuda.synchronize()
    del warm, batch
    net.load_state_dict(snapshot)
    del snapshot
    run = runner(net, start)
    if stage == "history_init":
        from body import CACHE

        opt = torch.load(CACHE / "linear.pth", map_location="cpu", weights_only=True)["optimizer"]
        # This is a checkpoint-state stress test with a synthetic scheduler position.
        run.optimizer.load_state_dict(opt)
        run.iter = 1499
        info["initial_optimizer"] = audit(run)
        del opt
    torch.manual_seed(6612 + r)
    for j in range(steps):
        idx = first + 1 + j
        batch = make_batch(side, idx, partial)
        key = [digest(a) for a in batch["img"]] + [digest(batch["gt_semantic_seg"])]
        valid = int((batch["gt_semantic_seg"] != 255).sum())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter_ns()
        values = step(run, batch)
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - begin) * 1.0e-6
        info["updates"].append(
            dict(
                index=idx,
                inputs=key,
                valid=valid,
                ms=ms,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                logs=values,
                state=audit(run),
            )
        )
        print(arm, r, idx, round(ms, 3), values, flush=True)
        del batch
    info["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if enc is not None:
        assert frozen == digest_model(enc)
    return info


def main(side, path, stage):
    arms, reps, steps = STAGES[stage]
    data = dict(
        stage=stage,
        side=side,
        batch=2,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        source={
            "heads": "synthetic_features",
            "screen": "init",
            "mix_init": "init",
            "stream_init": "init",
            "control": "init",
            "history_init": "init",
        }.get(stage, "pretrained"),
        compiled=stage not in ("eager", "heads"),
        published_head=stage in ("weights", "heads", "history_init"),
        runs=[],
    )
    for r in range(reps):
        for arm in arms[:: 1 if not r else -1]:
            print("start", stage, arm, r, flush=True)
            row = run_arm(side, stage, arm, r, steps)
            data["runs"].append(row)
            d = [z for z in data["runs"] if z["round"] == r and z["arm"] == "det"]
            if d:
                for a in data["runs"]:
                    if a["round"] != r:
                        continue
                    assert all(a[k] == d[0][k] for k in ("initial", "frozen"))
                    a["diff"] = []
                    for x, y in zip(a["updates"], d[0]["updates"], strict=True):
                        assert all(x[k] == y[k] for k in ("inputs", "valid", "index"))
                        a["diff"].append(
                            [k for k in x["state"] if x["state"][k] != y["state"][k]]
                            + [k for k in x["logs"] if x["logs"][k] != y["logs"][k]]
                        )
            data["medians"] = {
                a: median(u["ms"] for e in data["runs"] if e["arm"] == a for u in e["updates"])
                for a in dict.fromkeys(e["arm"] for e in data["runs"])
            }
            print("summary", data["medians"], row.get("diff"), flush=True)
            path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
