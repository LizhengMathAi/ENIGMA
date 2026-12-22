"""Unique inputs for every stage, two consecutive updates from isolated initial states."""

import argparse
import copy
import gc
import hashlib
import json
import os
import resource
import statistics
from pathlib import Path

import torch
from rewrite import bench, configure, install_training


def pair(net, b, r, stage):
    for i in range(2):
        index = 8 * r + 2 * stage + i
        batch = bench.inputs(net, b, index)
        if i and "pad.time.action" not in batch:
            batch["pad.time.action"] = (
                torch.arange(50)[None, :] >= (47 - torch.arange(b)[:, None] % 11)
            ).cuda()
        yield index, batch


def trial(proto, b, r, mode, hashes, images, certify):
    print("start", mode, r, flush=True)
    net = copy.deepcopy(proto).cuda().train()
    if mode in ("fresh", "replay"):
        install_training(net, replay=mode == "replay")
    else:
        configure(net, mode)
    named = dict(proto.named_parameters())
    frozen = bench.digest((k, v) for k, v in net.named_parameters() if not v.requires_grad)
    info = dict(
        mode=mode,
        round=r,
        initial=bench.digest(net.state_dict().items()),
        checks=[],
        timing=[],
        visual=[],
    )
    joint = net.model.vlm_with_expert
    original = joint.embed_image
    events = []

    def marked(x):
        a, c = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        y = original(x)
        c.record()
        events.append((a, c, y))
        return y

    for stage in range(4):
        with torch.no_grad():
            for k, v in net.named_parameters():
                if v.requires_grad:
                    v.copy_(named[k])
        opt = net.config.get_optimizer_preset().build(net.get_optim_params())
        sch = net.config.get_scheduler_preset().build(opt, 100000)
        joint.embed_image = marked if stage == 1 else original
        for idx, batch in pair(proto, b, r, stage):
            if certify:
                pixels = []
                for k in proto.config.image_features:
                    host = batch[k].cpu().numpy()
                    pixels.extend(hashlib.sha256(a).hexdigest() for a in host)
                    del host
                if idx not in images:
                    assert len(set(pixels)) == 3 * b
                    assert set(pixels).isdisjoint(p for vs in images.values() for p in vs)
                    images[idx] = pixels
                assert images[idx] == pixels
            if stage == 1 or certify:
                h = bench.digest(batch.items())
                assert hashes.setdefault(idx, h) == h
            if idx % 2 == 0:
                torch.manual_seed(20261221 + idx)
            lr = opt.param_groups[0]["lr"]
            torch.cuda.reset_peak_memory_stats()
            t = bench.sync()
            stats, norm = bench.step(net, batch, opt, sch)
            ms = (bench.sync() - t) * 1e-6
            if stage >= 2:
                info["timing"].append(
                    dict(
                        index=idx,
                        ms=ms,
                        allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.max_memory_reserved(),
                        stats=stats,
                        norm=norm.item(),
                        lr=lr,
                    )
                )
            if stage == 1:
                assert len(events) == 3
                info["visual"].append([a.elapsed_time(c) for a, c, y in events])
                camera = bench.digest((str(i), y) for i, (_, _, y) in enumerate(events))
                events.clear()
            if stage == 1 or (certify and stage >= 2):
                snap = bench.audit(net, opt, sch)
                assert snap["frozen"] == frozen and snap["num_states"] == 155
                info["checks"].append(
                    dict(
                        index=idx,
                        camera=camera if stage == 1 else None,
                        stats=stats,
                        norm=norm.item(),
                        lr=lr,
                        **snap,
                    )
                )
            print(stage, idx, round(ms, 3), stats["loss"], norm.item(), flush=True)
            del batch
        del opt, sch
    info["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return info


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--batch", type=int, required=True)
    cli.add_argument("--source", choices=["init", "pretrained"], default="init")
    cli.add_argument("--modes", nargs="+", required=True)
    cli.add_argument("--repeat", type=int, default=1)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--certify", action="store_true")
    args = cli.parse_args()
    assert not args.out.exists()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.set_float32_matmul_precision("highest")
    proto = bench.build(args.source, bench.DEFAULT).cpu()
    result = dict(
        source=args.source,
        batch=args.batch,
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        hardware=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        inputs={},
        images={},
        certify=args.certify,
        rounds=[],
        medians_ms={},
        compile_region="vision encoder, inductor static fullgraph",
    )
    for r in range(args.repeat):
        rows = []
        for mode in args.modes[:: 1 if r % 2 == 0 else -1]:
            rec = trial(proto, args.batch, r, mode, result["inputs"], result["images"], args.certify)
            rows.append(rec)
            result["rounds"].append(rec)
            assert rec["initial"] == result["rounds"][0]["initial"]
            result["medians_ms"][mode] = statistics.median(
                t["ms"] for row in result["rounds"] if row["mode"] == mode for t in row["timing"]
            )
            ref = next((row for row in rows if row["mode"] == args.modes[0]), None)
            if ref:
                for row in rows:
                    row["diff"] = [
                        [k for k in a if a[k] != b[k]]
                        for a, b in zip(ref["checks"], row["checks"], strict=True)
                    ]
                    row["timing_diff"] = [
                        [k for k in ("index", "stats", "norm", "lr") if a[k] != b[k]]
                        for a, b in zip(ref["timing"], row["timing"], strict=True)
                    ]
            print("summary", mode, rec.get("diff"), result["medians_ms"], flush=True)
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
