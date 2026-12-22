"""Compare isolated two-update trajectories on the same card."""

import argparse
import copy
import gc
import json
import os
import resource
import statistics
import time
from pathlib import Path
import torch

from partition import specialize
from rewrites import install, fixed_grid
from run import build, inputs, step, digest, audit
from restore import DEFAULT
from pixels import prepare
from reuse import StoredRows


def configure(net, mode, compiled):
    joint = net.model.vlm_with_expert
    if mode == "history":
        install(net, "grid+ordered+replay")
    elif mode == "ref":
        pass
    else:
        opts = set(mode.split("+"))
        if "pixels" in opts:
            prepare(net, 0)
        if "linear" in opts:
            prepare(net, 4)
        if "grid" in opts:
            fixed_grid(joint)
        joint._compact = "wide" if "wide" in opts else "compact" in opts
        if "merge" in opts:
            from vision import merge

            merge(joint.get_vlm_model().vision_model.encoder)
        if "split" in opts:
            specialize(joint, replay="replay" in opts)
        else:
            install(net, "ordered+replay" if "replay" in opts else "ordered")
    if compiled:
        enc = joint.get_vlm_model().vision_model.encoder
        enc.forward = torch.compile(enc.forward, backend="inductor", fullgraph=True, dynamic=False)
    if "reuse" in mode:
        bank = StoredRows(net)
        bank.enable()
        return bank


def sync():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


def trial(args, proto, batches, mode, record):
    net = copy.deepcopy(proto).cuda().train()
    bank = configure(net, mode, args.compile)
    info = dict(
        mode=mode,
        initial=digest(net.state_dict().items()),
        checks=[],
        elapsed=[],
        allocated=[],
        reserved=[],
        fill_ms=[],
        fill_allocated=[],
        fill_reserved=[],
        guard=None,
    )
    named = dict(proto.named_parameters())
    preset = net.config.get_optimizer_preset()
    schedule = net.config.get_scheduler_preset()
    frozen = digest((k, v) for k, v in net.named_parameters() if not v.requires_grad)
    print("start", mode, flush=True)
    for stage in ["warm", "audit", "measure1", "measure2"]:
        if stage == "audit" and not record:
            continue
        with torch.no_grad():
            for k, v in net.named_parameters():
                if v.requires_grad:
                    v.copy_(named[k])
        opt = preset.build(net.get_optim_params())
        sch = schedule.build(opt, 100000)
        torch.manual_seed(20261221)
        if bank:
            bank.entries.clear()
            bank.joint._precomputed = None
        for i, batch in enumerate(batches):
            data = batch
            if bank:
                # Prepare on the reverse sample order and consume in ordinary order.
                # Every entry is rebuilt in this stage, independently of warmup.
                torch.cuda.reset_peak_memory_stats()
                t = sync()
                idx = torch.arange(args.batch - 1, -1, -1, device="cuda")
                shifted = {k: v.index_select(0, idx) for k, v in bank.fields(batch).items()}
                size = bank.store(i, shifted)
                del shifted
                fill = (sync() - t) * 1e-6
                if stage.startswith("measure"):
                    info["fill_ms"].append(fill)
                    info["fill_allocated"].append(torch.cuda.max_memory_allocated())
                    info["fill_reserved"].append(torch.cuda.max_memory_reserved())
                    info["entry_bytes"] = size
                data = dict(batch, _p2=(i, idx))
                if stage == "audit" and i == 0:
                    invalid = dict(data)
                    key = next(iter(net.config.image_features))
                    invalid[key] = data[key].clone()
                    invalid[key][0, 0, 0, 0] += 0.01
                    try:
                        bank.lookup(invalid)
                    except ValueError as ex:
                        info["guard"] = str(ex)
                    else:
                        raise AssertionError("stale image was accepted")
            lr = opt.param_groups[0]["lr"]
            torch.cuda.reset_peak_memory_stats()
            t = sync()
            stats, norm = step(net, data, opt, sch)
            ms = (sync() - t) * 1e-6
            if stage.startswith("measure"):
                info["elapsed"].append(ms)
                info["allocated"].append(torch.cuda.max_memory_allocated())
                info["reserved"].append(torch.cuda.max_memory_reserved())
            if stage == "audit":
                snap = audit(net, opt, sch)
                assert snap["frozen"] == frozen and snap["num_states"] == 155
                info["checks"].append(dict(stats=stats, norm=norm.item(), lr=lr, **snap))
            print(stage, i, round(ms, 3), stats["loss"], norm.item(), flush=True)
        del sch, opt
    info["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return info


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="init", choices=["init", "pretrained"])
    cli.add_argument("--batch", type=int, required=True)
    cli.add_argument("--compile", action="store_true")
    cli.add_argument("--repeat", type=int, default=1)
    cli.add_argument("--modes", nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, default=DEFAULT)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.set_float32_matmul_precision("highest")
    proto = build(args.source, args.manifest).cpu()
    batches = [inputs(proto, args.batch, i) for i in range(2)]
    hashes = [digest(b.items()) for b in batches]
    out = dict(
        source=args.source,
        batch=args.batch,
        inputs=hashes,
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        modes=args.modes,
        compile_region="vision encoder" if args.compile else None,
        rounds=[],
        validation={},
        medians_ms={},
    )
    for r in range(args.repeat):
        for mode in args.modes if r % 2 == 0 else list(reversed(args.modes)):
            rec = trial(args, proto, batches, mode, r == 0)
            assert [digest(b.items()) for b in batches] == hashes
            out["rounds"].append(rec)
            ref = out["rounds"][0]
            assert rec["initial"] == ref["initial"]
            if r == 0:
                diffs = [
                    [k for k, v in x.items() if v != y[k]]
                    for x, y in zip(ref["checks"], rec["checks"], strict=True)
                ]
                out["validation"][mode] = diffs
            out["medians_ms"][mode] = statistics.median(
                t for row in out["rounds"] if row["mode"] == mode for t in row["elapsed"]
            )
            print("summary", mode, out["validation"][mode], out["medians_ms"], flush=True)
            args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
            gc.collect()
            torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
