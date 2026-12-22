"""Smol · B4 12 views · compiled rewrite. Run in an isolated CUDA process."""

import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cli import prepare, save, LIB, CACHE

a = prepare(__file__, "smol")
from types import SimpleNamespace
import torch, gc

source = "pretrained" if a.init == "official" else "init"
torch.use_deterministic_algorithms(True)
torch.utils.deterministic.fill_uninitialized_memory = False
torch.set_float32_matmul_precision("highest")
results = dict(source=source, batch=4, rounds=[])
sys.path.insert(0, str(LIB / "smolvla/p2-20261221"))
from run import build, inputs, digest, audit, step, time, resource, dataclasses, DEFAULT

args = SimpleNamespace(source=source, manifest=DEFAULT, batch=4, compile=True)


def trial(args, mode, record):
    net = build(args.source, args.manifest)
    backs = net.model.vlm_with_expert
    from rewrites import install

    install(net, "grid+ordered+replay")
    enc = backs.get_vlm_model().vision_model.encoder
    enc.forward = torch.compile(enc.forward, fullgraph=True, dynamic=False, backend="inductor")
    batches = [inputs(net, args.batch, i) for i in range(2)]
    preset = net.config.get_optimizer_preset()
    schedule = net.config.get_scheduler_preset()
    out = dict(
        mode=mode,
        model_size=sum(p.numel() for p in net.parameters()),
        trainable_size=sum(p.numel() for p in net.parameters() if p.requires_grad),
        parameter_count=sum(1 for _ in net.parameters()),
        attention=backs.get_vlm_model().vision_model.config._attn_implementation,
        preset=dataclasses.asdict(preset),
        schedule=dataclasses.asdict(schedule),
        input_hashes=[digest(b.items()) for b in batches],
        initial=digest(net.state_dict().items()),
        checks=[],
        timings_ms=[],
        peak_allocated=[],
        peak_reserved=[],
    )
    print("built", mode, out["model_size"], out["trainable_size"], flush=True)
    # Separate immutable CPU copy of the trainable start. No initial tensors in the timed peak.
    original = [(p, p.detach().cpu()) for p in net.parameters() if p.requires_grad]
    frozen = digest((k, v) for k, v in net.named_parameters() if not v.requires_grad)
    for stage in ("warmup", "audit", "time0", "time1"):
        if stage == "audit" and not record:
            continue
        with torch.no_grad():
            for p, value in original:
                p.copy_(value)
        opt = preset.build(net.get_optim_params())
        sched = schedule.build(opt, 100000)
        torch.manual_seed(20261221)
        for i, b in enumerate(batches):
            lr = opt.param_groups[0]["lr"]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter_ns()
            stats, norm = step(net, b, opt, sched)
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - t0) / 1e6
            if stage == "audit":
                snap = audit(net, opt, sched)
                assert snap["frozen"] == frozen
                out["checks"].append(dict(stats=stats, norm=norm.item(), lr=lr, **snap))
            if stage.startswith("time"):
                out["timings_ms"].append(ms)
                out["peak_allocated"].append(torch.cuda.max_memory_allocated())
                out["peak_reserved"].append(torch.cuda.max_memory_reserved())
            print(stage, i, round(ms, 3), stats["loss"], norm.item(), lr, flush=True)
        del sched, opt
    out["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out


for r in range(1 if a.quick else 2):
    results["rounds"].append(trial(args, "grid+ordered+replay", r == 0))
    save(a.out / "result.json", results)
    gc.collect()
    torch.cuda.empty_cache()
