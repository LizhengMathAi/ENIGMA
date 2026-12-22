"""Smol · B80 240 views · baseline eager. Run in an isolated CUDA process."""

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
results = dict(source=source, batch=80, rounds=[])
sys.path.insert(0, str(LIB / "smolvla/p2-vision-20261221"))
import trial as library
from extend import select

select(LIB / "smolvla/p2-vision-20261221/pretrained/large/tiles80.json", 80)
from trial import bench, pair, copy, hashlib, statistics, resource

torch.compile = lambda fn, **kwargs: fn


def trial(proto, b, r, mode, hashes, images, certify):
    print("start", mode, r, flush=True)
    net = copy.deepcopy(proto).cuda().train()
    library.configure(net, "ref")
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


proto = bench.build(source, bench.DEFAULT).cpu()
results.update(inputs={}, images={})
for r in range(1 if a.quick else 2):
    row = trial(proto, 80, r, "ref", results["inputs"], results["images"], True)
    results["rounds"].append(row)
    save(a.out / "result.json", results)
    gc.collect()
    torch.cuda.empty_cache()
