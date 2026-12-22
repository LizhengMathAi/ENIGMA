"""Strict · 1536² 12,101 · compiled rewrite. Run in an isolated CUDA process."""

import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cli import prepare, save, LIB, CACHE

a = prepare(__file__, "dino")
sys.path[:0] = [str(LIB / "dinov2/p3-pairs-20261221"), str(LIB / "dinov2/p3-20261221")]
import torch, time
from body import setup, model, backbone
from official import head, runner, images, step
from trial import digest, digest_model, audit

torch._dynamo.config.recompile_limit = 48
side = 1536


def trajectory(r):
    setup(True)
    enc = model(a.init == "official")
    net = head(False)
    from replacement import install

    install(net, enc, "quad_native")
    start = 1499 if r else 0
    info = dict(
        arm="quad_native", round=r, initial=digest_model(net), frozen=digest_model(enc), updates=[]
    )
    snapshot = {k: t.clone() for k, t in net.state_dict().items()}
    warm = runner(net, start)
    step(warm, images(side, 10 * r))
    torch.cuda.synchronize()
    del warm
    net.load_state_dict(snapshot)
    del snapshot
    run = runner(net, start)
    initial_weights = torch.cat([p.detach().flatten().double() for p in net.parameters()])
    torch.manual_seed(6612 + r)
    for j in range(2):
        idx = 10 * r + j + 1
        batch = images(side, idx)
        inputs = [digest(x) for x in batch["img"]] + [digest(batch["gt_semantic_seg"])]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter_ns()
        logs = step(run, batch)
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - t) * 1.0e-6
        info["updates"].append(
            dict(
                index=idx,
                inputs=inputs,
                ms=ms,
                allocated=torch.cuda.max_memory_allocated(),
                logs=logs,
                state=audit(run),
            )
        )
        del batch
    assert digest_model(enc) == info["frozen"]
    return info


results = []
for r in range(1, 1 + (1 if a.quick else 2)):
    results.append(trajectory(r))
    save(a.out / "result.json", results)
    import gc

    gc.collect()
    torch.cuda.empty_cache()
