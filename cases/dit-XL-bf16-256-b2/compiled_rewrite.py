"""XL/2 · 256² BF16 B2 · compiled rewrite. Run in an isolated CUDA process."""

import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cli import prepare, save, LIB, CACHE

a = prepare(__file__, "dit", dit=True)
os.environ.update(
    DIT_MODEL="DiT-XL/2",
    DIT_BATCH="2",
    DIT_LATENT="32",
    DIT_PRECISION="bf16",
    NVIDIA_TF32_OVERRIDE="0",
)
sys.path.insert(0, str(LIB / "dit/xl-a6000-search-20261219-bf16"))
import xl
import torch
import statistics, time, hashlib
from unittest.mock import patch
import schedule, longsum

schedule.install(longsum)

if a.init == "official":
    a.checkpoint = xl.CACHE / "DiT-XL-2-256x256.pt"

if a.checkpoint:

    def initialize(seed):
        net = xl.make(seed)
        weights = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        net.dit.load_state_dict(weights.get("ema", weights.get("model", weights)), strict=True)
        return net

    xl.ref.model = initialize

with torch.cuda.stream(torch.cuda.Stream()):
    u = xl.Trial(a.out, ["cache4"])
    init = u.w.clone()
    samples = [xl.draw(2029, j) for j in range(7)]

    def update(sample):
        for dst, x in zip(u.inputs, sample, strict=True):
            dst.copy_(x)
        result = u.run("cache4")
        # All readers are queued on this stream. Release factors before the next step.
        u.owned.pop("cache4")
        return result

    def group():
        xl.reset(u, init)
        for x in samples[:4]:
            update(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for x in samples[4:]:
            _, loss = update(x)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1000 / 3
        peak = torch.cuda.max_memory_allocated()
        assert set(u.steps.tolist()) == {7.0} and torch.isfinite(loss)
        return dict(ms=ms, peak=peak, loss=loss.item())

    cold = group()
    rows = [group() for _ in range(1 if a.quick else 12)]

    # Read back only after timing. Check all weights and both moments.
    def digest(t):
        h = hashlib.sha256()
        for part in t.detach().split(2**22):
            assert torch.isfinite(part).all()
            h.update(part.cpu().numpy())
        return h.hexdigest()

    from signatures import tensors

    save(
        a.out / "result.json",
        dict(
            graph="cache4",
            parameters=u.num,
            setup=cold,
            groups=rows,
            inputs=[tensors(sample) for sample in samples],
            steps=u.steps.tolist(),
            ms=statistics.median(r["ms"] for r in rows),
            peak=max(r["peak"] for r in rows),
            initial=digest(init),
            weights=digest(u.w),
            m=digest(u.m),
            v=digest(u.v),
        ),
    )
