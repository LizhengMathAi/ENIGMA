"""One diagnostic step with device gaps and CPU stalls. Never compare these latencies."""

import torch
from collections import defaultdict


def install(tr):
    original = tr._run_step
    n = 0
    tr.saved = []

    def step(*args, **kw):
        nonlocal n
        n += 1
        if n != 6:
            return original(*args, **kw)
        with torch.autograd.profiler.profile(
            use_device="cuda", use_kineto=True, record_shapes=True
        ) as p:
            r = original(*args, **kw)
            torch.cuda.synchronize()
        buckets = defaultdict(float)
        gaps = defaultdict(float)
        prev = 0
        for k in sorted(p.function_events, key=lambda t: t.time_range.start):
            if k.device_type == torch.autograd.DeviceType.CUDA:
                gaps[int(k.time_range.start // 10000)] += max(0, k.time_range.start - prev)
                prev = max(prev, k.time_range.end)
            elif k.self_device_time_total > 0:
                buckets[k.name[:72] + " " + str(k.input_shapes[:2])[:66]] += k.self_device_time_total

        def stalls(k):
            out = [k.time_range.start, k.time_range.elapsed_us()]
            while k is not None and len(out) < 7:
                out.append(k.name[:66])
                k = k.cpu_parent
            return out

        sync = [
            stalls(k)
            for k in p.function_events
            if k.name.startswith("cuda") and k.time_range.elapsed_us() > 200
        ]
        tr.saved.append(
            dict(sync=sync, us=sorted(buckets.items(), key=lambda x: -x[1])[:70], gaps=gaps)
        )
        return r

    tr._run_step = step
