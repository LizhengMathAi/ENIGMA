import sys
import json
from pathlib import Path
from statistics import median
import torch
from archive import full, expand, CFG
from stream import live
import triton


def time_ms(fn, n=5):
    fn()
    t = [torch.cuda.Event(enable_timing=True) for i in range(n + 1)]
    t[0].record()
    for z in t[1:]:
        fn()
        z.record()
    t[-1].synchronize()
    return [s.elapsed_time(e) for s, e in zip(t, t[1:])]


def record(fn, ref, row, n=5):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    free = torch.cuda.memory_allocated()
    y = fn()
    row["allocated"] = torch.cuda.max_memory_allocated() - free
    row["diff"] = sum(
        (a.view(torch.int16) != b.view(torch.int16)).sum().item()
        for a, b in zip(y.split(8192), ref.split(8192), strict=True)
    )
    row["ms"] = time_ms(fn, n)
    print(
        row["name"], median(row["ms"]), row["diff"], row.get("registers"), row.get("spills"), flush=True
    )


@torch.no_grad()
def run(b, dst):
    (x, u, a, v, c), raw = full(b)

    def history():
        return expand(x, u, a, CFG) @ v.T

    ref = history()
    vt = v.T.contiguous()
    raw["runs"] = []
    for cfg in (
        None,
        (16, 32, 32, 4, 2, False),
        (32, 32, 32, 8, 3, False),
        (32, 32, 32, 8, 3, True),
        (32, 64, 32, 8, 3, False),
        (32, 64, 64, 8, 2, True),
        (64, 32, 32, 16, 2, True),
        (32, 32, 64, 4, 2, True),
    ):
        row = dict(name=str(cfg) if cfg else "history")

        def fn():
            return live(x, u, a, vt if cfg[-1] else v, cfg, row if "mma" not in row else None)

        try:
            record(fn if cfg else history, ref, row)
        except triton.runtime.errors.OutOfResources as e:
            row["error"] = str(e)
            print(e, flush=True)
        raw["runs"].append(row)
        dst.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]), Path(sys.argv[2]))
