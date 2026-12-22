"""Compare the saved outputs from three independent processes. Never launch another mode."""

from pathlib import Path
import hashlib
import json
import math
import statistics
import argparse

ARMS = dict(E="baseline_eager", C="baseline_compiled", R="compiled_rewrite")


def digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    meta = json.loads((path / "invocation.json").read_text())
    data = json.loads((path / "result.json").read_text())
    family = meta["case"].split("-")[0]
    loss = []
    initial = inputs = weights = state = None
    if family == "dit":
        times = [r["ms"] for r in data["groups"]]
        peak = data["peak"]
        initial, weights = data["initial"], data["weights"]
        state = (data["m"], data["v"])
        loss = [data["groups"][-1]["loss"]]
    elif family == "qwen3":
        assert not data.get("oom") and len(data["steps"]) == 2
        initial, inputs = data["initial"], [r["ids"] for r in data["steps"]]
        weights, state = data["state"]["weights"], data["state"]
        times = [r["seconds"] * 1000 for r in data["steps"]]
        peak = max(r["allocated"][0] for r in data["steps"])
        loss = [sum(r["losses"]) for r in data["steps"]]
    elif family == "dinov2":
        rows = [u for trial in data for u in trial["updates"]]
        initial = [(d["initial"], d["frozen"]) for d in data]
        inputs = [r["inputs"] for r in rows]
        weights = [r["state"]["weights"] for r in rows]
        state = [r["state"] for r in rows]
        times = [r["ms"] for r in rows]
        peak = max(r["allocated"] for r in rows)
        loss = [r["logs"]["loss"] for r in rows]
    elif family == "sam3":
        assert data["ok"] and len(data["rows"]) == 7
        rows = data["rows"]
        if "initial" in data:
            initial = data["initial"]["weights"]
            inputs = [r["input"] for r in rows]
            weights = [r["audit"]["weights"] for r in rows]
            state = [r["audit"] for r in rows]
        times = [r["ms"] for r in rows[2:]]
        peak = max(r["allocated"] for r in rows[2:])
        loss = [r["loss"] for r in rows]
    elif family == "smolvla":
        rows = data["rounds"]
        initial = rows[0]["initial"]
        checks = rows[0]["checks"]
        weights = [x["trainable"] for x in checks]
        state = [(x["optimizer"], x["scheduler"]) for x in checks]
        loss = [x["stats"]["loss"] for x in checks]
        if "timings_ms" in rows[0]:
            inputs = rows[0]["input_hashes"]
            times = [v for r in rows for v in r["timings_ms"]]
            peak = max(v for r in rows for v in r["peak_allocated"])
        else:
            inputs = data["inputs"]
            timed = [s for r in rows for s in r["timing"]]
            times = [r["ms"] for r in timed]
            peak = max(r["allocated"] if "allocated" in r else r["peak"] for r in timed)
    else:
        if "oom" in data:
            raise ValueError("OOM. Timing comparisons require three completed runs.")
        if "pairs" in data:
            rows = [x for g in data["pairs"] for x in g]
        else:
            rows = data["runs"][0]["steps"]
        times = [x["ms"] if "ms" in x else x["seconds"] * 1000 for x in rows]
        peak = max(x["peak"] for x in rows)
        inputs = [x["sigma"] for x in rows]
        if "audit" in rows[-1]:
            state = rows[-1]["audit"]
            weights = state["W"]
        loss = [x["loss"] for x in rows]
    assert loss and all(math.isfinite(x) for x in loss) and all(x > 0 for x in times)
    fields = dict(initial=initial, inputs=inputs, weights=weights, state=state)
    return dict(
        **meta,
        ms=statistics.median(times),
        peak_GiB=peak / 2**30,
        loss=loss,
        **{k: digest(v) for k, v in fields.items() if v is not None},
    )


def compare(paths):
    rows = {arm: read(path) for arm, path in paths.items()}
    for k, v in rows.items():
        if v["source"] != ARMS[k] + ".py":
            raise ValueError(f"Unexpected source for {k}")
    for key in ["case", "init", "quick", "initial", "inputs"]:
        if len({r.get(key) for r in rows.values()}) != 1:
            raise ValueError(f"Unmatched {key}")
    compared = {}
    for arm in "ER":
        if arm not in rows or "C" not in rows:
            continue
        a, b = rows[arm], rows["C"]
        compared[arm + "_vs_C"] = dict(
            max_abs_loss_difference=max(
                abs(x - y) for x, y in zip(a["loss"], b["loss"], strict=True)
            ),
            **{
                k + "_digest_equal": a[k] == b[k] for k in ["weights", "state"] if k in a and k in b
            },
        )
    return dict(runs=rows, checks=compared)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ARMS:
        p.add_argument("--" + k, required=True, type=Path)
    print(json.dumps(compare(vars(p.parse_args())), indent=2, allow_nan=False))
