"""Compare isolated programs using the per-case measurement windows in matrix.csv."""

from pathlib import Path
import hashlib
import json
import math
import statistics
import argparse

ARMS = dict(E="baseline_eager", C="baseline_compiled", R="compiled_rewrite")


def digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timing(case, arm, records, quick=False):
    """One reducer shared by the released programs and the offline evidence replay."""
    family = case.split("-")[0]
    repeats = 1 if quick else 2
    rotations = 3 if case == "sam3-masks" and not quick else 1
    require(len(records) == rotations, f"{case}: expected {rotations} run(s) per arm")
    data = records[0]
    reduce = statistics.median
    if family == "sam3":
        require(all(d["ok"] and len(d["rows"]) == 7 for d in records), "Incomplete SAM 3 run")
        selected = [s for d in records for s in d["rows"][3:7]]
        times = [s["ms"] for s in selected]
        peaks = [s["allocated"] for s in selected]
        reduce = statistics.mean
        window = f"steps 4-7, {rotations} rotation(s)"
    elif family == "qwen3":
        require(len(data["steps"]) == 2, "Qwen3 needs both updates")
        final = data["steps"][1]
        times = [final["seconds"] * 1000]
        peaks = final["allocated"]
        window = "step 2"
    elif family == "wan":
        if case == "wan-49f-b2":
            require(
                len(data["pairs"]) == repeats and all(len(p) == 2 for p in data["pairs"]),
                "Incomplete Wan pairs",
            )
            steps = [s for pair in data["pairs"] for s in pair]
            times = [s["seconds"] for s in steps]
            peaks = [s["peak"] for s in steps]
            reduce = statistics.mean
            window = "all timed updates"
        elif case.startswith("wan-49f-"):
            steps = data["runs"][0]["steps"]
            require(len(steps) == 2, "Wan needs both updates")
            times = [1000 * steps[1]["seconds"]]
            peaks = [steps[1]["peak"]]
            window = "step 2"
        else:
            pairs = data["pairs"]
            require(
                len(pairs) == repeats and all(len(p) == 2 for p in pairs), "Incomplete Wan pairs"
            )
            times = [statistics.mean(s["ms"] for s in pair) for pair in pairs]
            peaks = [s["peak"] for pair in pairs for s in pair]
            window = "two-step means"
    elif family == "dit":
        groups = data["groups"]
        count = 12 if case == "dit-XL-bf16-256-b2" else 4 if arm == "E" else 8
        require(len(groups) == (1 if quick else count), "Incomplete DiT groups")
        times = [g["ms"] for g in groups]
        peaks = [g["peak"] for g in groups]
        window = "three-step means after four warmups"
    elif family == "dinov2":
        require(
            len(data) == repeats and all(len(d["updates"]) == 2 for d in data),
            "Incomplete DINOv2 trajectories",
        )
        steps = [s for d in data for s in d["updates"]]
        times = [s["ms"] for s in steps]
        peaks = [s["allocated"] for s in steps]
        window = "all timed updates"
    elif family == "smolvla":
        rounds = data["rounds"]
        require(len(rounds) == repeats, "Incomplete SmolVLA rounds")
        if "timings_ms" in rounds[0]:
            times = [t for d in rounds for t in d["timings_ms"]]
            peaks = [v for d in rounds for v in d["peak_allocated"]]
        else:
            steps = [s for d in rounds for s in d["timing"]]
            times = [s["ms"] for s in steps]
            peaks = [s["allocated"] for s in steps]
        require(len(times) == len(peaks) == 4 * repeats, "Incomplete SmolVLA timings")
        window = "all timed updates"
    else:
        raise ValueError(f"Unknown case {case}")
    require(
        times and peaks and all(math.isfinite(t) and t > 0 for t in [*times, *peaks]),
        "Invalid measurement",
    )
    ms = reduce(times)
    if case == "wan-49f-b2":
        ms *= 1000
    return dict(
        ms=ms,
        peak_GiB=max(peaks) / 2**30,
        samples=len(times),
        statistic=reduce.__name__ if len(times) > 1 else "single",
        window=window,
    )


def load(path):
    return json.loads((path / "invocation.json").read_text()), json.loads(
        (path / "result.json").read_text()
    )


def read(path):
    meta, data = load(path)
    case = meta["case"]
    family = case.split("-")[0]
    arm = next(key for key, stem in ARMS.items() if meta["source"] == stem + ".py")
    records = [data]
    if family == "dit":
        initial = data["initial"]
        inputs = data["inputs"]
        require(len(inputs) == 7 and set(data["steps"]) == {7}, "Incomplete DiT trajectory")
        weights = data["weights"]
        state = (data["m"], data["v"], data["steps"])
        loss = [r["loss"] for r in data["groups"]]
    elif family == "qwen3":
        initial = data["initial"]
        inputs = [s["ids"] for s in data["steps"]]
        weights, state = data["state"]["weights"], data["state"]
        loss = [sum(s["losses"]) for s in data["steps"]]
    elif family == "dinov2":
        rows = [s for d in data for s in d["updates"]]
        initial = [(d["initial"], d["frozen"]) for d in data]
        inputs = [s["inputs"] for s in rows]
        weights = [s["state"]["weights"] for s in rows]
        state = [s["state"] for s in rows]
        loss = [s["logs"]["loss"] for s in rows]
    elif family == "sam3":
        audit = data
        if not meta["quick"]:
            if not (path / "audit/result.json").is_file():
                raise ValueError(
                    "Use reproduce.py for the complete SAM 3 timing and state audit, or run all three sources with --quick."
                )
            if case == "sam3-masks":
                for index in (1, 2):
                    info, run = load(path / f"rotation{index}")
                    require(info == meta, "Mismatched SAM 3 rotation")
                    records.append(run)
            info, audit = load(path / "audit")
            require(info == dict(meta, quick=True), "Mismatched SAM 3 audit")
        require(
            audit["ok"] and audit["args"]["audit"] and len(audit["rows"]) == 7,
            "Missing SAM 3 state audit",
        )
        loss = [s["loss"] for s in audit["rows"]]
        for run in records:
            require(run["args"]["audit"] == meta["quick"], "SAM 3 timing mixed with an audit")
            require(
                all(run[k] == audit[k] for k in ("weight_sha256", "rev", "nparams")),
                "Unmatched SAM 3 model",
            )
            require([s["loss"] for s in run["rows"]] == loss, "SAM 3 audit and timed losses differ")
        initial = audit["initial"]["weights"]
        inputs = [s["input"] for s in audit["rows"]]
        state = [s["audit"] for s in audit["rows"]]
        weights = [s["weights"] for s in state]
    elif family == "smolvla":
        rounds = data["rounds"]
        initial = [r["initial"] for r in rounds]
        checks = [x for r in rounds for x in r["checks"]]
        require(checks, "Missing policy checks")
        weights = [x["trainable"] for x in checks]
        state = [
            {k: x[k] for k in ("optimizer", "scheduler", "frozen", "buffers", "groups", "rng")}
            for x in checks
        ]
        loss = [x["stats"]["loss"] for x in checks]
        if "timings_ms" in rounds[0]:
            inputs = [r["input_hashes"] for r in rounds]
        else:
            inputs = (data["inputs"], data["images"])
    else:
        if data.get("oom"):
            raise ValueError("Out of memory during measurement")
        rows = (
            [x for g in data["pairs"] for x in g] if "pairs" in data else data["runs"][0]["steps"]
        )
        sig = data["signature"]
        initial = sig["initial"]
        inputs = (sig["inputs"], [x["sigma"] for x in rows])
        state = sig["final"]
        weights = state["W"]
        loss = [x["loss"] for x in rows]
    require(loss and all(math.isfinite(x) for x in loss), "Invalid loss")
    fields = dict(initial=initial, inputs=inputs, weights=weights, state=state)
    require(all(fields.values()), f"Missing signatures for {case}")
    return dict(
        **meta,
        **timing(case, arm, records, meta["quick"]),
        loss=loss,
        **{k: digest(v) for k, v in fields.items()},
    )


def compare(paths):
    runs = {arm: read(path) for arm, path in paths.items()}
    for k, v in runs.items():
        require(v["source"] == ARMS[k] + ".py", f"Unexpected program for {k}")
    for key in ("case", "init", "gpu", "quick", "initial", "inputs"):
        require(len({r[key] for r in runs.values()}) == 1, f"Unmatched {key}")
    first = next(iter(runs.values()))
    checks = {}
    for arm in "ER":
        if arm not in runs or "C" not in runs:
            continue
        a, b = runs[arm], runs["C"]
        x, y = a["loss"], b["loss"]
        if first["case"].startswith("dit-"):
            # Group counts differ for the separately timed eager session.
            x, y = x[-1:], y[-1:]
        checks[arm + "_vs_C"] = dict(
            max_abs_loss_difference=max(abs(u - v) for u, v in zip(x, y, strict=True)),
            **{
                name + "_digest_equal": a[name] == b[name]
                for name in ("initial", "inputs", "weights", "state")
            },
        )
    result = dict(runs=runs, checks=checks, quick=first["quick"])
    if not first["quick"] and "C" in runs and "R" in runs:
        result["C/R"] = runs["C"]["ms"] / runs["R"]["ms"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ARMS:
        p.add_argument("--" + k, required=True, type=Path)
    print(json.dumps(compare(vars(p.parse_args())), indent=2, allow_nan=False))
