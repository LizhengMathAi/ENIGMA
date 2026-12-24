"""Read the native state and measurements without loading the model on the host."""

import csv
import hashlib
import json
import math
from pathlib import Path
import struct

from pack import SPEC, verify

PARAMS = 21823488
STATE_BYTES = 12 * PARAMS + 256 + 12
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export(state: Path, expected: str):
    """Extract only the updated FP32 LoRA factors. The following two arrays are Adam moments."""
    verify(state, expected)
    if state.stat().st_size != STATE_BYTES:
        raise ValueError("Incomplete final state")
    with state.open("rb") as src:
        src.seek(-12, 2)
        if struct.unpack("<3i", src.read(12)) != (2, 11, 37152):
            raise ValueError("Invalid final optimizer, scheduler or Philox position")
        header = {"__metadata__": {"format": "pt"}}
        pos = 0
        for layer in range(36):
            for i, name in enumerate(PROJECTIONS):
                module = "self_attn" if i < 4 else "mlp"
                prefix = f"base_model.model.model.layers.{layer}.{module}.{name}"
                nin = 12288 if i == 6 else 4096
                nout = [4096, 1024, 1024, 4096, 12288, 12288, 4096][i]
                for side, shape in (("A", [8, nin]), ("B", [nout, 8])):
                    end = pos + 4 * math.prod(shape)
                    header[f"{prefix}.lora_{side}.weight"] = dict(
                        dtype="F32", shape=shape, data_offsets=[pos, end]
                    )
                    pos = end
        if pos != PARAMS * 4:
            raise ValueError("Unexpected parameter layout")
        dest = state.parent / "adapter"
        dest.mkdir()
        data = json.dumps(header, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        src.seek(0)
        factors = hashlib.sha256()
        with (dest / "adapter_model.safetensors").open("xb") as f:
            f.write(struct.pack("<Q", len(data)))
            f.write(data)
            while pos:
                block = src.read(min(pos, 4 << 20))
                if not block:
                    raise EOFError("Truncated factors")
                f.write(block)
                factors.update(block)
                pos -= len(block)
    if factors.hexdigest() == SPEC["initial_factors_sha256"]:
        raise ValueError("Final factors are unchanged from initialization")
    save(
        dest / "adapter_config.json",
        {
            "base_model_name_or_path": SPEC["repo"],
            "revision": SPEC["revision"],
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "bias": "none",
            "inference_mode": True,
            "task_type": "CAUSAL_LM",
            "target_modules": PROJECTIONS,
        },
    )
    return factors.hexdigest()


def measure(folder, states):
    peak = {"pss_kib": 0, "hwm_kib": 0}
    with (folder / "usage.csv").open() as f:
        for row in csv.DictReader(f):
            for k in peak:
                peak[k] = max(peak[k], int(row[k]))
    steps = []
    for s in range(2):
        step = json.loads((folder / f"step{s}.json").read_text())
        keys = ("step", "count", "position", "philox", "tokens", "supervised", "seed")
        expected = (s, s + 1, s + 10, [17136, 37152][s], [795, 1142][s], [518, 842][s], 142)
        if tuple(step[k] for k in keys) != expected:
            raise ValueError(f"Step {s + 1} does not match the training plan")
        if len(step["losses"]) != 16 or any(
            not math.isfinite(v) or v <= 0
            for v in [*step["losses"], step["norm"], step["seconds"], step["lr"], step["next_lr"]]
        ):
            raise ValueError(f"Invalid loss, gradient, duration or learning rate in step {s + 1}")
        record = {k: step[k] for k in (*keys, "seconds", "norm", "lr", "next_lr", "losses")}
        record.update(
            loss=sum(step["losses"]),
            state_sha256=states[s],
            requested_bytes=step["direct"],
            read_bytes=step["physical"] if step["physical"] >= 0 else None,
        )
        steps.append(record)
    if states[0] == states[1] or steps[0]["lr"] != 1e-4 or steps[0]["next_lr"] != steps[1]["lr"]:
        raise ValueError("State or learning rate did not advance correctly")
    return dict(
        steps=steps,
        seconds=sum(s["seconds"] for s in steps),
        peak_pss_gib=peak["pss_kib"] / 2**20 or None,
        vmhwm_gib=peak["hwm_kib"] / 2**20 or None,
        read_gib=sum(s["read_bytes"] for s in steps) / 2**30
        if all(s["read_bytes"] is not None for s in steps)
        else None,
    )


def compare(plain, trim):
    checks = []
    for a, b in zip(plain["steps"], trim["steps"]):
        checks.append(
            {
                k: a[k] == b[k]
                for k in (
                    "state_sha256",
                    "losses",
                    "norm",
                    "lr",
                    "next_lr",
                    "count",
                    "position",
                    "philox",
                    "seed",
                )
            }
        )
    p, t = plain["peak_pss_gib"], trim["peak_pss_gib"]
    return dict(
        matched=all(all(row.values()) for row in checks),
        checks=checks,
        speedup=plain["seconds"] / trim["seconds"],
        pss_reduction_percent=100 * (1 - t / p) if p and t else None,
    )
