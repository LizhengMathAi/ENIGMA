"""Check an ENIGMA Android export locally, without a model, an Android SDK or a network."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import sys
import zipfile

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from report import PARAMS, PROJECTIONS, SPEC, compare  # noqa: E402


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_adapter(archive, summary):
    cfg = json.loads(archive.read("adapter/adapter_config.json"))
    for key, value in {
        "base_model_name_or_path": SPEC["repo"],
        "revision": SPEC["revision"],
        "r": 8,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": list(PROJECTIONS),
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
    }.items():
        require(cfg[key] == value, key)
    with archive.open("adapter/adapter_model.safetensors") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        require(0 < size < 1 << 20 and size % 8 == 0, "Invalid tensor header")
        header = json.loads(f.read(size))
        require(header.pop("__metadata__") == {"format": "pt"}, "Tensor metadata")
        offset = 0
        for block in range(36):
            for i, projection in enumerate(PROJECTIONS):
                kind = "self_attn" if i < 4 else "mlp"
                prefix = f"base_model.model.model.layers.{block}.{kind}.{projection}"
                width = 12288 if i == 6 else 4096
                rows = (4096, 1024, 1024, 4096, 12288, 12288, 4096)[i]
                for side, shape in (("A", [8, width]), ("B", [rows, 8])):
                    name = f"{prefix}.lora_{side}.weight"
                    end = offset + 4 * math.prod(shape)
                    require(
                        header.pop(name)
                        == {
                            "shape": shape,
                            "dtype": "F32",
                            "data_offsets": [offset, end],
                        },
                        name,
                    )
                    offset = end
        require(not header and offset == 4 * PARAMS, "Unexpected tensor layout")
        digest = hashlib.sha256()
        while chunk := f.read(1 << 20):
            offset -= len(chunk)
            digest.update(chunk)
        require(offset == 0, "Invalid payload length")
    require(
        digest.hexdigest() == summary["updated_factors_sha256"],
        "Factor digest mismatch",
    )
    require(digest.hexdigest() != SPEC["initial_factors_sha256"], "Unchanged factors")


def inspect(path):
    with zipfile.ZipFile(path) as archive:
        require(
            len(archive.namelist()) == len(set(archive.namelist())), "Duplicate entry"
        )
        require(
            sum(x.file_size for x in archive.infolist()) < 160 << 20, "Unexpected size"
        )
        require(archive.testzip() is None, "ZIP integrity failure")
        summary = json.loads(archive.read("summary.json"))
        require(
            summary["model"] == SPEC["repo"]
            and summary["revision"] == SPEC["revision"],
            "Model",
        )
        for name in ("plain", "trim") if "plain" in summary else ("trim",):
            stats = summary[name]
            require(len(stats["steps"]) == 2, "Expected two updates")
            lr = 0.0001
            for i, step in enumerate(stats["steps"]):
                raw = json.loads(archive.read(f"{name}/step{i}.json"))
                for key in (
                    "step",
                    "tokens",
                    "supervised",
                    "norm",
                    "count",
                    "position",
                    "seed",
                    "philox",
                    "losses",
                    "lr",
                    "next_lr",
                    "seconds",
                    "physical",
                    "direct",
                ):
                    require(
                        raw[key] == step[key], f"Report mismatch at {name} {i} {key}"
                    )
                require(
                    (
                        i,
                        i + 1,
                        10 + i,
                        142,
                        [17136, 37152][i],
                        [795, 1142][i],
                        [518, 842][i],
                        lr,
                    )
                    == tuple(
                        raw[k]
                        for k in (
                            "step",
                            "count",
                            "position",
                            "seed",
                            "philox",
                            "tokens",
                            "supervised",
                            "lr",
                        )
                    ),
                    "Training plan",
                )
                lr = raw["next_lr"]
                require(
                    len(raw["losses"]) == 16
                    and all(
                        math.isfinite(x) and x > 0
                        for x in [*raw["losses"], lr, raw["seconds"], raw["norm"]]
                    ),
                    "Numerics",
                )
            require(
                sum(s["seconds"] for s in stats["steps"]) == stats["seconds"],
                "Elapsed time",
            )
            with archive.open(f"{name}/usage.csv") as stream:
                peak = max(
                    int(r["pss_kib"]) for r in csv.DictReader(io.TextIOWrapper(stream))
                )
            require((peak / 2**20 or None) == stats["peak_pss_gib"], "Peak PSS")
            print(
                f"{name}  {stats['seconds']:.3f} s  peak trainer PSS {peak or 'unknown'} KiB"
            )
        if "plain" in summary:
            proof = compare(summary["plain"], summary["trim"])
            require(
                proof["matched"]
                and summary["strict_comparison"]["matched"]
                and proof["checks"] == summary["strict_comparison"]["checks"],
                "Graphs disagree",
            )
            print(f"Both recorded states match. Speed ratio {proof['speedup']:.3f}x")
        verify_adapter(archive, summary)
        print(f"Verified 504 tensors and {PARAMS:,} parameters.")
        return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("export", type=Path)
    inspect(cli.parse_args().export)
