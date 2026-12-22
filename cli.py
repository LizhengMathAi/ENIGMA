"""Common CLI, output directory and process environment only. No training code."""

from pathlib import Path
import argparse
import os
import sys
import json
import subprocess

ROOT = Path(__file__).resolve().parent
LIB = (
    ROOT.parent
    if ROOT.name == "enigma" and ROOT.parent.name == "experiments"
    else ROOT / "experiments"
)
CACHE = Path.home() / ".cache/gradient-agent"


def prepare(script, family, dit=False):
    p = argparse.ArgumentParser(description=Path(script).parent.name)
    p.add_argument(
        "--init",
        choices=["official", "random"] + (["checkpoint"] if dit else []),
        default="random" if dit else "official",
    )
    if dit:
        p.add_argument(
            "--checkpoint",
            type=Path,
            help="Original DiT state_dict (.pt), requires --init checkpoint",
        )
    p.add_argument("--out", type=Path, required=True, help="New directory on a local filesystem")
    p.add_argument(
        "--quick",
        action="store_true",
        help="Reduce repeats where supported. Never use for paper claims.",
    )
    a = p.parse_args()
    if dit and bool(a.checkpoint) != (a.init == "checkpoint"):
        p.error("--init checkpoint and --checkpoint PATH must be used together")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if "," in os.environ["CUDA_VISIBLE_DEVICES"]:
        p.error("Select one CUDA_VISIBLE_DEVICES ordinal per process")
    for var in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MAX_JOBS",
        "TORCHINDUCTOR_COMPILE_THREADS",
    ]:
        os.environ[var] = "1"
    env = {"dino": "dinov2/p3-20261221", "sam": "sam3/p4-20261222", "smol": "smolvla/p2-20261221"}
    if family in env:
        variables = subprocess.check_output(
            ["bash", "-ec", 'source "$1"; env -0', "env", str(LIB / env[family] / "env.sh")]
        )
        for item in variables.decode(errors="surrogateescape").split("\0"):
            if "=" in item:
                key, value = item.split("=", 1)
                if key not in ("_", "SHLVL", "PWD", "OLDPWD"):
                    os.environ[key] = value
        sys.path[:0] = os.environ["PYTHONPATH"].split(":")
    requested = a.init
    if dit and requested == "official" and not Path(script).parent.name.startswith("dit-XL-"):
        print(
            "DiT publishes official weights for XL/2 only. Using seeded random initialization for this size.",
            flush=True,
        )
        a.init = "random"
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    save(
        a.out / "invocation.json",
        dict(
            case=Path(script).parent.name,
            source=Path(script).name,
            init=a.init,
            requested_init=requested,
            quick=a.quick,
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        ),
    )
    return a


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
