"""LoRA · M 13,058 → 18,677 · compiled rewrite. Run in an isolated CUDA process."""

import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cli import prepare, save, LIB, CACHE

options = prepare(__file__, "qwen")
from types import SimpleNamespace
from collections import Counter
import json

os.environ.update(
    TOKENIZERS_PARALLELISM="false",
    USE_TF="0",
    USE_FLAX="0",
    P1_ROUTE="host",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    WANDB_DISABLED="true",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)
sys.path.insert(0, str(Path(os.environ.get("QWEN8_CACHE", CACHE / "qwen3-8b")) / "packages"))
inputs = LIB / "qwen3-8b/p1-20261221/inputs.json"
output = options.out / "result.json"
source = "pretrained" if options.init == "official" else "init"
HERE = LIB / "qwen3-8b/p1-memory-20261222"
sys.path[:0] = [str(HERE), str(LIB / "qwen3-8b/p1-stream-20261221")]
import trial, diagonal
from trial import torch
from torch.nn import functional as F

plan = "all"

native, install, write_original = F.linear, trial.install, trial.write
torch._dynamo.config.cache_size_limit = 64
torch._inductor.config.pattern_matcher = False


def linear(x, w):
    return native(x, w)


compiled = torch.compile(linear, dynamic=True, fullgraph=True, options={"fallback_random": True})
calls = Counter()


def select(x, w, bias=None):
    if x.ndim != 3 or w.ndim != 2 or bias is not None or x.shape[1] < 512:
        return native(x, w, bias)
    calls[str(tuple(w.shape))] += 1
    return compiled(x, w)


def setup(*args):
    result = install(*args)
    F.linear = select
    return result


def record(dest, data):
    data.update(backend="linear_inductor", compiled_calls=dict(calls))
    write_original(dest, data)


trial.install, trial.write = setup, record
from offload import Store

data = json.loads(inputs.read_text())
capacity = max(len(data[k]["ids"]) for i in (0, 1) for k in trial.batch(data, "M", i))
old_apply, old_write = diagonal.apply, trial.write
store = None


def apply(net):
    global store
    old_apply(net)
    store = Store(plan, capacity)
    store.attach(net.get_base_model().model)


def write(dest, record):
    if store:
        record["host_tape"] = store.stats()
        record["variant"] = plan
    for p in HERE.glob("*.py"):
        record["sources"][str(p.relative_to(HERE.parent))] = trial.sha(p)
    old_write(dest, record)


if plan not in ("stock", "thinlow", "thin"):
    diagonal.apply = apply
trial.write = write
trial.trial(
    SimpleNamespace(
        out=output,
        inputs=inputs,
        variant="thinlow",
        mode="lora",
        source=source,
        case="M",
        backend="native",
    )
)
result = json.loads(output.read_text())
assert "oom" not in result and len(result["steps"]) == 2 and result["state"]
