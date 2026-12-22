"""Full · B 795 → 1,142 · compiled rewrite. Run in an isolated CUDA process."""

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
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:8",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    WANDB_DISABLED="true",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)
sys.path.insert(0, str(Path(os.environ.get("QWEN8_CACHE", CACHE / "qwen3-8b")) / "packages"))
inputs = LIB / "qwen3-8b/p1-20261221/inputs.json"
output = options.out / "result.json"
source = "pretrained" if options.init == "official" else "init"
import torch
from torch.nn import functional as F

native = F.linear

calls = Counter()
torch._dynamo.config.cache_size_limit = 64
torch._inductor.config.pattern_matcher = False


def linear(x, w):
    return native(x, w)


compiled = torch.compile(linear, dynamic=True, fullgraph=True, options={"fallback_random": True})


def select(x, w, bias=None):
    if bias is None and w.shape == (151936, 4096):
        calls[str(tuple(w.shape))] += 1
        return compiled(x, w)
    return native(x, w, bias)


F.linear = select
sys.path.insert(0, str(LIB / "qwen3-8b/p1-history-20261221"))
import advance

advance.run(
    SimpleNamespace(
        inputs=inputs,
        case="B",
        variant="recycle",
        source=source,
        capacity=20.75,
        keep=32,
        slots=6,
        retain=16,
        out=output,
    )
)
data = json.loads(output.read_text())
data.update(
    backend="output_linear_inductor",
    compiled_calls=dict(calls),
    unique_graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"],
)
save(output, data)
if "oom" not in data:
    assert calls and data["unique_graphs"]
result = json.loads(output.read_text())
assert "oom" not in result and len(result["steps"]) == 2 and result["state"]
