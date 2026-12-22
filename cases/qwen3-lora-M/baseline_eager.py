"""LoRA · M 13,058 → 18,677 · baseline eager. Run in an isolated CUDA process."""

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

plan = "stock"
trial.trial(
    SimpleNamespace(
        out=output,
        inputs=inputs,
        variant="stock",
        mode="lora",
        source=source,
        case="M",
        backend="native",
    )
)
result = json.loads(output.read_text())
assert "oom" not in result and len(result["steps"]) == 2 and result["state"]
