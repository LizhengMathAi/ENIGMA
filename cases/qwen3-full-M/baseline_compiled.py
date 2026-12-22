"""Full · M 13,058 → 18,677 · baseline compiled. Run in an isolated CUDA process."""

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
sys.path.insert(0, str(LIB / "qwen3-8b/p1-lattice-20261221"))
import compiled as driver

args = SimpleNamespace(
    inputs=inputs,
    case="M",
    variant="selective",
    backend="native",
    source=source,
    capacity=5.5,
    out=output,
)
from compiled import long, control, torch, HERE, sha, write, engine, F


def run(a):
    assert a.variant in ("selective", "fast", "sparse") and a.case in ("M", "L")
    native = F.linear
    torch._dynamo.config.cache_size_limit = 64
    torch._inductor.config.pattern_matcher = False

    def linear(x, w):
        return native(x, w)

    compiled = torch.compile(
        linear, dynamic=True, fullgraph=True, options={"fallback_random": True}
    )
    calls = []

    def select(x, w, bias=None):
        if x.ndim != 3 or w.ndim != 2 or bias is not None or x.shape[1] < 512:
            return native(x, w, bias)
        calls.append((w.size(0), w.size(1)))
        return compiled(x, w)

    def record(out, result):
        from collections import Counter

        result["sources"][str(Path(driver.__file__).resolve().relative_to(HERE.parent))] = sha(
            Path(driver.__file__)
        )
        result["sources"][str((HERE / "control.py").relative_to(HERE.parent))] = sha(
            HERE / "control.py"
        )
        result["backend"] = "linear_inductor"
        result["compiled_calls"] = {str(k): v for k, v in Counter(calls).items()}
        if not result.get("oom"):
            assert calls and result["steps"][0]["new_graphs"] > 0
        write(out, result)

    plain = engine.setup

    def setup(*args):
        result = plain(*args)
        F.linear = select
        return result

    engine.setup = long.setup = setup
    control.measured = long.write = record
    a.backend = "native"
    a.each = False
    try:
        control.main(a)
    finally:
        F.linear = native


run(args)
result = json.loads(output.read_text())
assert "oom" not in result and len(result["steps"]) == 2 and result["state"]
