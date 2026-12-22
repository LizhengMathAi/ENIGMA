"""Full · B 795 → 1,142 · baseline compiled. Run in an isolated CUDA process."""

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
sys.path.insert(0, str(LIB / "qwen3-8b/p1-stream-20261221"))
import trial

args = SimpleNamespace(
    out=output,
    inputs=inputs,
    case="B",
    mode="full",
    source=source,
    variant="selective",
    backend="native",
)
from trial import (
    REF,
    HERE,
    torch,
    batch,
    sha,
    write,
    build,
    scheduler,
    old,
    install,
    platform,
    time,
    resource,
    digest,
    snapshot,
)


def run(a):
    assert not a.out.exists() and not sys.flags.optimize
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    files = [REF / k for k in ("network.py", "recipe.py", "restore.py", "run.py", "update.py")]
    files.append(HERE / "trial.py")
    data = json.loads(a.inputs.read_text())
    select = batch
    if a.case in ("R", "D") or a.variant == "cut":
        from boundary import paired

        files.append(HERE / "boundary.py")
        if a.case in ("R", "D"):
            select = paired
    solo = a.mode == "full" and torch.cuda.device_count() == 1
    if solo:
        import solo as single

        files.append(HERE / "solo.py")
        net, base, opt, info = single.build(a.source)
    else:
        net, base, opt, info = build(a.mode, a.source)
    print(a.mode, a.variant, a.source, info["updated"], flush=True)
    sched = scheduler(opt, 0 if a.case == "A" else 9)
    variant = a.variant
    extra = {}
    if variant in ("spill", "stripe", "woven", "bounded", "selective"):
        assert solo
        files.append(HERE / "moments.py")
        from moments import Stream

        stage = Stream("spill" if variant == "spill" else "stripe")
        old.window_step = stage.step
        extra["stream"] = stage.stats
        if variant != "woven":
            variant = "support" if variant in ("bounded", "selective") else "joint"
    if variant in ("tape", "slice", "factor", "woven", "cut"):
        assert (a.mode == "full") == (variant == "woven")
        files.append(HERE / "tape.py")
        from tape import Tape

        replay = Tape(a.variant)
        extra["capture"] = replay.stats
        variant = {"factor": "right", "woven": "joint"}.get(a.variant, "retain")
        if solo:
            replay.optimizer = stage.step
        step = replay.step
    else:
        step = old.update
    if variant in ("thin", "thinplain", "thinhalf", "thinlow"):
        assert a.mode == "lora" and a.backend in ("native", "regional")
        files.append(HERE / "diagonal.py")
        import diagonal

        variant = {"thin": "cache", "thinplain": "retain"}.get(variant, "replay")
    if variant in ("thinfast", "thinbase"):
        assert a.backend == "script"
        variant = "stock" if variant == "thinbase" else "retain"
    scripted = a.backend == "script"
    compact = install(net, base, a.mode, variant, "native" if scripted else a.backend)
    if a.variant == "selective":
        # Keep every fourth recurrence, reuse the stock reentrant rule elsewhere.
        for i, layer in enumerate(base.model.layers):
            assert layer.gradient_checkpointing
            if i % 4 == 0:
                layer.gradient_checkpointing = False
    if a.variant in ("thin", "thinplain", "thinhalf", "thinlow"):
        diagonal.apply(net)
        if a.variant == "thinhalf":
            for i, layer in enumerate(base.model.layers):
                assert layer.gradient_checkpointing
                if i % 2 == 0:
                    layer.gradient_checkpointing = False
    if scripted:
        assert a.mode == "lora" and a.variant in ("stock", "retain", "thinfast", "thinbase")
        files.append(HERE / "recur.py")
        import recur

        recur.apply(base, a.variant.startswith("thin"))
    torch.manual_seed(42 if a.case == "A" else 142)
    result = dict(
        mode=a.mode,
        source=a.source,
        backend=a.backend,
        variant=a.variant,
        case=a.case,
        sources={str(p.relative_to(HERE.parent)): sha(p) for p in files},
        inputs=sha(a.inputs),
        devices=os.environ["CUDA_VISIBLE_DEVICES"],
        meta=info,
        route="local" if solo or a.mode == "lora" else os.environ.get("P1_ROUTE", "host"),
        machine=[
            torch.__version__,
            torch.version.cuda,
            torch.cuda.get_device_name(0),
            platform.python_version(),
        ],
        deterministic=torch.are_deterministic_algorithms_enabled(),
        start=time.time(),
        steps=[],
        **extra,
    )
    result["initial"] = digest(net.named_parameters())
    result["frozen_before"] = digest(
        (n, p) for n, p in net.named_parameters() if not p.requires_grad
    )
    print("init", result["initial"][-1], flush=True)
    try:
        for i in range(2):
            ids = select(data, a.case, i)
            row = step(net, base, opt, sched, [data[k] for k in ids], compact)
            row.update(ids=ids, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            result["steps"].append(row)
            print(
                i,
                round(row["seconds"], 4),
                row["input_tokens"],
                row["supervised"],
                sum(row["losses"]),
                row["norm"],
                row["lr"],
                [round(x / 2**30, 2) for x in row["allocated"]],
                flush=True,
            )
        result["state"] = snapshot(net, opt, sched)
        assert result["frozen_before"] == result["state"]["frozen"]
        if solo:
            # Full updates use no stochastic operations. Preserve the physical digest too.
            gpu = torch.cuda.get_rng_state()
            result["replicated_rng"] = digest(enumerate([torch.get_rng_state(), gpu, gpu]))
    except torch.cuda.OutOfMemoryError as e:
        result["oom"] = dict(
            error=str(e),
            step=len(result["steps"]) + 1,
            allocated=torch.cuda.max_memory_allocated(),
            states=len(opt.state),
            grads=sum(p.grad is not None for p in net.parameters()),
        )
    result["end"] = time.time()
    result["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(a.out, result)
    if "oom" in result:
        print(result["oom"], flush=True)


run(args)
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
