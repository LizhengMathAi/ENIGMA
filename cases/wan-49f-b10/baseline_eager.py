"""Wan · 49 f B10 · baseline eager. Run in an isolated CUDA process."""

import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cli import prepare, save, LIB, CACHE

a = prepare(__file__, "wan")
os.environ.update(
    WAN_OUTPUT=str(a.out),
    WANDB_MODE="disabled",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)
import torch, json
from types import SimpleNamespace

sys.path.insert(0, str(LIB / "wan/full-p0-20261221"))
import update

if a.init == "random":

    def random_weights():
        torch.manual_seed(42)
        cls = update.WanTransformer3DModel
        cfg = cls.load_config(
            update.CACHE / "model", subfolder="transformer", local_files_only=True
        )
        net = cls.from_config(cfg)
        # Match the original loader's FP32 islands without reading its checkpoint.
        for name, p in net.named_parameters():
            if not set(name.split(".")) & set(cls._keep_in_fp32_modules):
                p.data = p.data.to(torch.bfloat16)
        assert sum(p.numel() for p in net.parameters() if p.dtype == torch.float32) == 3127296
        return net.cuda().train().requires_grad_(True)

    update.model = random_weights

out = a.out / "result.json"
torch.compile = lambda fn, **kwargs: fn
sys.path.insert(0, str(LIB / "wan/p0-capacity-20261221"))
import capacity

runner = capacity.Run


def capture(*args, **kwargs):
    global job
    job = runner(*args, **kwargs)
    return job


capacity.Run = capture
capacity.run(
    SimpleNamespace(
        tag="result",
        batch=10,
        mode="base",
        cases="T",
        storage="resident",
        arrays=0,
        steps=2,
        write=None,
        read=None,
        reference=None,
    )
)
result = json.loads(out.read_text())
if "oom" in result:
    raise SystemExit(
        "Out of GPU memory. See result.json and the original capacity row in matrix.csv."
    )
assert result["done"]
from signatures import wan

case = result["runs"][0]["case"] if "runs" in result else "T"
result["signature"] = wan(job, case)
save(out, result)
assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 0
