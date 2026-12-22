"""Wan · 49 f B2 · baseline eager. Run in an isolated CUDA process."""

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
sys.path.insert(0, str(LIB / "wan/p0-adjoint-20261221"))
import route, batch, hashlib
from frontier import Frontier


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(str((t.dtype, tuple(t.shape))).encode())
        for b in t.detach().reshape(-1).split(2**22):
            h.update(b.contiguous().cpu().view(torch.uint8).numpy())
    return h.hexdigest()


def measured(job, feed, i, mode, owner):
    row = route.measure(job, feed, i, mode, owner)
    row["graphs"] = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    if mode in warmed and mode not in checked:
        state = batch.snapshot(job.net, job.opt, job.lr, feed)
        row["audit"] = {k: digest(v) for k, v in state.items()}
        if i == 1:
            checked.add(mode)
    warmed.add(mode)
    return row


warmed, checked = set(), set()
info = batch.init(True, 0)
job = route.Routed(49, ["base"])
job.feeds["T"] = batch.Video("T", 2)


def play(n):
    job.opt, job.lr = batch.optimizer(job.ps, 0)
    if n == 2:
        for p in job.ps:
            job.opt.state[p].update(
                step=torch.zeros((), device="cpu"),
                exp_avg=torch.zeros_like(p),
                exp_avg_sq=torch.zeros_like(p),
            )
    feed = job.reset("base", "T")
    torch.cuda.empty_cache()
    return [measured(job, feed, i, "base", None) for i in range(n)]


info.update(warm=play(1), pairs=[])
for _ in range(1 if a.quick else 2):
    info["pairs"].append(play(2))
info["done"] = True
save(out, info)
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
