"""SAM 3 · Masks · compiled rewrite. Run in an isolated CUDA process."""

import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cli import prepare, save, LIB, CACHE

options = prepare(__file__, "sam")
sys.path[:0] = [str(LIB / "sam3/p4-20261222"), str(LIB / "sam3/p4-memory-20261222")]
from types import SimpleNamespace
from prepare import sam3_libraries

os.environ["ENIGMA_SAM3_LIB"] = str(sam3_libraries())
import memory, joint

joint.install = memory.mixed
from official import trainer
import os
import argparse
import time
import datetime
import json
import resource
import itertools
from pathlib import Path
import torch


class Prefix:
    def __init__(self, loader, limit):
        self.loader, self.limit = loader, limit

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return itertools.islice(self.loader, self.limit)


def run(a, r):
    from restore import WEIGHTS, verify
    from official import SRC

    verify(SRC)
    r["weight_sha256"] = None if a.fixture else WEIGHTS
    if a.precision and any(k in a.route.split("+") for k in ("late", "union")):
        raise ValueError("Precision hooks expect dense inference outputs")
    if a.prime:
        import overlap

        overlap.warm("sharejit" in a.route)
    tr = trainer(a, r)
    from joint import install
    from audit import audit, digest, input_signature

    install(
        tr,
        "eleven+live+reuse+exact+pull+direct+defined+rotate+gate+earlycast+clip+spatial+budget+sides+splitLUT+words+coupled+exponent:release5:pixels:lanes:geom:sum:first:residue32",
        True,
    )
    if a.precision:
        import precision

        precision.install(tr, r)
    if a.order:
        from sam3.train.utils.train_utils import set_seeds

        set_seeds(123 + a.order, tr.max_epochs, tr.distributed_rank)
    if a.audit:
        r["initial"] = audit(tr)
    loader = tr.train_dataset.get_loader(epoch=a.order)
    tr._setup_timers()
    print("batches", len(loader), flush=True)
    start = tr._run_step
    finish = tr.scaler.update
    last = {}

    def loss_capture(mod, inputs, output):
        last.update(loss=output["core_loss"].detach())
        if a.audit:
            last["details"] = {k: v.detach() for k, v in output.items() if torch.is_tensor(v)}

    tr.loss["all"].register_forward_hook(loss_capture)

    def begin(*args, **kw):
        if a.audit:
            last["input"] = input_signature(args[0]["all"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if a.profile and len(r["rows"]) == 5:
            last["prof"] = torch.autograd.profiler.profile(use_device="cuda", use_kineto=True)
            last["prof"].__enter__()
        last["start"] = time.perf_counter()
        return start(*args, **kw)

    def end(*args, **kw):
        finish(*args, **kw)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - last["start"]) * 1000
        prof = last.pop("prof", None)
        if prof is not None:
            prof.__exit__(None, None, None)
            print(
                prof.key_averages().table(
                    sort_by="self_cuda_time_total", row_limit=26, max_name_column_width=72
                )
            )
        row = dict(
            step=len(r["rows"]),
            ms=ms,
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            loss=last["loss"].item(),
            scale=tr.scaler.get_scale(),
            where=tr.where,
            states=len(tr.optim.optimizer.state),
            maxlr=max(g["lr"] for g in tr.optim.optimizer.param_groups),
        )
        if hasattr(tr.optim.optimizer, "coverage"):
            row["covered_total"] = tr.optim.optimizer.coverage.n
        print("step", row, flush=True)
        r["rows"].append(row)
        if a.audit:
            row["input"] = last["input"]
            row["audit"] = audit(tr)
            row["components"] = digest(sorted(last["details"].items()))
            row["values"] = {k: v.item() for k, v in last["details"].items() if v.numel() == 1}

    tr._run_step = begin
    tr.scaler.update = end
    tr.train_epoch(Prefix(loader, a.steps))
    assert len(r["rows"]) == a.steps
    if hasattr(tr, "planes"):
        r["planes"] = tr.planes
    if hasattr(tr, "exponents"):
        r["exponents"] = tr.exponents
    if hasattr(tr, "phases"):
        r["phases"] = tr.phases
    if hasattr(tr, "tiles"):
        r["tiles"] = tr.tiles
    if hasattr(tr, "tape_checks"):
        r["tape_checks"] = tr.tape_checks
    if hasattr(tr, "sides"):
        r["sides"] = tr.sides
    if hasattr(tr, "match_counts"):
        r["match_counts"] = tr.match_counts
    if hasattr(tr, "saved"):
        r["saved"] = tr.saved
    if hasattr(tr, "skips"):
        r["skips"] = tr.skips
    if hasattr(tr, "areas"):
        r["contractions"] = tr.areas
    if a.holdout:
        if a.task != "masks" or not a.audit:
            raise ValueError("held-out evaluation requires a separate mask audit")
        from holdout import evaluate

        r["heldout"] = evaluate(tr)
    r["ok"] = True


a = SimpleNamespace(
    task="masks",
    route="eleven+live+reuse+exact+pull+direct+defined+rotate+gate+earlycast+clip+spatial+budget+sides+splitLUT+words+coupled+exponent:release5:pixels:lanes:geom:sum:first:residue32",
    steps=7,
    order=0,
    strict=True,
    fixture=options.init == "random",
    audit=options.quick,
    warn=False,
    empty=True,
    precision=False,
    profile=False,
    compiled=True,
    prime=True,
    holdout=False,
)
r = dict(args=vars(a), gpu=os.environ["CUDA_VISIBLE_DEVICES"], rows=[], ok=False)
try:
    run(a, r)
    assert r["ok"] and len(r["rows"]) == 7
finally:
    save(options.out / "result.json", r)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
