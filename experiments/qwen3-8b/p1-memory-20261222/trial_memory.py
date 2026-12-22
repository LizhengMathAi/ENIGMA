"""Extend the frozen trial entry point only for the requested plan; keep the control unchanged."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STREAM = HERE.parent / "p1-stream-20261221"
REF = HERE.parent / "p1-20261221"
sys.path.insert(0, str(STREAM))
import trial
import diagonal
from offload import Store

plan, path = sys.argv[1], Path(sys.argv[2])
inputs = REF / "inputs.json"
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
        out=path,
        inputs=inputs,
        variant=plan if plan in ("stock", "thinlow", "thin") else "thinlow",
        mode="lora",
        source="pretrained",
        case="M",
        backend="native",
    )
)
