"""Exercise the delayed clipping branch for finite, absent and overflowing inputs."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from torch import nn
from sam3.train.optim.optimizer import GradientClipper
import scaling
import writeback
from audit import digest


def test(rewrite):
    torch.manual_seed(79)
    model = nn.ParameterList([nn.Parameter(torch.randn(k, device="cuda")) for k in (16, 73, 4099)])
    optim = torch.optim.AdamW(model.parameters(), lr=0.0, weight_decay=0.1, foreach=True)
    tr = SimpleNamespace(
        model=model,
        optim=SimpleNamespace(optimizer=optim),
        gradient_clipper=GradientClipper(0.1, 2),
        gradient_logger=None,
        scaler=torch.amp.GradScaler("cuda"),
        gradient_accumulation_steps=1,
    )
    if rewrite:
        writeback.install(optim, False)
        scaling.install(tr)
    history = []
    for j, value in enumerate([1.0, 1.0e-8, float("inf"), 0.0, -21.0, 3.0]):
        optim.param_groups[0]["lr"] = j * 1.0e-5
        optim.zero_grad(set_to_none=True)
        tr.scaler.scale(sum(p.sum() * value for i, p in enumerate(model) if i != j % 3)).backward()
        tr.scaler.unscale_(optim)
        tr.gradient_clipper(model)
        tr.scaler.step(optim)
        tr.scaler.update()
        history.append(
            dict(
                params=digest(model.named_parameters()),
                grad=digest((str(i), p.grad) for i, p in enumerate(model)),
                state=digest(
                    (str(i) + k, v)
                    for i, p in enumerate(model)
                    for k, v in sorted(optim.state.get(p, {}).items())
                ),
                steps=[int(optim.state.get(p, {}).get("step", 0)) for p in model],
                scale=tr.scaler.state_dict(),
            )
        )
    assert history[1]["steps"] == history[2]["steps"] and history[1]["scale"] != history[2]["scale"]
    return history


if __name__ == "__main__":
    base, candidate = test(False), test(True)
    Path(sys.argv[1]).write_text(json.dumps(dict(base=base, candidate=candidate), indent=2) + "\n")
    assert base == candidate
