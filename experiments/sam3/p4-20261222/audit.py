import xxhash
import torch
import random
import numpy as np


def digest(xs):
    h = xxhash.xxh3_128()
    for name, t in xs:
        h.update(name.encode() + b"\0")
        if torch.is_tensor(t):
            h.update(str((t.shape, t.dtype)).encode())
            h.update(t.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
        else:
            h.update(str(t).encode())
    return h.hexdigest()


def audit(tr):
    net = tr.model.module
    names = {p: n for n, p in net.named_parameters()}
    raw = tr.optim.optimizer
    assert all(set(s) == {"step", "exp_avg", "exp_avg_sq"} for s in raw.state.values())
    return dict(
        weights=digest(net.named_parameters()),
        buffers=digest(net.named_buffers()),
        grads=digest((n, p.grad) for p, n in names.items()),
        states={
            k: digest((n, raw.state.get(p, {}).get(k)) for p, n in names.items())
            for k in ["exp_avg", "exp_avg_sq", "step"]
        },
        groups=digest(
            (
                str(i),
                ([names[p] for p in g["params"]], g["lr"], g["weight_decay"], g["betas"], g["eps"]),
            )
            for i, g in enumerate(raw.param_groups)
        ),
        scale=tr.scaler.state_dict(),
        steps=tr.steps.copy(),
        epoch=tr.epoch,
        where=tr.where,
        rng=digest(
            [
                ("GPU", torch.cuda.get_rng_state()),
                ("CPU", torch.get_rng_state()),
                ("numpy", np.random.get_state()),
                ("random", random.getstate()),
            ]
        ),
    )


def input_signature(obj):
    from dataclasses import is_dataclass, fields

    def visit(x, key):
        if is_dataclass(x):
            for attr in fields(x):
                yield from visit(getattr(x, attr.name), key + "." + attr.name)
        elif isinstance(x, (list, tuple, dict)):
            iterator = x.items() if isinstance(x, dict) else enumerate(x)
            for j, y in iterator:
                yield from visit(y, key + "." + str(j))
        elif torch.is_tensor(x) or isinstance(x, (int, float, str, bool, type(None))):
            yield key, x

    return digest(visit(obj, "batch"))
