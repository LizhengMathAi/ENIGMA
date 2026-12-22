"""FP64 conditional reference on one full observed 5184 x 1024 -> 4736 -> 1024 path."""

import math
import torch
from torch.nn import functional as F
import alphabet
import rounding


@torch.no_grad()
def reference(inputs, g):
    x, u, c, v, b = [a.double() for a in inputs]
    x = x.reshape(-1, 1024)
    g = g.double().reshape_as(x)
    z = x @ u.t() + c
    p = 0.5 * torch.erfc(-z / math.sqrt(2))
    m = z * p
    dz = (g @ v) * (p + z * torch.exp(-0.5 * z.square()) / math.sqrt(2 * math.pi))
    return (
        (m @ v.t() + b).view_as(inputs[0]),
        (dz @ u).view_as(inputs[0]),
        dz.t() @ x,
        dz.sum(0),
        g.t() @ m,
        g.sum(0),
    )


def install(tr, trunk, which):
    obj = trunk.blocks[which].mlp
    store = {}
    tr.planes = []

    def collect(m, args, y):
        (x,) = args
        store["x"], store["y"] = x.detach(), y.detach()
        x.register_hook(lambda dx: store.update(dx=dx.detach()))
        y.register_hook(lambda g: store.update(g=g.detach()))

    obj.register_forward_hook(collect)

    def compiled(op):
        return torch.compile(op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def tabled(x, u, c, v, b, h, d):
        return F.linear(alphabet.Pair.apply(F.linear(x, u, c), h, d), v, b)

    fn = compiled(tabled)
    smooth = compiled(rounding.smooth)
    tables = {k: alphabet.tables(k) for k in ["splitLUT", "tails"]}

    def compare(results, gold):
        stats = {}
        for name, y, r in zip(["y", "dx", "du", "dc", "dv", "db"], results, gold, strict=True):
            d = y.detach().double() - r
            stats[name] = [d.square().sum(), r.square().sum(), d.abs().amax()]
        a = torch.stack([u for t in stats.values() for u in t]).view(-1, 3).tolist()
        return {k: dict(err2=e, ref2=s, maximum=m) for k, (e, s, m) in zip(stats, a)}

    def run(*a, **kw):
        result = base(*a, **kw)
        if not store:
            tr.planes.append(None)
            return result
        x, g = store["x"], store["g"]
        weights = [obj.fc1.weight, obj.fc1.bias, obj.fc2.weight, obj.fc2.bias]
        inputs = tuple(t.detach().requires_grad_() for t in (x, *weights))
        actual = (store["y"], store["dx"], *(w.grad for w in weights))
        ref = reference(inputs, g)
        data = dict(original=compare(actual, ref))
        for mode in ("splitLUT", "tails", "smooth"):
            with torch.enable_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = smooth(*inputs) if mode == "smooth" else fn(*inputs, *tables[mode])
                pred = (y.detach(), *torch.autograd.grad(y, inputs, g))
            data[mode] = compare(pred, ref)
            data[mode + "_equal"] = [torch.equal(w, r) for w, r in zip(actual, pred)]
        tr.planes.append(data)
        store.clear()
        return result

    base = tr._run_step
    tr._run_step = run
