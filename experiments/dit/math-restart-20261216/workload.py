"""Pinned original DiT-S/2, independent eager trajectories and complete-graph replay."""
import sys
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import make_fx

ORIGIN = Path(__file__).resolve().parents[1] / "official-variants-20261215"
sys.path.insert(0, str(ORIGIN))
from run_variant import TrainingModel

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
VARIANT = "DiT-S/2"
DEVICE = "cuda:0"


def init(seed):
    torch.manual_seed(seed)
    return TrainingModel(VARIANT).train().to(DEVICE)


def batch(seed, index):
    gen = torch.Generator(device=DEVICE).manual_seed(1977 + (seed - 2026) * 1000 + index)
    def draw():
        return torch.randn((1, 4, 32, 32), device=DEVICE, generator=gen)
    def choice():
        return torch.randint(1000, (1,), device=DEVICE, generator=gen)
    return (draw(), choice(), choice(),
            torch.tensor([(seed + index) % 2], device=DEVICE), draw())


def params(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def buffers(model):
    return {"buffer.time_freqs": model.time_freqs, "buffer.pos_embed": model.dit.pos_embed}


def snap(names, arrays, pred, loss, model, lr):
    out = {"prediction": pred.detach(), "loss": loss.detach(), **buffers(model), "lr": lr}
    for suffix, array in zip(("weight", "exp_avg", "exp_avg_sq", "optimizer_step"), arrays, strict=True):
        out.update({n + "." + suffix: a.detach() for n, a in zip(names, array, strict=True)})
    return out


def promote(data, dtype):
    return tuple(x.to(dtype) if x.is_floating_point() else x for x in data)


class Eager:
    """Separate nn.Module + loss.backward + torch.optim, no candidate operations."""
    def __init__(self, seed, dtype, warm=False):
        self.dtype = dtype
        self.model = init(seed).to(dtype)
        self.params = params(self.model)
        self.lr = torch.tensor(1.e-4, device=DEVICE).to(dtype)
        self.opt = torch.optim.AdamW(self.params.values(), lr=self.lr, weight_decay=0.,
                                     foreach=False, capturable=True)
        for i, p in enumerate(self.params.values()):
            m, v, step = slots(i, p, warm)
            self.opt.state[p] = dict(exp_avg=m.to(dtype), exp_avg_sq=v.to(dtype), step=step.to(dtype))

    def call(self, data):
        x, t, y, drop, target = promote(data, self.dtype)
        self.opt.zero_grad(set_to_none=True)
        pred = self.model(x, t, y, drop)
        loss = F.mse_loss(pred, target)
        loss.backward()
        self.opt.step()
        states = [self.opt.state[p] for p in self.params.values()]
        arrays = [list(self.params.values())] + [[s[k] for s in states]
                                                 for k in ("exp_avg", "exp_avg_sq", "step")]
        return snap(self.params, arrays, pred, loss, self.model, self.lr)


def slots(i, p, warm):
    if warm:
        gen = torch.Generator(device=p.device).manual_seed(4100 + i)
        m = torch.randn(p.shape, device=p.device, generator=gen) * 1.e-4
        v = torch.rand(p.shape, device=p.device, generator=gen) * 1.e-5 + 1.e-8
        return m, v, torch.tensor(float(9 + i % 4), device=p.device)
    return (torch.zeros_like(p, dtype=torch.float32), torch.zeros_like(p, dtype=torch.float32),
            torch.zeros((), device=p.device))


class FirstOrderSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.silu(x)

    @staticmethod
    def backward(ctx, dy):
        return torch.ops.aten.silu_backward.default(dy, ctx.saved_tensors[0])


def original_graph(outdir):
    outdir.mkdir(parents=True, exist_ok=False)
    model, data = init(2026), batch(2026, 0)
    # During tracing proxy tensors otherwise decompose the SiLU derivative.
    for layer in model.modules():
        if isinstance(layer, torch.nn.SiLU):
            layer.forward = FirstOrderSiLU.apply
    named = params(model)
    names = tuple(named)
    frozen = buffers(model)
    w = tuple(named.values())
    m, v, s = zip(*(slots(i, p, False) for i, p in enumerate(w)))
    lr = torch.tensor(1.e-4, device=DEVICE)

    def original(w, m, v, s, freq, pos, lr, data):
        state = dict(zip(names, w))
        state.update({"time_freqs": freq, "dit.pos_embed": pos})
        pred = torch.func.functional_call(model, state, data[:4], strict=True)
        loss = F.mse_loss(pred, data[4])
        g = torch.autograd.grad(loss, w)
        with torch.no_grad():
            new_w, new_m, new_v, new_s = ([p.detach().clone() for p in seq] for seq in (w, m, v, s))
            torch.optim._functional.adamw(new_w, list(g), new_m, new_v, [], new_s,
                    foreach=False, capturable=True, fused=False, amsgrad=False,
                    beta1=.9, beta2=.999, lr=lr, weight_decay=0., eps=1.e-8, maximize=False)
        return (new_w, new_m, new_v, new_s), pred, loss, freq, pos, lr

    args = (w, m, v, s, *frozen.values(), lr, data)
    from unittest.mock import patch
    with patch.object(torch.ops.aten.silu_backward.default, "decompose", return_value=NotImplemented):
        graph = make_fx(original)(*args)
    (outdir/"original_aten.py").write_text(graph.code)
    with torch.no_grad():
        arrays, pred, loss, freq, pos, replay_lr = graph(*args)
    got = snap(names, arrays, pred, loss, model, replay_lr)
    got.update({"buffer.time_freqs": freq, "buffer.pos_embed": pos})
    expected = Eager(2026, torch.float32).call(data)
    assert got.keys() == expected.keys()
    diff = {k: (t - expected[k]).abs().amax() for k, t in got.items()}
    errors = dict(zip(diff, torch.stack(list(diff.values())).tolist()))
    report = dict(operators=sum(n.op == "call_function" for n in graph.graph.nodes),
                  parameter_names=names, parameters=sum(p.numel() for p in w), checked=len(diff),
                  output_order=["weights", "m", "v", "steps", "prediction", "loss", "freq", "pos", "lr"],
                  nonzero={k: v for k, v in errors.items() if v != 0.})
    (outdir/"replay.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "parameter_names"})
    assert not report["nonzero"]


if __name__ == "__main__":
    original_graph(Path(sys.argv[1]))
