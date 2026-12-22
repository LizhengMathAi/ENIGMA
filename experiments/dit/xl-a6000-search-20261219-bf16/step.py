"""Packed update shared by the eager, compiled and reconstructed steps."""

from pathlib import Path
import hashlib, json, math, os, sys
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.func import functional_call
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

vendor = Path(__file__).resolve().parents[1] / "official-variants-20261215" / "vendor"
sys.path[:0] = [str(vendor / "timm_package"), str(vendor / "DiT")]
from models import DiT_models

# Bound by xl.py before the first update. Checkpoint loading may replace model.
model = draws = None

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
RATES = (8e-5, 1.1e-4, 3e-5, 6e-5, 1e-4)
BLOCK = 1024


class TrainingModel(torch.nn.Module):
    def forward(self, x, t, y, drop):
        m = self.dit
        x = m.x_embedder(x) + m.pos_embed
        phase = t[:, None].float() * self.time_freqs[None]
        t = m.t_embedder.mlp(torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1))
        y = m.y_embedder(y, self.training, force_drop_ids=drop)
        c = t + y
        for block in m.blocks:
            x = block(x, c)
        return m.unpatchify(m.final_layer(x, c))


def params(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def buffers(model):
    return {"buffer.time_freqs": model.time_freqs, "buffer.pos_embed": model.dit.pos_embed}


def save(path, d):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


@triton.jit
def _advance(step, rate, scale, divisor, n: tl.constexpr):
    i = tl.arange(0, 512)
    t = tl.load(step + i, i < n, 0.0) + 1.0
    c1 = -libdevice.expm1(t * (-0.10536051565782628))
    c2 = -libdevice.expm1(t * (-0.0010005003335835344))
    tl.store(step + i, t, i < n)
    tl.store(scale + i, tl.load(rate) / c1, i < n)
    tl.store(divisor + i, c2, i < n)


@triton.jit
def indexed(w, m, v, bases, desc, scale, divisor, B: tl.constexpr):
    t = tl.program_id(0)
    i = tl.load(desc + 3 * t)
    start = tl.load(desc + 3 * t + 1)
    j = tl.arange(0, B)
    a = tl.max_contiguous(tl.multiple_of(start, 16) + j, B)
    mask = j < tl.load(desc + 3 * t + 2)
    ptr = tl.load(bases + i).to(tl.pointer_type(tl.float32))
    d = tl.load(tl.multiple_of(ptr, 4) + a, mask, 0.0)
    x = tl.load(w + a, mask, 0.0)
    u = tl.load(m + a, mask, 0.0) * 0.9 + d * 0.1
    q = tl.load(v + a, mask, 0.0) * 0.999 + d * d * 0.001
    y = x - tl.load(scale + i) * u / (tl.sqrt(q / tl.load(divisor + i)) + 1.0e-8)
    tl.store(w + a, y, mask)
    tl.store(m + a, u, mask)
    tl.store(v + a, q, mask)


def trace(u):
    n = len(u.ps)

    def body(*args):
        net = dict(zip(u.named, args[:n], strict=True))
        out = functional_call(u.model, net, args[n : n + 4], strict=False)
        l = u.criterion(out, args[0 + n], args[n + 4])
        return out.detach(), l.detach(), *torch.autograd.grad(l, args[:n])

    with torch.enable_grad():
        graph = make_fx(body)(*u.ps, *u.inputs[:5])
    return graph


def shape(z):
    return tuple(z.meta["tensor_meta"].shape) if "tensor_meta" in z.meta else None


@triton.jit
def rank2(W, M, V, Left, Right, Scale, Div, Table, NC: tl.constexpr, BS: tl.constexpr):
    t = tl.program_id(0)
    i = tl.load(Table + 3 * t)
    off = tl.load(Table + 3 * t + 1)
    r = tl.load(Table + 3 * t + 2)
    ll = tl.load(Left + i).to(tl.pointer_type(tl.bfloat16))
    rr = tl.load(Right + i).to(tl.pointer_type(tl.bfloat16))
    j = tl.arange(0, BS)
    # Left and Right are contiguous [2,rows] and [2,columns]. Inner index is eliminated here.
    a = tl.max_contiguous(tl.multiple_of(off, 16) + j, BS)
    col = (r + j) % NC
    row = (r + j) // NC
    d = tl.load(ll + row).to(tl.float32) * tl.load(rr + col).to(tl.float32) + tl.load(
        ll + row + tl.load(Left + i + 291).to(tl.int32)
    ).to(tl.float32) * tl.load(rr + col + NC).to(tl.float32)
    d = d.to(tl.bfloat16).to(tl.float32)
    x = tl.load(W + a)
    m = tl.load(M + a) * 0.9 + d * 0.1
    v = tl.load(V + a) * 0.999 + d * d * 0.001
    y = x - tl.load(Scale + i) * m / (tl.sqrt(v / tl.load(Div + i)) + 1.0e-8)
    tl.store(W + a, y)
    tl.store(M + a, m)
    tl.store(V + a, v)


class Engine:
    def __init__(self, path, choices):
        if choices not in (["hf"], ["cache4"]):
            raise ValueError(choices)
        self.model = model(2026)
        for t in buffers(self.model).values():
            t.data = t.cuda()
        self.named = params(self.model)
        self.ps = list(self.named.values())
        n = len(self.ps)
        assert n == 291 and all(p.is_contiguous() for p in self.ps)
        self.num = sum(p.numel() for p in self.ps)
        sizes = [((p.numel() + 127) // 128) * 128 for p in self.ps]
        self.flat = torch.zeros((3, sum(sizes)), device="cuda")
        self.w, self.m, self.v = self.flat.unbind()
        self.grad = self.w[:0]
        self.steps = torch.zeros(n, device="cuda")
        self.inputs = draws(2026, 0)
        self.lr = self.inputs[-1]
        self.persist = {**buffers(self.model), "lr": self.lr}
        self.opt = {}

        if choices == ["hf"]:
            self.opt["fused"] = torch.optim.AdamW(
                self.ps, lr=self.lr, weight_decay=0.0, foreach=False, fused=True, capturable=True
            )
        self.spans = []
        desc = []
        offset = 0
        for i, (name, p) in enumerate(self.named.items()):
            num = p.numel()

            def view(x):
                return x[offset : offset + num].view_as(p)

            w, m, v = map(view, (self.w, self.m, self.v))
            g = None
            w.copy_(p.detach())
            p.data = w
            p.grad = g
            step = self.steps[i]
            for opt in self.opt.values():
                opt.state[p] = dict(exp_avg=m, exp_avg_sq=v, step=step)
            for key, t in zip(
                ("weight", "exp_avg", "exp_avg_sq", "optimizer_step"), (w, m, v, step)
            ):
                self.persist[name + "." + key] = t
            start = len(desc)
            for j in range(0, num, BLOCK):
                desc.append((i, offset + j, min(BLOCK, num - j)))
            self.spans.append((start, len(desc) - start))
            offset += sizes[i]
        assert len(self.persist) == 1167 and sum(d[2] for d in desc) == self.num
        self.ntiles = len(desc)

        self.desc = torch.tensor(desc, dtype=torch.int32, device="cuda")
        self.scale = torch.empty_like(self.steps)
        self.divisor = torch.empty_like(self.steps)

        self.fn = torch.compile(
            self.objective,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False},
        )
        self.address = {"indirect": torch.empty(len(self.ps), device="cuda", dtype=torch.int64)}
        self.path = path
        self.addr = {
            k: torch.empty((4, len(self.ps)), dtype=torch.long, device="cuda") for k in choices
        }
        self.fns = {}
        self.tables = {}
        self.owned = {}

    def run(self, k):
        for p in self.ps:
            p.grad = None
        if k == "hf":
            with torch.enable_grad():
                pred, loss = self.fn(*self.inputs[:5])
                loss.backward()
            self.opt["fused"].step()
            return pred.detach(), loss.detach()
        fn, shapes = self.fns[k]
        with torch.no_grad():
            res = iter(fn(*self.ps, *self.inputs[:5]))
        pred, loss = next(res), next(res)
        self.owned[k] = [
            (next(res).contiguous(), next(res).contiguous())
            if i in shapes
            else (next(res).contiguous(),)
            for i in range(len(self.ps))
        ]
        assert next(res, None) is None
        if not torch.cuda.is_current_stream_capturing():
            self.bind(k)
        _advance[(1,)](self.steps, self.lr, self.scale, self.divisor, len(self.ps))
        table = self.tables.get(k, self.desc)
        indexed[(len(table),)](
            self.w,
            self.m,
            self.v,
            self.addr[k][0],
            table,
            self.scale,
            self.divisor,
            BLOCK,
            num_warps=4,
        )
        return pred.detach(), loss.detach()
