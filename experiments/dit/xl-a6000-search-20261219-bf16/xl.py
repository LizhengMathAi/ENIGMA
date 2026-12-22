"""Model, seeded draws and learned-range variance objective."""

import functools
import numpy as np
import step as ref
from step import (
    Path,
    torch,
    os,
    math,
    json,
    hashlib,
    params,
    buffers,
    RATES,
    TrainingModel,
    DiT_models,
)
from longsum import Panels

HERE = Path(__file__).resolve().parent
CACHE = Path(os.getenv("DIT_CACHE", Path.home() / ".cache/gradient-agent"))
ref.VARIANT = "DiT-XL/2"


class XL(TrainingModel):
    def forward(self, x, t, y, drop):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = super().forward(x, t, y, drop)
        return out.float()

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.dit = DiT_models["DiT-XL/2"](input_size=32, learn_sigma=True)
        half = self.dit.t_embedder.frequency_embedding_size // 2
        self.register_buffer(
            "time_freqs",
            torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half),
            persistent=False,
        )


def make(seed):
    torch.manual_seed(seed)
    return XL().train()


ref.model = make


@functools.lru_cache(None)
def images():
    z = torch.load(CACHE / "xl256-latents.pt", weights_only=True)
    meta = json.loads((HERE / "images.json").read_text())
    assert hashlib.sha256(z.numpy().tobytes()).hexdigest() == meta["sha"]
    return z, torch.tensor([p["label"] for p in meta["samples"]])


def inputs(seed, j):
    gen = torch.Generator().manual_seed(seed * 1000 + j)
    start = (seed - 2026) * 14 if seed <= 2028 else 28
    idx = [start + 2 * j, start + 2 * j + 1]
    z, labels = images()
    z = z[idx]
    y = labels[idx]
    t = torch.randint(1, 1000, (2,), generator=gen)
    drop = (torch.rand(2, generator=gen) < 0.1).long()
    noise = torch.randn(z.shape, generator=gen)
    beta = np.linspace(1.0e-4, 0.02, 1000, dtype=np.float64)
    a = 1 - beta
    ab = np.cumprod(a)
    prev = np.append(1.0, ab[:-1])
    var = beta * (1 - prev) / (1 - ab)

    def get(v):
        return torch.from_numpy(v)[t].float()[:, None, None, None]

    xt = get(np.sqrt(ab)) * z + get(np.sqrt(1 - ab)) * noise
    c1 = get(beta * np.sqrt(prev) / (1 - ab))
    c2 = get((1 - prev) * np.sqrt(a) / (1 - ab))
    b1 = get(np.sqrt(1 / ab))
    b2 = get(np.sqrt(1 / ab - 1))
    lo = get(np.log(np.append(var[1], var[1:])))
    hi = get(np.log(beta))
    aux = torch.cat([noise, z] + [s.expand(-1, 1, 32, 32) for s in [c1, c2, b1, b2, lo, hi]], dim=1)
    return (xt, t, y, drop, aux, torch.tensor(RATES[j % 5])), z, noise


def draw(seed, j):
    return tuple(x.cuda() for x in inputs(seed, j)[0])


ref.draws = draw


def objective(pred, xt, aux):
    # For t>0 the variance bound is KL. Stop the variance term at the noise prediction.
    eps, v = pred.chunk(2, 1)
    noise, z = aux[:, :4], aux[:, 4:8]
    c1, c2, b1, b2, lo, hi = aux[:, 8:, :1, :1].split(1, dim=1)
    estimate = b1 * xt - b2 * eps.detach()
    true = c1 * z + c2 * xt
    mean = c1 * estimate + c2 * xt
    f = (v + 1.0) * 0.5
    lv = f * hi + (1 - f) * lo
    kl = 0.5 * (-1.0 + lv - lo + torch.exp(lo - lv) + (true - mean).square() * torch.exp(-lv))
    return ((eps - noise).square().mean((1, 2, 3)) + kl.mean((1, 2, 3)) / math.log(2.0)).mean()


class Trial(Panels):
    criterion = staticmethod(objective)

    def objective(self, x, t, y, drop, aux):
        out = self.model(x, t, y, drop)
        return out, objective(out, x, aux)


@torch.no_grad()
def reset(u, init):
    u.w.copy_(init)
    u.m.zero_()
    u.v.zero_()
    u.steps.zero_()
