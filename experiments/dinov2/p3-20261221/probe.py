"""Check native CUDA reproducibility and deterministic interpolation separately."""

import torch
import torch.nn.functional as F
import time
import json
import sys
import os
from pathlib import Path


def sample(s):
    torch.manual_seed(7321 + s)
    p = (s + 13) // 14
    z = torch.randn((2, 150, p, p), device="cuda")
    y = torch.randint(0, 150, (2, s, s), device="cuda")
    y[:, :, ::11] = 255
    return z, y


def stats(x, u):
    delta = (x - u).double()
    return dict(
        diff=(x != u).sum().item(),
        maximum=delta.abs().max().item(),
        relative=(delta.norm() / u.double().norm()).item(),
    )


def measure(fn, n=3):
    a = fn()
    del a
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(n):
        t = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
        if i != n - 1:
            del result
    return dict(ms=ts, allocated=torch.cuda.max_memory_allocated()), result


def default(z, y):
    x = z.detach().requires_grad_()
    h = F.interpolate(x, y.shape[-2:], mode="bilinear", align_corners=False)
    a = F.cross_entropy(h, y, ignore_index=255, reduction="none").mean()
    return a.detach(), torch.autograd.grad(a, x)[0]


def main(s, path):
    z, y = sample(s)
    p = (s + 13) // 14
    raw = dict(side=s, gpu=os.environ["CUDA_VISIBLE_DEVICES"], tests={})
    for mode in ("native", "native2", "det", "det2"):
        torch.use_deterministic_algorithms(mode.startswith("det"))
        try:
            r, (loss, grad) = measure(lambda: default(z, y), 2)
            if not mode.endswith("2"):
                ref = grad
            r.update(loss=loss.item(), **stats(grad, ref))
        except torch.cuda.OutOfMemoryError:
            r = dict(oom=True)
        print(mode, r, flush=True)
        raw["tests"][mode] = r
        path.write_text(json.dumps(raw, indent=2) + "\n")
    torch.use_deterministic_algorithms(False)
    q = torch.randn(2, p * p + 1, 3, 12, 64, device="cuda")
    k = [t.transpose(1, 2) for t in q.unbind(2)]
    raw["sdpa"], _ = measure(lambda: F.scaled_dot_product_attention(*k))
    print("sdpa", raw["sdpa"])
    path.write_text(json.dumps(raw, indent=2) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
