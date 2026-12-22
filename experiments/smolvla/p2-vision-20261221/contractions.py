"""Screen contraction schedules on a single camera, separately from the full update."""

import json
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _expand(
    X, W, B, Y, M: tl.constexpr, A: tl.constexpr, C: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr
):
    pid = tl.program_id(0)
    row = (pid // (GROUP * (3072 // C))) * GROUP + pid % GROUP
    col = (pid // GROUP) % (3072 // C)
    i = row * A + tl.arange(0, A)
    j = col * C + tl.arange(0, C)
    k = tl.arange(0, K)
    acc = tl.full((A, C), 0, tl.float32)
    for tile in range(768 // K):
        x = tl.load(X + i[:, None] * 768 + (k[None, :] + tile * K))
        w = tl.load(W + j[:, None] * 768 + (k[None, :] + tile * K))
        acc = tl.dot(x, tl.trans(w), acc)
    bias = tl.load(B + j).to(tl.float32)
    z = acc.to(tl.bfloat16).to(tl.float32) + bias[None, :]
    g = (z * 0.5) * (1.0 + libdevice.tanh((z + (z * z * z) * 0.044715) * 0.7978845608028654))
    tl.store(Y + i[:, None] * 3072 + j[None, :], g)


def expand(x, w, b, cfg):
    m = x.numel() // 768
    a, c, k, group, n, s = cfg
    assert m % (a * group) == 3072 % c == 768 % k == 0
    y = x.new_empty((*x.shape[:-1], 3072))
    _expand[(m // a * (3072 // c),)](x, w, b, y, m, a, c, k, group, num_warps=n, num_stages=s)
    return y


def measure(f):
    for _ in range(3):
        f()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
    events[0].record()
    for e in events[1:]:
        f()
        e.record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b) for a, b in zip(events, events[1:])]


def main():
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.manual_seed(758)
    b = int(sys.argv[1])
    m = b * 1024

    def draw(*s):
        return torch.randn(s, device="cuda", dtype=torch.bfloat16)

    x = draw(m, 768)
    result = dict(batch=b, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), raw={})

    def record(name, fn, ref=None):
        row = {}
        try:
            y = fn()
            if ref is not None:
                row["unequal"] = int((y.view(torch.int16) != ref.view(torch.int16)).sum())
            row["times_ms"] = measure(fn)
            row["median"] = statistics.median(row["times_ms"])
        except triton.runtime.errors.OutOfResources as e:
            row["error"] = str(e)
        print(name, row.get("median"), row.get("unequal"), row.get("error", ""), flush=True)
        result["raw"][name] = row
        Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")

    q, k, v = [draw(b, 1024, 12, 64).transpose(1, 2) for _ in range(3)]
    record("attention", lambda: F.scaled_dot_product_attention(q, k, v))
    for d, e in [(768, 768), (768, 2304), (3072, 768), (768, 3072)]:
        a = x if d == 768 else draw(m, d)
        w = draw(e, d) * 0.02
        t = w.T.contiguous()
        bias = draw(e) * 0.02
        label = f"{d}x{e}"
        ref = a @ w.T
        record(label, lambda: a @ w.T)
        record(label + "-T", lambda: a @ t, ref)
        record(label + "-bias", lambda: F.linear(a, w, bias))
    ref = F.gelu((ref.float() + bias.float()), approximate="tanh").bfloat16()

    def orig(x, w, b):
        return F.gelu(F.linear(x, w, b), approximate="tanh")

    compiled = torch.compile(orig, fullgraph=True, dynamic=False)
    expected = compiled(x, w, bias)
    record("gelu_inductor", lambda: compiled(x, w, bias), ref)
    for shape in [
        (128, 128, 32, 4, 3),
        (128, 128, 32, 8, 3),
        (128, 256, 32, 8, 3),
        (128, 64, 32, 4, 4),
        (64, 128, 32, 4, 4),
        (64, 128, 64, 4, 3),
        (64, 256, 32, 4, 3),
        (128, 128, 64, 4, 2),
        (128, 128, 32, 4, 4),
        (128, 128, 32, 4, 5),
    ]:
        for group in [1, 8]:
            cfg = (*shape[:3], group, *shape[3:])
            record(str(cfg), lambda: expand(x, w, bias, cfg), expected)


if __name__ == "__main__":
    main()
