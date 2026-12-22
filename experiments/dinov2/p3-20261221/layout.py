"""Same full key range for every query. Only the order and storage of free indices change."""

import os
import sys
import json
from pathlib import Path
from statistics import median
import torch
import torch.nn.functional as F
from probe import measure, stats
from body import setup


def matrix(z, order, group):
    b, n, _ = z.shape
    q, k, v = [a.transpose(1, 2) for a in z.view(b, n, 3, 12, 64).unbind(2)]
    if order == "kv":
        k, v = k.contiguous(), v.contiguous()
    if order == "copy":
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if order == "tokens":
        q, k, v = [a.transpose(1, 2).contiguous().transpose(1, 2) for a in (q, k, v)]
    if order == "pack":
        q, k, v = z.view(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).contiguous().unbind()
    if order == "pair":
        k, v = z.view(b, n, 3, 12, 64)[:, :, 1:].permute(2, 0, 3, 1, 4).contiguous().unbind()
    if not group:
        h = F.scaled_dot_product_attention(q, k, v)
        return h.transpose(1, 2).contiguous().view(b, n, 768)
    out = z.new_empty((b, n, 12, 64))
    if group > 0:
        for i in range(0, n, group):
            out[:, i : i + group].copy_(
                F.scaled_dot_product_attention(q[:, :, i : i + group], k, v).transpose(1, 2)
            )
    else:
        for i in range(0, 12, -group):
            out[:, :, i : i - group].copy_(
                F.scaled_dot_product_attention(
                    q[:, i : i - group], k[:, i : i - group], v[:, i : i - group]
                ).transpose(1, 2)
            )
    return out.view(b, n, 768)


def spec(z):
    q, k, v = [a.transpose(1, 2).double() for a in z.view(len(z), z.shape[1], 3, 12, 64).unbind(2)]
    q = q[:, :, :32]
    return ((q @ k.mT / 8).softmax(-1) @ v).transpose(1, 2).reshape(len(q), 32, 768)


def rows(s):
    setup()
    torch.manual_seed(603 + s)
    return torch.randn((2, ((s + 13) // 14) ** 2 + 1, 2304), device="cuda")


@torch.no_grad()
def main(s, dst):
    z = rows(s)
    obj = dict(side=s, gpu=os.environ["CUDA_VISIBLE_DEVICES"], runs={})
    target = spec(z)
    ref = matrix(z, "plain", 0)
    for name in ("plain", "kv", "copy", "tokens", "pair", "pack", "again"):
        for size in (0, 512, 2048, 4096, -2, -4) if name in ("plain", "pack") else (0,):
            t, a = measure(lambda: matrix(z, name, size))
            t.update(stats(a, ref))
            t["oracle"] = stats(a[:, :32].double(), target)
            obj["runs"][name + str(size)] = t
            print(name, size, median(t["ms"]), t["diff"], t["oracle"]["relative"], flush=True)
            dst.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
            del a


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
