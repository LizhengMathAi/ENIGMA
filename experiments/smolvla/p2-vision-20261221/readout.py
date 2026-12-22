"""Eliminate masked columns in the visual / text readout before the value contraction."""

import json
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _row(P, M, Y, SM: tl.constexpr, N: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    b = tl.program_id(0) * R // 3600
    j = tl.arange(0, 32)
    values = ()
    high = tl.full((R, 32), -float("inf"), tl.float32)
    for s in tl.static_range(8):
        col = j + 32 * s
        valid = tl.load(M + b * SM + col, col < 240, other=False)
        z = tl.load(P + 240 * i[:, None] + col[None, :], col[None, :] < 240, 0.0)
        z = tl.where(valid[None, :], z * 0.125, -float("inf"))
        high = tl.maximum(high, z)
        values += (z,)
    top = tl.max(high, 1)
    total = tl.full((R, 32), 0.0, tl.float32)
    numbers = ()
    for s in tl.static_range(8):
        num = libdevice.exp(values[s] - top[:, None])
        total = total + num
        numbers += (num,)
    denom = tl.sum(total, 1)
    for s in tl.static_range(8):
        col = j + 32 * s
        tl.store(
            Y + i[:, None] * N + col[None, :], tl.div_rn(numbers[s], denom[:, None]), col[None, :] < N
        )
    if N > 256:
        for s in tl.static_range(8, 10):
            col = j + 32 * s
            tl.store(Y + i[:, None] * N + col[None, :], 0.0, col[None, :] < N)


def normalize(x, valid, n):
    assert x.is_contiguous() and valid.stride(1) == 1 and n in (241, 291)
    y = x.new_empty((*x.shape[:2], n), dtype=torch.bfloat16)
    _row[(x.shape[0] * 240 // 4,)](
        x, valid, y, valid.stride(0), n, 4, num_warps=4, enable_fp_fusion=False
    )
    return y


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2-batch-20261221"))
    from contractions import measure
    from frozen import _mask

    torch.manual_seed(107)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    b = int(sys.argv[1])
    raw = {}
    for n in (241, 291):
        z = torch.randn((b * 15, 240, 240), device="cuda") * 8
        valid = torch.rand((b, 291), device="cuda")[:, :240] > 0.18

        def orig():
            masked = z.new_empty(b * 15, 240, n)
            _mask[(b * 15 * 30,)](z, valid, masked, n, valid.stride(0))
            return masked.softmax(-1).bfloat16()

        a = orig()
        c = normalize(z, valid, n)
        raw[n] = dict(
            unequal=int((a.view(torch.int16) != c.view(torch.int16)).sum()),
            max_error=float((a - c).abs().max()),
            old=measure(orig),
            new=measure(lambda: normalize(z, valid, n)),
        )
        print(
            n,
            raw[n]["unequal"],
            raw[n]["max_error"],
            statistics.median(raw[n]["old"]),
            statistics.median(raw[n]["new"]),
        )
    Path(sys.argv[2]).write_text(json.dumps(raw, indent=2) + "\n")


if __name__ == "__main__":
    main()


def attend(q, k, v, rot, mask, n, group):
    from frozen import _project

    b = len(q)
    s, c = rot

    def pack(x, length, rotate):
        heads = x.shape[2] if group else 15
        out = x.new_empty((b * heads, length, 64), dtype=torch.float32 if rotate else torch.bfloat16)
        assert x.is_contiguous() and x.size(1) == 241 and x.size(-1) == 64 and b % 16 == 0
        if heads == 5:
            _kv[(b * heads * length // 8,)](
                x, s, c, out, s.stride(0) // 32, length, rotate, enable_fp_fusion=False
            )
            return out
        _project[(b * 15 * length // 8,)](
            x,
            s,
            c,
            out,
            s.stride(0) // 32,
            x.shape[2],
            length,
            15 // x.shape[2],
            rotate,
            enable_fp_fusion=False,
        )
        return out

    a = pack(q, 240, True)
    z = pack(k, 240, True)
    groups = z.shape[0]
    score = torch.bmm(a.view(groups, -1, 64), z.transpose(1, 2)).view(b * 15, 240, 240)
    p = normalize(score, mask[:, 240, :240], n)
    u = pack(v, n, False)
    y = torch.bmm(p.view(groups, -1, n), u).view(b, 15, 240, 64).transpose(1, 2).reshape(b, 240, 960)
    return torch.nn.functional.pad(y, (0, 0, 0, n - 240))[:, :241]


@triton.jit
def _scale(X, W, S, Y, LOW: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, 1024)
    idx = i[:, None] * 960 + j[None, :]
    x = tl.load(X + idx, j[None, :] < 960, 0.0).to(tl.float32)
    w = tl.load(W + j, j < 960, 0.0).to(tl.float32)
    s = tl.load(S + i)
    v = x * s[:, None]
    if LOW:
        v = v.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + idx, v * w[None, :], j[None, :] < 960)


def norm(layer, x):
    assert x.is_contiguous() and x.shape[-1] == 960 and layer.weight.dtype == torch.bfloat16
    inv = torch.rsqrt(x.float().square().mean(-1) + layer.variance_epsilon)
    y = x.new_empty(x.shape, dtype=torch.bfloat16)
    _scale[(x.numel() // 960 // 4,)](x, layer.weight, inv, y, x.dtype == torch.bfloat16, 4, num_warps=4)
    return y


@torch.no_grad()
def frozen(joint, p, mask, ids, fast, group):
    from partition import angles, finish

    p = p.detach().clone()
    p[:, -1] = 0
    b, n = p.shape[:2]
    assert n == 241 and ids.shape[1] == 291
    rot = angles(ids, 64)
    table = p.new_empty((b, 16, 2, 240, 5, 64), dtype=torch.bfloat16)
    for i, layer in enumerate(joint.get_vlm_model().text_model.layers):
        u = layer.self_attn
        h = (
            norm(layer.input_layernorm, p)
            if fast
            else layer.input_layernorm(p).to(u.q_proj.weight.dtype)
        )
        k = u.k_proj(h).view(b, n, 5, 64)
        v = u.v_proj(h).view(b, n, 5, 64)
        table[:, i, 0].copy_(k[:, :240])
        table[:, i, 1].copy_(v[:, :240])
        if i == 15:
            break
        q = u.q_proj(h).view(b, n, 15, 64)
        y = attend(q, k, v, rot, mask, 241 if i % 2 else 291, group)
        if not fast:
            p = finish(layer, p, y, True)
        else:
            o = u.o_proj(y)
            o += p
            m = layer.mlp
            x = norm(layer.post_attention_layernorm, o)
            p = m.down_proj(m.act_fn(m.gate_proj(x)) * m.up_proj(x))
            p += o
    return table


def install(joint, replay, fast, group):
    from partition import Frontier

    model = Frontier(joint)
    captured = None

    def forward(attention_mask, position_ids, inputs_embeds, past_key_values=None, use_cache=False):
        nonlocal captured
        if not joint.training or use_cache or past_key_values is not None:
            raise ValueError("Training only")
        p, x = inputs_embeds
        kv = frozen(joint, p, attention_mask, position_ids, fast, group)
        args = p[:, -1:].contiguous(), x, attention_mask, position_ids, kv
        if replay and captured is None:
            initial = tuple(v.detach().clone().requires_grad_(v.requires_grad) for v in args)
            captured = torch.cuda.make_graphed_callables(model, initial, num_warmup_iters=2)
        return [None, (captured or model)(*args)], None

    joint.forward = forward


@triton.jit
def _kv(X, S, C, Z, STRIDE: tl.constexpr, N: tl.constexpr, ROT: tl.constexpr):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = idx // 32
    d = idx % 32
    i = row % N
    head = (row // N) % 5
    b = row // (N * 5)
    start = ((b * 241 + i) * 5 + head) * 64 + d
    x = tl.load(X + start, i < 240, 0.0)
    y = tl.load(X + start + 32, i < 240, 0.0)
    if ROT:
        s = tl.load(S + (b * STRIDE + i) * 32 + d)
        c = tl.load(C + (b * STRIDE + i) * 32 + d)
        a = (x.to(tl.float32) * c - y.to(tl.float32) * s).to(tl.bfloat16)
        z = (y.to(tl.float32) * c + x.to(tl.float32) * s).to(tl.bfloat16)
        tl.store(Z + row * 64 + d, a.to(tl.float32))
        tl.store(Z + row * 64 + d + 32, z.to(tl.float32))
    else:
        tl.store(Z + row * 64 + d, x)
        tl.store(Z + row * 64 + d + 32, y)
