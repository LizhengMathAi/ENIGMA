"""Exact rematerializations targeted at the pinned AOT tape for one 1008-square image."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from sam3.model.vitdet import window_partition
from rotate import Rotated


@triton.jit
def _expand(x, y, block: tl.constexpr):
    # 5184 * 4736 is a multiple of 1024.
    i = tl.program_id(0) * block + tl.arange(0, block)
    u = tl.load(x + i).to(tl.float32)
    tl.store(y + i, (u * 0.5) * (1.0 + libdevice.erf(u * 0.7071067811865476)))


def activated(x):
    assert x.is_contiguous() and x.shape == (5184, 4736)
    y = torch.empty_like(x)
    _expand[(x.numel() // 1024,)](x, y, 1024)
    return y


class Tape:
    def __init__(self, block, mode, verify=False):
        self.b = block
        self.mode = mode
        self.verify = verify
        self.data = {}
        self.cached = {}
        self.count = 0
        self.rot = 0
        self.checks = 0
        self.versions = tuple(p._version for p in block.parameters())

    def record(self, base, inc):
        assert base.dtype == torch.float32 and inc.dtype == torch.bfloat16
        self.anchor = (base.detach(), inc.detach())

    def residual(self):
        base, inc = self.anchor
        return base + inc

    def normalized(self, key):
        x = self.data[key] if key in self.data else self.residual()
        if x.dtype == torch.bfloat16:
            return x
        if key == "a":
            x = self.b.norm1(x)
            if self.b.window_size:
                x, _ = window_partition(x, self.b.window_size)
        else:
            x = self.b.norm2(x)
        return x.reshape(5184, 1024).bfloat16()

    def recover(self, key):
        if key in self.cached:
            return self.cached.pop(key)
        b = self.b
        if key in ("a", "m"):
            return self.normalized(key)
        if key in ("q", "k", "v"):
            h = b.attn
            f = h.qkv
            x = self.normalized("a")
            dims = (9, 576) if b.window_size else (1, 5184)
            z = torch.addmm(f.bias.bfloat16(), x, f.weight.bfloat16().t()).view(*dims, 3072)
            self.cached.update(zip(("q", "k", "v"), Rotated.apply(z, h.freqs_cis, 0, 0)))
            return self.cached.pop(key)
        if key in ("pre", "post"):
            if self.mode == "post":
                return activated(self.data["pre"])
            w = b.mlp.fc1
            z = torch.addmm(w.bias.bfloat16(), self.normalized("m"), w.weight.bfloat16().t())
            self.cached["pre"] = z
            self.cached["post"] = activated(z)
            return self.cached.pop(key)
        if key == "wa":
            return b.attn.qkv.weight.bfloat16().t()
        if key == "wo":
            return b.attn.proj.weight.bfloat16().t()
        if key == "w1":
            return b.mlp.fc1.weight.bfloat16()
        if key == "w2":
            return b.mlp.fc2.weight.bfloat16()
        raise ValueError(key)

    def pack(self, t):
        u = t.detach()
        if t.numel() < 500000:
            return u
        shape = tuple(t.shape)
        a = t.grad_fn
        name = type(a).__name__
        delta = self.mode.startswith("delta")
        tight = self.mode == "tight" or delta
        attn = self.mode == "both" or tight
        if shape == (1, 72, 72, 1024) and t.dtype == torch.float32:
            if tight:
                k = "a" if self.b._factors[0] is not None and "a" not in self.data else "m"
                if delta and k == "m" and hasattr(self, "anchor"):
                    if self.verify:
                        assert torch.equal(u.view(torch.int32), self.residual().view(torch.int32))
                        self.checks += 1
                    return "middle"
                self.data[k] = u
            return u
        if t.dtype != torch.bfloat16:
            return u
        if name == "RotatedBackward":
            if not attn:
                if t.stride(2) == 3072:
                    return u.transpose(1, 2).contiguous().transpose(1, 2)
                return u
            assert t.storage_offset() in (0, 5184 * 1024, 2048)
            key = {0: "q", 5184 * 1024: "k", 2048: "v"}[t.storage_offset()]
            self.rot += 1
        elif shape == (5184, 1024) and name in ("ViewBackward0", "NoneType"):
            key = "a" if name == "ViewBackward0" else "m"
            if key == "a" and self.rot:
                return u
            if not tight or self.mode == "deltaAM" or self.mode == "deltaA" and key == "a":
                self.data[key] = u
                return u
        elif shape == (5184, 4736):
            self.count += 1
            key = "pre" if self.count == 1 else "post"
            if self.mode == "pack":
                return u
            if self.mode == "post" and self.count == 1:
                self.data[key] = u
                return u
        elif tight and shape in ((1024, 3072), (1024, 1024), (4736, 1024), (1024, 4736)):
            key = {(1024, 3072): "wa", (1024, 1024): "wo", (4736, 1024): "w1", (1024, 4736): "w2"}[
                shape
            ]
        else:
            return u
        if self.verify:
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                v = self.recover(key)
                assert torch.equal(u.view(torch.int16), v.view(torch.int16)), (key, int((v != u).sum()))
            self.checks += 1
        return key

    def unpack(self, value):
        if not isinstance(value, str):
            return value
        if not self.cached:
            assert self.versions == tuple(p._version for p in self.b.parameters())
        with torch.no_grad():
            return self.residual() if value == "middle" else self.recover(value)


def install(tr, trunk, mode):
    verify = mode in ("prove", "deltaProof")
    clear = mode == "release"
    if clear:
        mode = "tight"
    if verify:
        mode = "deltaAM" if mode == "deltaProof" else "tight"
        tr.tape_checks = []

    def wrap(b, kind):
        original = b.forward
        assert hasattr(b, "_ordinary")

        def f(x):
            tape = Tape(b, kind, verify)
            if kind.startswith("delta"):
                b._record = tape.record
            try:
                with torch.autograd.graph.saved_tensors_hooks(tape.pack, tape.unpack):
                    out = original(x)
            finally:
                if hasattr(b, "_record"):
                    del b._record
            if clear:
                torch.clear_autocast_cache()
            if verify:
                assert not tape.cached
                tr.tape_checks.append(tape.checks)
            return out

        b.forward = f

    for j, block in enumerate(trunk.blocks):
        kind = ("deltaA" if j < 4 else "deltaAM") if mode == "budget" else mode
        wrap(block, kind)
