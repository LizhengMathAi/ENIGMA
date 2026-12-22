"""Map normalized RGB directly onto the ordered patch contraction or its smaller halo."""

import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pull(X, Y, ORDER: tl.constexpr, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    batch = idx // 786432
    p = idx // 768 % 1024
    if ORDER == 0:
        c = idx % 768 // 256
        s = idx % 256
    else:
        c = idx % 3
        s = idx % 768 // 3
    i = p // 32 * 16 + s // 16
    j = p % 32 * 16 + s % 16
    v = tl.maximum((i + 1) // 2 - 1, 0)
    u = tl.maximum((j + 1) // 2 - 1, 0)
    x = tl.minimum(u + 1, 255)
    y = tl.minimum(v + 1, 255)
    wx = tl.where(j == 0, 0.0, tl.where(j % 2 == 0, 0.75, 0.25))
    wy = tl.where(i == 0, 0.0, tl.where(i % 2 == 0, 0.75, 0.25))
    off = (batch * 3 + c) * 65536
    a = tl.load(X + off + v * 256 + u)
    b = tl.load(X + off + v * 256 + x)
    d = tl.load(X + off + y * 256 + u)
    e = tl.load(X + off + y * 256 + x)
    hi = a + (b - a) * wx
    lo = d + (e - d) * wx
    r = hi + (lo - hi) * wy
    if ORDER == 2:
        off8 = (idx // 3) * 8
        tl.store(Y + off8 + c, r * 2.0 - 1.0)
        tl.store(Y + off8 + c + 3, 0.0)
        tl.store(Y + off8 + c + 6, 0.0, c < 2)
    else:
        tl.store(Y + idx, r * 2.0 - 1.0)


def pull(x, order):
    assert x.is_contiguous() and x.shape[1:] == (3, 256, 256) and x.dtype == torch.float32
    y = x.new_empty((len(x), 1024, 2048 if order == 2 else 768), dtype=torch.bfloat16)
    _pull[(len(x) * 3072,)](x, y, order, 256, enable_fp_fusion=False)
    return y


def fold(weight):
    # Relative source coordinates -1..8 for the sixteen interpolated outputs.
    i = torch.arange(16, device=weight.device, dtype=torch.float64)
    u = torch.arange(-1, 9, device=i.device)
    A = (1 - ((i[:, None] * 0.5 - 0.25) - u[None, :]).abs()).clamp_min(0)
    return A.T @ weight.double() @ A


def halo(x, w, b):
    z = F.pad(x * 2 - 1, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(z.to(w.dtype), w, b, stride=8).flatten(2).transpose(1, 2)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2-batch-20261221"))
    from contractions import measure
    from pixels import twice

    torch.manual_seed(1205)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.set_float32_matmul_precision("highest")
    n = int(sys.argv[1])
    x = torch.randint(256, (n, 3, 256, 256), device="cuda", dtype=torch.uint8).float() / 255
    w = torch.randn(768, 3, 16, 16, device="cuda").mul_(0.02).bfloat16()
    b = torch.randn(768, device="cuda").mul_(0.02).bfloat16()

    def baseline():
        return F.conv2d(twice(x, 4), w, b, stride=16).flatten(2).transpose(1, 2)

    ref = baseline()
    out = dict(batch=n, raw={})

    def record(label, fn):
        y = fn()
        row = dict(
            unequal=int((y.view(torch.int16) != ref.view(torch.int16)).sum()),
            max_error=float((y - ref).abs().max()),
            times=measure(fn),
        )
        row["ms"] = statistics.median(row["times"])
        print(label, row, flush=True)
        out["raw"][label] = row

    record("previous", baseline)
    hw = fold(w)
    a = x[:1].double()
    t = F.interpolate(a, scale_factor=2, mode="bilinear", align_corners=False)
    original = F.conv2d(2 * t - 1, w.double(), b.double(), stride=16).flatten(2).transpose(1, 2)
    out["halo_fp64_max"] = float((original - halo(a, hw, b.double())).abs().max())
    print("double", out["halo_fp64_max"], flush=True)
    hw = hw.bfloat16()
    record("halo", lambda: halo(x, hw, b))
    for code in range(2):
        flat = (w if code == 0 else w.permute(0, 2, 3, 1)).reshape(768, 768).contiguous()
        p = pull(x, code)
        roundtrip = (
            p.view(n, 32, 32, 3, 16, 16).permute(0, 3, 1, 4, 2, 5)
            if code == 0
            else p.view(n, 32, 32, 16, 16, 3).permute(0, 5, 1, 3, 2, 4)
        )
        assert torch.equal(roundtrip.reshape(n, 3, 512, 512), twice(x, 4))
        record(f"packed{code}", lambda: F.linear(pull(x, code), flat, b))
        record(f"packed{code}_bias", lambda: F.linear(pull(x, code), flat) + b)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()


def install_grid(policy, channels=8, tile=0, scatter=False):
    joint = policy.model.vlm_with_expert
    vlm = joint.get_vlm_model()
    vision = vlm.vision_model
    emb = vision.embeddings
    proj = emb.patch_embedding
    conn = vlm.connector
    assert proj.weight.shape == (768, 3, 16, 16) and proj.stride == (16, 16)
    assert not vision.training and not conn.training and conn.scale_factor == 4
    assert vision.config._attn_implementation == "sdpa"
    w = F.pad(proj.weight.permute(0, 2, 3, 1), (0, channels - 3)).reshape(768, -1).contiguous()
    pos = emb.position_embedding.weight
    assert pos.shape == (1024, 768)

    def raw(batch):
        keys = policy.config.image_features
        xs = [batch[k] for k in keys]
        masks = [
            batch[k + "_padding_mask"].bool()
            if k + "_padding_mask" in batch
            else torch.ones(len(x), device=x.device, dtype=torch.bool)
            for x, k in zip(xs, keys, strict=True)
        ]
        return xs, masks

    def row(x):
        n = len(x)
        if scatter:
            assert channels == 8
            a = pull(x, 2)
        else:
            a = F.pad(pull(x, 1).view(n, 1024, 256, 3), (0, channels - 3))
        # Preserve the contraction / bias rounding point, then the upstream residual strides.
        y = F.linear(a.view(n, 1024, -1), w) + proj.bias
        h = (y + pos).transpose(1, 2).contiguous().transpose(1, 2)
        h = vision.encoder(inputs_embeds=h, attention_mask=None).last_hidden_state
        z = vision.post_layernorm(h)
        packed = z.view(n, 8, 4, 8, 4, 768).permute(0, 1, 3, 2, 4, 5).reshape(n, 64, -1)
        return conn.modality_projection(packed)

    @torch.no_grad()
    def embed(x):
        if x.requires_grad or vision.training or conn.training:
            raise ValueError("Only frozen vision is supported")
        if tile:
            assert len(x) % tile == 0
            return torch.cat([row(t) for t in x.split(tile)], 0)
        return row(x)

    policy.prepare_images = raw
    joint.embed_image = embed
