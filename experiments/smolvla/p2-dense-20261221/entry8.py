"""Use one 8-lane RGB orbit per patch position. Preserve the two BF16 additions into the carry."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from base8 import pull


@triton.jit
def _pixel(X, Y, M: tl.constexpr):
    s = tl.program_id(0) * M + tl.arange(0, M)
    patch = s // 256
    r = patch // 32 % 32 * 16 + s // 16 % 16
    c = patch % 32 * 16 + s % 16
    u = tl.maximum((r + 1) // 2 - 1, 0)
    v = tl.maximum((c + 1) // 2 - 1, 0)
    i = tl.minimum(u + 1, 255)
    j = tl.minimum(v + 1, 255)
    wr = tl.where(r == 0, 0.0, tl.where(r % 2 == 0, 0.75, 0.25))
    wc = tl.where(c == 0, 0.0, tl.where(c % 2 == 0, 0.75, 0.25))
    rgb = ()
    for h in tl.static_range(3):
        p = X + ((patch // 1024) * 3 + h) * 65536
        a = tl.load(p + u * 256 + v)
        b = tl.load(p + u * 256 + j)
        d = tl.load(p + i * 256 + v)
        e = tl.load(p + i * 256 + j)
        hi = a + (b - a) * wc
        lo = d + (e - d) * wc
        val = (hi + (lo - hi) * wr) * 2.0 - 1.0
        rgb += (val.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32),)
    r0 = rgb[0] | (rgb[1] << 16)
    t = tl.arange(0, 4)[None, :]
    tl.store(
        Y + s[:, None] * 4 + t, tl.where(t == 0, r0[:, None], tl.where(t == 1, rgb[2][:, None], 0))
    )


def gather(x, m=128):
    y = x.new_empty((len(x), 1024, 2048), dtype=torch.bfloat16)
    _pixel[(y.numel() // (8 * m),)](x, y.view(torch.uint32), m, num_warps=4, enable_fp_fusion=False)
    return y


@triton.jit
def _residual(X, B, E, Y, T: tl.constexpr, D: tl.constexpr):
    i = tl.program_id(0) * T + tl.arange(0, T)
    d = tl.program_id(1) * D + tl.arange(0, D)
    z = tl.load(X + i[:, None] * 768 + d[None, :]).to(tl.float32)
    a = tl.load(B + d).to(tl.float32)
    u = tl.load(E + (i[:, None] % 1024) * 768 + d[None, :]).to(tl.float32)
    r = (z + a[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + (i[:, None] // 1024 * 768 + d[None, :]) * 1024 + (i[:, None] % 1024), r + u)


def combine(x, a, e, t=32, d=64):
    y = x.new_empty((len(x), 768, 1024))
    _residual[(len(x) * 1024 // t, 768 // d)](x, a, e, y, t, d, num_warps=4)
    return y.mT


def front(net):
    joint = net.model.vlm_with_expert
    root = joint.get_vlm_model()
    model = root.vision_model
    emb = model.embeddings
    w = F.pad(emb.patch_embedding.weight.permute(0, 2, 3, 1), (0, 5)).reshape(768, 2048).contiguous()
    return model, w, emb.patch_embedding.bias, emb.position_embedding.weight, root.connector


def raw(x, w, a, p):
    z = F.pad(pull(x, 1).view(len(x), 1024, 256, 3), (0, 5))
    y = F.linear(z.view(len(x), 1024, -1), w) + a
    return (y + p).mT.contiguous().mT


def optimized(x, w, a, p):
    return combine(F.linear(gather(x), w), a, p)


def install_entry(net, plan):
    model, w, a, p, conn = front(net)
    enc = model.encoder
    if plan == "both":
        # Force only the last consumer to ask for a contiguous tensor.
        def path(h):
            for m in enc.layers:
                h = m(h, None)
            return h.contiguous()

        encoder = torch.compile(path, fullgraph=True, dynamic=False)
    else:

        def encoder(h):
            return enc(inputs_embeds=h, attention_mask=None).last_hidden_state

    begin = optimized
    if plan in ("matched", "down"):
        from matched import mat

        def begin(x, w, a, p):
            return combine(mat(gather(x), w), a, p)

    @torch.no_grad()
    def image(x):
        h = encoder(begin(x, w, a, p))
        z = model.post_layernorm(h)
        y = z.view(len(x), 8, 4, 8, 4, 768).permute(0, 1, 3, 2, 4, 5).reshape(len(x), 64, -1)
        return conn.modality_projection(y)

    net.model.vlm_with_expert.embed_image = image
