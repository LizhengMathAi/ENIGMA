"""One spatial producer shared by two prompts, two resolutions and their adjoints."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pair(X, Y, Z, D, U, V, W: tl.constexpr, SECOND: tl.constexpr, BACK: tl.constexpr, N: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    low = i
    a = (i // W) * 4 * W + 2 * (i % W)
    if BACK:
        g0 = tl.load(D + a)
        g1 = tl.load(D + a + 4 * N)
        g2 = tl.load(D + a + 1)
        g3 = tl.load(D + a + 1 + 4 * N)
        g4 = tl.load(D + a + 2 * W)
        g5 = tl.load(D + a + 2 * W + 4 * N)
        g6 = tl.load(D + a + 2 * W + 1)
        g7 = tl.load(D + a + 2 * W + 1 + 4 * N)
        tl.store(U + a, g0.to(tl.float32) + g1.to(tl.float32))
        tl.store(U + a + 1, g2.to(tl.float32) + g3.to(tl.float32))
        tl.store(U + a + 2 * W, g4.to(tl.float32) + g5.to(tl.float32))
        tl.store(U + a + 2 * W + 1, g6.to(tl.float32) + g7.to(tl.float32))
        tl.store(
            V + low, ((g0.to(tl.float32) + g2.to(tl.float32)) + g4.to(tl.float32)) + g6.to(tl.float32)
        )
        tl.store(
            V + low + N,
            ((g1.to(tl.float32) + g3.to(tl.float32)) + g5.to(tl.float32)) + g7.to(tl.float32),
        )
    else:
        for j in tl.static_range(2):
            b = tl.load(Y + low + j * N).to(tl.float32)
            for k in tl.static_range(4):
                t = a + (k // 2) * 2 * W + k % 2
                tl.store(Z + t + j * 4 * N, tl.load(X + t).to(tl.float32) + b)


class Fan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, kind):
        assert x.size(0) == 1 and y.size(0) == 2 and x.size(1) == y.size(1) == 256
        w = y.size(-1)
        assert y.size(-2) == w and x.shape[-2:] == (2 * w, 2 * w)
        ctx.info = (x.dtype, y.dtype, w, kind)
        if kind == "sum":
            return x + torch.nn.functional.interpolate(y, scale_factor=2, mode="nearest")
        z = x.new_empty((2, *x.shape[1:]), dtype=torch.promote_types(x.dtype, y.dtype))
        _pair[(w * w,)](
            x.contiguous(), y.contiguous(), z, None, None, None, w, False, False, 256 * w * w
        )
        return z

    @staticmethod
    def backward(ctx, g):
        d1, d2, w, kind = ctx.info
        if kind == "sum":
            dy = torch.ops.aten.upsample_nearest2d_backward(
                g.to(d2), [w * 2, w * 2], [2, 256, w, w], 2.0, 2.0
            )
            return (g[0:1] + g[1:]).to(d1), dy, None
        u = g.new_empty(1, 256, w * 2, w * 2, dtype=d1)
        v = g.new_empty(2, 256, w, w, dtype=d2)
        _pair[(w * w,)](
            None, None, None, g.contiguous(), u, v, w, False, True, 256 * w * w, enable_fp_fusion=False
        )
        return u, v, None


def install(tr, kind):
    head = tr.model.module.segmentation_head
    m = head.pixel_decoder
    assert (
        head.use_encoder_inputs
        and not head.act_ckpt
        and m.interpolation_mode == "nearest"
        and not m.shared_conv
    )

    def embed(backbone_feats, image_ids, encoder_hidden_states):
        assert len(backbone_feats) == 3 and backbone_feats[-1].shape == (1, 256, 72, 72)
        low = encoder_hidden_states.permute(1, 2, 0).reshape(-1, 256, 72, 72)
        return m([*backbone_feats[:-1], low])

    head._embed_pixels = embed
    if kind == "noClone":
        return

    def call(backbone_feats):
        y = backbone_feats[-1]
        for i, x in enumerate(backbone_feats[-2::-1]):
            z = Fan.apply(x, y, kind)
            y = torch.nn.functional.relu(m.norms[i](m.conv_layers[i](z)))
        return y

    m.forward = call
