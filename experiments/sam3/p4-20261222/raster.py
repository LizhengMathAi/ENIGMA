"""Exploit the exact two-axis sum in the 2-D position bias of the pinned trainer."""

from types import MethodType
import torch
from sam3.model.decoder import box_cxcywh_to_xyxy


def raster(y, x):
    return (
        y.permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        + x.permute(0, 3, 1, 2).contiguous().unsqueeze(-2)
    ).flatten(-2)


class Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, x):
        ctx.height = y.shape[-2]
        ctx.width = x.shape[-2]
        return raster(y, x)

    @staticmethod
    def backward(ctx, g):
        # Re-expose the same strides to the original axis reductions.
        v = g.permute(0, 2, 3, 1).unflatten(2, (ctx.height, ctx.width))
        return v.sum(3, keepdim=True).squeeze(3), v.sum(2, keepdim=True).squeeze(2)


def install(tr, mode):
    dec = tr.model.module.transformer.decoder
    assert dec.boxRPB == "log" and len(dec.layers) == 6
    original = dec._get_rpb_matrix
    bank = []
    tr.sides = []

    def expand(self, reference_boxes, feat_size):
        if not self.training:
            return original(reference_boxes, feat_size)
        if self.compilable_cord_cache is None:
            self.compilable_cord_cache = self._get_coords(*feat_size, reference_boxes.device)
            self.compilable_stored_size = feat_size
        assert self.compilable_stored_size == feat_size
        cy, cx = self.compilable_cord_cache
        boxes = box_cxcywh_to_xyxy(reference_boxes).transpose(0, 1)

        def distances(c, offset):
            r = c.view(1, -1, 1) - boxes.reshape(-1, 1, 4)[:, :, offset:4:2]
            r = r.view(*boxes.shape[:2], -1, 2) * 8
            return torch.sign(r) * torch.log2(torch.abs(r) + 1.0) / 3.0

        x = self.boxRPB_embed_x(x=distances(cx, 0))
        y = self.boxRPB_embed_y(x=distances(cy, 1))
        result = Sum.apply(y, x)
        if mode != "raster":
            assert not bank
            bank.append((y.detach(), x.detach()))
        return result

    dec._get_rpb_matrix = MethodType(expand, dec)
    if mode == "raster":
        return

    def compressed(forward):
        def call(*args, **kw):
            if not dec.training:
                return forward(*args, **kw)
            y, x = bank.pop()
            mask = kw["attn_mask"]
            assert kw["key_padding_mask"] is None
            b, q, ny, h = y.shape
            nx = x.shape[2]
            assert mask.shape == (b * h, q + 1, ny * nx)
            item = dict(ny=ny, nx=nx, batches=b, heads=h, queries=q, saved=0)
            tr.sides.append(item)

            def rebuild():
                return torch.nn.functional.pad(raster(y, x), (0, 0, 1, 0))

            storage = mask.data_ptr()

            def pack(t):
                if (
                    t.data_ptr() == storage
                    and t.shape == (b, h, q + 1, ny * nx)
                    and t.is_contiguous()
                    and t.dtype == x.dtype
                ):
                    if mode == "sidesProof":
                        assert torch.equal(rebuild().view(torch.int16), t.view(torch.int16))
                    item["saved"] += t.nbytes
                    return None
                return t.detach()

            def unpack(t):
                return t if t is not None else rebuild()

            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                result = forward(*args, **kw)
            return result

        return call

    for layer in dec.layers:
        layer.cross_attn.forward = compressed(layer.cross_attn.forward)
