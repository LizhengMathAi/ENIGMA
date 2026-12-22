"""Use the producer's spatial extents directly, without device-scalar dependencies."""

import torch


def install(tr):
    net = tr.model.module
    enc = net.transformer.encoder
    dec = net.transformer.decoder
    assert enc.num_feature_levels == 1 and dec.boxRPB == "log"
    cache = {}

    def prepare(srcs, masks, pos_embeds):
        (x,), (p,) = srcs, pos_embeds
        assert masks is None or masks[0] is None
        b, c, h, w = x.shape
        assert (h, w) == (72, 72)
        if not cache:
            cache.update(
                level=torch.zeros(1, dtype=torch.int64, device=x.device),
                shape=torch.tensor([[h, w]], dtype=torch.long, device=x.device),
            )
        pos = p.flatten(2).transpose(1, 2)
        if enc.level_embed is not None:
            pos = pos + enc.level_embed[0].view(1, 1, -1)
        return (
            torch.cat([x.flatten(2).transpose(1, 2)], 1),
            None,
            torch.cat([pos], 1),
            cache["level"],
            x.new_ones((b, 1, 2), dtype=torch.float32),
            cache["shape"],
        )

    enc._prepare_multilevel_features = prepare
    routine = dec._get_rpb_matrix

    def bias(reference_boxes, feat_size):
        assert "shape" in cache
        return routine(reference_boxes, (72, 72))

    dec._get_rpb_matrix = bias

    def ignore_return(m):
        old = m.forward

        def call(*a, **kw):
            kw["average_attn_weights"] = False
            return old(*a, **kw)

        m.forward = call

    for mod in dec.layers:
        ignore_return(mod.self_attn)
        ignore_return(mod.ca_text)


class Empty(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *params):
        ctx.save_for_backward(*params)
        return x

    @staticmethod
    def backward(ctx, g):
        return (g, *(torch.zeros_like(p) for p in ctx.saved_tensors))


def geometry(tr):
    m = tr.model.module.geometry_encoder
    before = m.forward
    assert m.cls_embed is not None and not m.encode_boxes_as_points and m.mask_encoder is None
    # The unused projections get zero gradients, not absent optimizer states.
    params = tuple(
        p
        for k, p in m.named_parameters()
        if k.startswith(("img_pre_norm.", "points_", "boxes_", "label_embed."))
    )

    def call(geo_prompt, img_feats, img_sizes, img_pos_embeds):
        if geo_prompt.point_embeddings.size(0) or geo_prompt.box_embeddings.size(0):
            return before(
                geo_prompt=geo_prompt,
                img_feats=img_feats,
                img_sizes=img_sizes,
                img_pos_embeds=img_pos_embeds,
            )
        b = geo_prompt.point_mask.size(0)
        z = m.cls_embed.weight.view(1, 1, m.d_model).repeat(1, b, 1)
        x = Empty.apply(z, *params)
        mask = x.new_zeros((b, 1), dtype=torch.bool)
        x = m.norm(m.final_proj(x))
        for layer in m.encode:
            x = layer(tgt=x, memory=img_feats[-1], tgt_key_padding_mask=mask, pos=img_pos_embeds[-1])
        return m.encode_norm(x), mask

    m.forward = call
