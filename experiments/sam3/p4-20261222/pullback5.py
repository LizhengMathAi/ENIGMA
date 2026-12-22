"""Joint reverse graph alternatives for the pinned SAM3 graph."""

import torch


def supports(tr):
    net = tr.model.module
    text = net.backbone.language_backbone.encoder
    tr.saved = []

    def start(_, args):
        tr.saved.append(
            dict(
                positions=args[0].ne(0).nonzero().tolist(),
                adjoints={},
                causal=text.attn_mask is not None,
            )
        )

    text.token_embedding.register_forward_pre_hook(start)

    def probe(key):
        def hook(m, args, out):
            def capture(g):
                flat = g.reshape(-1, g.size(-1))
                mask = flat.ne(0).any(-1)
                tr.saved[-1]["adjoints"][key] = [
                    list(g.shape),
                    int(mask.sum()),
                    mask.nonzero().flatten().tolist() if mask.numel() < 200 else [],
                ]

            if torch.is_tensor(out) and out.requires_grad:
                out.register_hook(capture)

        return hook

    for name, layer in net.named_modules():
        if isinstance(layer, torch.nn.Linear) and not name.startswith("backbone.vision_backbone"):
            layer.register_forward_hook(probe(name))
    for i, b in enumerate(text.transformer.resblocks):
        b.register_forward_hook(probe(str(i)))
    for i, b in enumerate(net.backbone.vision_backbone.trunk.blocks):
        b.register_forward_hook(probe("vision" + str(i)))


def attach(tr, extensions):
    for key in extensions:
        if key == "outer":
            tr._outer = True
            continue
        if key == "domain":
            import domain5

            domain5.install(tr)
            continue
        if key.startswith("prefix"):
            import prefix5

            prefix5.install(tr, int(key[6:]))
            continue
        if key == "pixels":
            head = tr.model.module.segmentation_head
            assert head.use_encoder_inputs and head.act_ckpt
            head.act_ckpt = False
            continue
        if key == "probeBasis":
            import basis5

            basis5.probe(tr)
            continue
        if key == "ph5":
            import phases

            phases.install(tr, tr.model.module.backbone.vision_backbone.trunk)
            continue
        if key.startswith("inside"):
            import prefix5

            prefix5.inside(tr, int(key[6:]))
            continue
        if key.startswith("residue") or key in ("tight", "chain", "chain32", "full32"):
            import basis5

            basis5.install(tr, key)
            continue
        if key == "lanes":
            import lanes5

            lanes5.install(tr)
            continue
        if key == "geom":
            import lanes5

            lanes5.geometry(tr)
            continue
        if key == "meter":
            import meter5

            meter5.install(tr)
            continue
        if key == "oracle5":
            import oracle5

            oracle5.install(tr)
            continue
        if key in ("sum", "pair", "noClone"):
            import pixel5

            pixel5.install(tr, key)
            continue
        if key == "first":
            tr._support_first = True
            continue
        if key == "release5":
            tr.model.module.backbone.vision_backbone.trunk.register_forward_hook(
                lambda *args: torch.clear_autocast_cache()
            )
            continue
        if key == "head5":
            tr.model.module.use_act_checkpoint_seg_head = False
            continue
        if key == "support":
            supports(tr)
        else:
            raise ValueError(key)
