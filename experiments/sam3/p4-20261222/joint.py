"""One-process plug-in for the pinned upstream SAM3 Trainer."""

from types import MethodType
import torch


def combine(net):
    original = net._compute_matching

    @torch.no_grad()
    def matched(self, out, targets):
        layers = [out, *out.get("aux_outputs", [])]
        batch = out["pred_boxes"].shape[0]
        n = len(targets["boxes"])
        if not n or targets["boxes_padded"].size(1) > out["pred_boxes"].size(1):
            return original(out, targets)
        stacked = {k: torch.cat([o[k] for o in layers]) for k in ["pred_logits", "pred_boxes"]}
        b, q, y = self.matcher(stacked, targets, repeat_batch=len(layers))
        if y is not None or b.numel() != n * len(layers):
            return original(out, targets)
        for i, o in enumerate(layers):
            subset = slice(i * n, (i + 1) * n)
            o["indices"] = (b[subset] - batch * i, q[subset], None)

    net._compute_matching = MethodType(matched, net)


def install(tr, route, compiled=False):
    net = tr.model.module
    trunk = net.backbone.vision_backbone.trunk
    if compiled:
        for layer in trunk.blocks:
            layer.mlp.forward = torch.compile(
                layer.mlp.forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
    if route == "base":
        return
    for op in route.split("+"):
        if op == "trunkLive":
            trunk.use_act_checkpoint = False
            continue
        if op.startswith("place"):
            import placement

            placement.place(tr, trunk, int(op[5:]))
            continue
        if op.startswith("plane"):
            import plane

            plane.install(tr, trunk, int(op[5:]))
            continue
        if op == "smooth":
            import rounding

            rounding.install(trunk)
            continue
        if op == "exponent":
            import exponent

            exponent.install(tr)
            continue
        if op == "coupled":
            import coupled

            coupled.install(tr)
            continue
        if op in ("first7", "last7", "both7"):
            import bilinear

            bilinear.install(trunk, op)
            continue
        if op in ("spatial", "words"):
            import adjoint

            if op == "words":
                adjoint.words(tr)
            else:
                adjoint.install(trunk)
            continue
        if op == "phases":
            import phases

            phases.install(tr, trunk)
            continue
        if op in ("short", "quotient", "seven", "orbit"):
            import windows

            windows.install(tr, trunk, op)
            continue
        if op in ("LUT", "splitLUT", "tails"):
            import alphabet

            alphabet.install(trunk, op)
            continue
        if op == "probeTiles":
            import windows

            windows.probe(tr, trunk)
            continue
        if op in ("late", "union", "pair", "tile16", "tile32", "tile64"):
            late_product(tr, op)
            continue
        if op in ("direct", "remat2", "remat4", "remat8"):
            import storage

            if op == "direct":
                storage.local(tr)
            else:
                storage.rematerialize(trunk, int(op[-1]))
            continue
        if op in ("sides", "sidesProof", "raster"):
            import raster

            raster.install(tr, op)
            continue
        if op == "clip":
            import scaling

            scaling.install(tr)
            continue
        if op == "earlycast":
            for b in trunk.blocks:
                assert hasattr(b, "_ordinary")
                b._early_cast = True
            continue
        if op in (
            "delta",
            "deltaA",
            "deltaAM",
            "deltaProof",
            "budget",
            "pack",
            "post",
            "hidden",
            "both",
            "tight",
            "prove",
            "release",
        ):
            import reconnect

            reconnect.install(tr, trunk, op)
            continue
        if op == "trace":
            import tape

            tape.trace(tr, [0, 7, 15])
            continue
        if op == "gate":
            import gates

            gates.install(tr, trunk)
            continue
        if op == "rotate":
            import rotate

            rotate.install(trunk)
            continue
        if op in ("share", "sharejit"):
            import overlap

            overlap.install(tr, op == "sharejit")
            continue
        if op == "solo":
            assert torch.distributed.get_world_size() == 1
            tr.model.require_backward_grad_sync = False
            tr.model.require_forward_param_sync = False
            continue
        if op == "defined":
            assert torch.are_deterministic_algorithms_enabled()
            torch.utils.deterministic.fill_uninitialized_memory = False
            continue
        if op == "pull":
            import inverse

            inverse.install()
            continue
        if op == "reuse":
            save_intermediates()
            continue
        if op == "eleven":
            import assignment

            assignment.install(tr)
            continue
        if op == "batch":
            combine(net)
        elif op == "live":
            trunk.use_act_checkpoint = False
            net.backbone.language_backbone.encoder.transformer.grad_checkpointing = False
            net.use_act_checkpoint_seg_head = False
        elif op in ("exact", "wide", "near", "twofold", "hybrid", "guard", "reference"):
            import writeback

            writeback.install(tr.optim.optimizer, {"exact": False, "wide": True}.get(op, op))
        elif op == "fused":
            for g in tr.optim.optimizer.param_groups:
                g.update(fused=True, foreach=False)
        else:
            raise ValueError(op)


def save_intermediates():
    """Let the official checkpoint wrapper take its existing direct-call branch."""
    from sam3.model import encoder, decoder, geometry_encoders
    from sam3.model.act_ckpt_utils import activation_ckpt_wrapper

    def wrapped(module):
        fn = activation_ckpt_wrapper(module)

        def direct(*args, **kw):
            kw["act_ckpt_enable"] = False
            return fn(*args, **kw)

        return direct

    for m in [encoder, decoder, geometry_encoders]:
        if hasattr(m, "activation_ckpt_wrapper"):
            m.activation_ckpt_wrapper = wrapped


def late_product(tr, kind):
    """For this single-stage training objective, contract only columns read by the two assignments."""
    from sam3.train.loss.loss_fns import Masks

    net = tr.model.module
    head = net.segmentation_head
    assert head is not None and not head.aux_masks and not head.no_dec and net.o2m_mask_predict
    net.use_act_checkpoint_seg_head = False
    predictor = head.mask_predictor
    carry = []

    def factor(queries, pixels):
        assert queries.ndim == 3 and pixels.ndim == 4 and not carry
        carry.append(pixels)
        return predictor.mask_embed(queries)

    predictor.forward = factor

    def expose(_, args, out):
        pixels = carry.pop()
        out["basis"] = pixels
        out["basis_o2m"] = pixels

    head.register_forward_hook(expose)
    (module,) = [m for m in tr.loss["all"].loss_fns_find if isinstance(m, Masks)]
    original = module.get_loss
    if kind not in ("late", "union"):
        joint_product(tr, module, original, 1 if kind == "pair" else int(kind[4:]))
        return

    def get_loss(outputs, targets, indices, num_boxes):
        e = outputs["pred_masks"]
        p = outputs["basis"]
        i, j, k = indices
        if kind == "late":
            v = e.index_select(1, j)
            z = torch.einsum("bqc,bchw->bqhw", v, p)
            inds = i, torch.arange(j.numel(), device=i.device), k
        else:
            # Choose the union of selected columns within one branch, in ascending order.
            cols = j.unique(sorted=True)
            v = e.index_select(1, cols)
            z = torch.einsum("bqc,bchw->bqhw", v, p)
            inds = i, torch.searchsorted(cols, j), k
        if not hasattr(tr, "areas"):
            tr.areas = []
        tr.areas.append((e.shape[0], e.shape[1], v.shape[1], p.shape[-2], p.shape[-1]))
        return original(dict(outputs, pred_masks=z), targets, inds, num_boxes)

    module.get_loss = get_loss


def joint_product(tr, module, original, tile):
    # The two discrete assignments depend on logits and boxes only. Keep both consumer
    # paths attached to ONE differentiable contraction, with original column order.
    net = tr.model.module
    original_match = net._compute_matching

    def both(out, targets):
        original_match(out, targets)
        o2m = {k[:-4]: v for k, v in out.items() if k.endswith("_o2m")}
        other = tr.loss["all"].o2m_matcher(
            o2m,
            targets,
            out_is_valid=out.get("o2m_out_is_valid"),
            target_is_valid_padded=out.get("o2m_target_is_valid_padded"),
        )
        n = out["pred_masks"].size(1)
        e = torch.cat([out["pred_masks"], out["pred_masks_o2m"]], 1)
        p = out["basis"]
        cols = torch.cat([out["indices"][1], other[1] + n])
        blocks = torch.unique(cols // tile, sorted=True)
        take = (blocks[:, None] * tile + torch.arange(tile, device=cols.device)).flatten()
        if e.size(1) % tile:
            take = take[take < e.size(1)]
        z = torch.einsum("bqc,bchw->bqhw", e.index_select(1, take), p)
        for suffix, offset in [("", 0), ("_o2m", n)]:
            out["pred_masks" + suffix] = z
            out["positions" + suffix] = take - offset
        if not hasattr(tr, "areas"):
            tr.areas = []
        tr.areas.append((e.shape[0], e.shape[1], take.numel(), p.shape[-2], p.shape[-1]))

    net._compute_matching = both

    def select(outputs, targets, indices, num_boxes):
        i, j, k = indices
        ids = torch.searchsorted(outputs["positions"], j.contiguous())
        return original(outputs, targets, (i, ids, k), num_boxes)

    module.get_loss = select
