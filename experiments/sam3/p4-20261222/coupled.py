"""Stack contractions against eleven assignments but keep the scalar reduction tree."""

import torch
import torch.nn.functional as F


def install(tr):
    from sam3.train.loss import loss_fns as src

    loss = tr.loss["all"]
    boxes, labels = loss.loss_fns_find[:2]
    assert isinstance(boxes, src.Boxes) and isinstance(labels, src.IABCEMdetr)
    assert (
        not labels.weak_loss and not labels.pos_focal and not labels.use_separate_loss_for_det_and_trk
    )
    assert labels.pad_n_queries == 200 and labels.use_presence and not labels.use_presence_semgseg
    assert boxes.compute_aux and labels.compute_aux and not loss.use_o2m_matcher_on_o2m_aux
    assert hasattr(tr, "match_counts")
    method = loss.compute_loss

    # Only the current pinned single-frame layout. One-to-many final remains dynamic.
    def call(out, targets):
        specs = [(out, "")] + [(a, s) for a in out["aux_outputs"] for s in ("", "_o2m")]
        if len(specs) != 11 or not tr.match_counts or tr.match_counts[-1] != 11:
            return method(out, targets)

        def key(x, s):
            return x["pred_logits" + s]

        idx = [
            (
                x["indices"]
                if not s
                else loss.matcher({k: x[k + s] for k in ["pred_logits", "pred_boxes"]}, targets)
            )
            for x, s in specs
        ]
        assert all(k is None for i, j, k in idx)
        saved = {key(x, s): u for (x, s), u in zip(specs, idx) if s}
        preds = {}
        assigned = loss.matcher.forward

        def match(pred, tgt, *args, **kw):
            assert tgt is targets and not args and all(v is None for v in kw.values())
            return saved.pop(pred["pred_logits"])

        def cat(name):
            return torch.cat([x[name + s] for x, s in specs])

        def compute(num):
            b, q, c = out["pred_logits"].shape
            assert q == 200 and c == 1
            n = targets["boxes"].size(0)
            i = torch.cat([a + j * b for j, (a, _, _) in enumerate(idx)])
            j = torch.cat([r for _, r, _ in idx])
            pred = cat("pred_boxes")[i, j]
            xy = cat("pred_boxes_xyxy")[i, j]
            gold = targets["boxes_xyxy"].repeat(len(specs), 1)
            l1 = F.l1_loss(pred, targets["boxes"].repeat(len(specs), 1), reduction="none")
            giou = 1 - src.box_ops.fast_diag_generalized_box_iou(xy, gold)
            logits = cat("pred_logits").squeeze(-1)
            p = logits.sigmoid()
            with torch.no_grad():
                target = torch.zeros_like(logits, dtype=torch.float32)
                target[i, j] = 1
                iou = src.box_ops.fast_diag_box_iou(xy, gold)
                soft = target.clone()
                soft[i, j] = (p[i, j] ** labels.alpha * iou ** (1 - labels.alpha)).clamp_min(0.01)
                gt = targets["boxes_padded"]
                keep = (
                    ((targets["object_ids_padded"] >= 0) & (gt[..., 2] > 0) & (gt[..., 3] > 0))
                    .any(-1, keepdim=True)
                    .float()
                )
                pos = (p > 0.5).view(-1, b * q)
                counts = target.view(-1, b * q)
                f1 = 2 * (pos * counts).sum(-1) / (pos.sum(-1) + counts.sum(-1)).clamp_min(1)
            ce = (
                F.binary_cross_entropy_with_logits(logits, soft, reduction="none")
                * target
                * labels.pos_weight
            )
            ce = ce + F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (
                1 - target
            ) * (p**labels.gamma)
            ce = ce * keep.repeat(len(specs), 1)
            for a, (x, s) in enumerate(specs):
                sl = slice(n * a, n * (a + 1))
                pres = acc = logits.new_zeros((), dtype=torch.float32)
                if not s and "presence_logit_dec" in x:
                    value = x["presence_logit_dec"].view_as(keep)
                    pres = src.sigmoid_focal_loss(
                        value, keep, b, alpha=labels.presence_alpha, gamma=labels.presence_gamma
                    )
                    acc = ((value.sigmoid() > 0.5).float() == keep).float().mean()
                preds[key(x, s)] = [
                    dict(loss_bbox=l1[sl].sum() / num, loss_giou=giou[sl].sum() / num),
                    dict(
                        loss_ce=ce[a * b : (a + 1) * b].mean(),
                        ce_f1=f1[a],
                        presence_loss=pres,
                        presence_dec_acc=acc,
                    ),
                ]

        def wrap(old, which):
            def get(outputs, targets, indices, num_boxes):
                if not preds:
                    compute(num_boxes)
                entry = preds.get(outputs["pred_logits"])
                if entry is None:
                    return old(outputs, targets, indices, num_boxes)
                v = entry[which]
                entry[which] = None
                assert v is not None
                return v

            return get

        first, second = boxes.get_loss, labels.get_loss
        loss.matcher.forward = match
        boxes.get_loss = wrap(first, 0)
        labels.get_loss = wrap(second, 1)
        try:
            ret = method(out, targets)
            assert not saved and all(u == [None, None] for u in preds.values())
            return ret
        finally:
            boxes.get_loss, labels.get_loss, loss.matcher.forward = first, second, assigned

    loss.compute_loss = call
