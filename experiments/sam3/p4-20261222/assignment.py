"""Batch the eleven independent rectangular assignment problems across both consumers."""

import torch


def install(tr):
    net = tr.model.module
    loss = tr.loss["all"]
    matcher = net.matcher
    assert not loss.use_o2m_matcher_on_o2m_aux and type(matcher) is type(loss.matcher)
    for k in (
        "cost_class",
        "cost_bbox",
        "cost_giou",
        "focal",
        "alpha",
        "gamma",
        "stable",
        "remove_samples_with_0_gt",
    ):
        assert getattr(matcher, k) == getattr(loss.matcher, k)
    saved = {}
    ordinary = net._compute_matching
    solve = loss.matcher.forward
    tr.match_counts = []

    @torch.no_grad()
    def joint(out, targets):
        assert not saved
        aux = out.get("aux_outputs", [])
        n = len(targets["boxes"])
        batch, q = out["pred_boxes"].shape[:2]
        if (
            not n
            or targets["boxes_padded"].size(1) > q
            or any(
                out.get(k) is not None
                for k in ("o2m_out_is_valid", "o2m_target_is_valid_padded", "first_stage")
            )
            or not all(
                "pred_boxes_o2m" in o and o["pred_boxes_o2m"].shape[:2] == (batch, q) for o in aux
            )
        ):
            return ordinary(out, targets)
        order = [(out, "")] + [(o, "") for o in aux] + [(o, "_o2m") for o in aux]
        coords = {k: torch.cat([o[k + s] for o, s in order]) for k in ("pred_boxes", "pred_logits")}
        i, j, ids = matcher(coords, targets, repeat_batch=len(order))
        if ids is not None or i.numel() != n * len(order):
            return ordinary(out, targets)
        tr.match_counts.append(len(order))
        for a, (o, suffix) in enumerate(order):
            sel = slice(a * n, (a + 1) * n)
            result = i[sel] - batch * a, j[sel], None
            if suffix:
                key = (o["pred_logits_o2m"], o["pred_boxes_o2m"])
                saved[key] = (targets["boxes_padded"], targets["num_boxes"], result)
            else:
                o["indices"] = result

    def get(outputs, targets, *args, **kw):
        item = saved.pop((outputs["pred_logits"], outputs["pred_boxes"]), None)
        if item is not None:
            boxes, num, indices = item
            if (
                not args
                and all(v is None for v in kw.values())
                and boxes is targets["boxes_padded"]
                and num is targets["num_boxes"]
            ):
                return indices
            raise RuntimeError("A cached match was requested with another target version")
        return solve(outputs, targets, *args, **kw)

    def consumed(*_):
        assert not saved

    loss.register_forward_hook(consumed)
    loss.matcher.forward = get
    net._compute_matching = joint
