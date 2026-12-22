"""Probe the support and the reduction order of the two mask adjoints."""

import torch


def probe(tr):
    m = tr.model.module.segmentation_head.mask_predictor
    tr.saved = []

    def forward(queries, pixels):
        e = m.mask_embed(queries)
        y = torch.einsum("bqc,bchw->bqhw", e, pixels)

        def test(g):
            h = e.detach()
            p = pixels.detach().flatten(2)
            r = g.flatten(2)
            ids = r.ne(0).any(-1).any(0).nonzero().flatten()
            u = torch.bmm(r, p.transpose(1, 2))
            v = torch.bmm(h.transpose(1, 2), r)
            rec = dict(rows=ids.tolist(), layouts=[list(t.stride()) for t in (h, p, r)], counts=[])
            for block in [1, 8, 16, 32]:
                take = (
                    ids.div(block, rounding_mode="floor").unique()[:, None] * block
                    + torch.arange(block, device=g.device)
                ).flatten()
                take = take[take < e.shape[1]]
                sizes = (
                    [take.numel()]
                    if block != 1
                    else [take.numel(), 16, 32, 64, 96, 128, 160, 192, 224, 256]
                )
                for n in sizes:
                    if n < take.numel():
                        continue
                    j = torch.cat([take, take.new_zeros(n - take.numel())])
                    a = h.index_select(1, j)
                    w = r.index_select(1, j)
                    w[:, take.numel() :].zero_()

                    def neq(z, ref):
                        return int((z[:, : take.numel()] != ref.index_select(1, take)).sum())

                    f = neq(torch.bmm(a, p), y.detach().flatten(2))
                    dx = neq(torch.bmm(w, p.transpose(1, 2)), u)
                    dv = int((torch.bmm(a.transpose(1, 2), w) != v).sum())
                    rec["counts"].append([block, n, f, dx, dv])
            tr.saved.append(rec)

        y.register_hook(test)
        return y

    m.forward = forward


class Pruned(torch.autograd.Function):
    """The two pullbacks need different sets of retained coordinates."""

    @staticmethod
    def forward(ctx, e, p, ids, slots, n):
        ctx.n = n
        ctx.save_for_backward(e, p, slots)
        return torch.bmm(e, p)

    @staticmethod
    def backward(ctx, r):
        e, p, slots = ctx.saved_tensors
        de = torch.bmm(r, p.transpose(1, 2))
        a = e.new_zeros(e.size(0), ctx.n, e.size(-1))
        w = r.new_zeros(r.size(0), ctx.n, r.size(-1))
        a.index_copy_(1, slots, e)
        w.index_copy_(1, slots, r)
        dp = torch.bmm(a.transpose(1, 2), w)
        return de, dp, None, None, None


def install(tr, mode):
    from sam3.train.loss.loss_fns import Masks

    net = tr.model.module
    head = net.segmentation_head
    assert head is not None and not head.aux_masks and not head.no_dec and net.o2m_mask_predict
    outer = getattr(tr, "_outer", False)
    assert net.use_act_checkpoint_seg_head == outer
    predictor = head.mask_predictor
    conv = head.instance_seg_head
    carry = []
    if mode in ("chain", "chain32", "full32"):
        assert conv.kernel_size == conv.stride == (1, 1) and conv.groups == 1 and conv.padding == (0, 0)
        conv.forward = lambda x: x

    def factor(queries, pixels):
        assert queries.ndim == 3 and pixels.ndim == 4 and not carry
        if outer:
            return predictor.mask_embed(queries), pixels
        carry.append(pixels)
        return predictor.mask_embed(queries)

    predictor.forward = factor

    def expose(_, args, out):
        if outer:
            out["pred_masks"], basis = out["pred_masks"]
        else:
            basis = carry.pop()
        out["basis"] = out["basis_o2m"] = basis

    head.register_forward_hook(expose)
    (module,) = [m for m in tr.loss["all"].loss_fns_find if isinstance(m, Masks)]
    original = module.get_loss
    original_match = net._compute_matching
    tr.areas = []

    def find(out, targets):
        original_match(out, targets)
        o2m = {k[:-4]: v for k, v in out.items() if k.endswith("_o2m")}
        other = tr.loss["all"].o2m_matcher(
            o2m,
            targets,
            out_is_valid=out.get("o2m_out_is_valid"),
            target_is_valid_padded=out.get("o2m_target_is_valid_padded"),
        )
        n = out["pred_boxes"].size(1)
        ids = torch.cat([out["indices"][1], other[1] + n]).unique(sorted=True)
        width = ids.numel()
        slots = None
        if mode.startswith("residue"):
            block = int(mode[7:])
            bins, rev = torch.unique_consecutive(ids // block, return_inverse=True)
            slots = rev * block + ids % block
            width = bins.numel() * block
        return n, ids, width, slots

    def both(out, targets):
        n, ids, width, slots = take_plan(out, targets)
        e = torch.cat([out["pred_masks"], out["pred_masks_o2m"]], 1)
        p = out["basis"]
        h, w = p.shape[-2:]
        a = e.index_select(1, ids)
        x = p.flatten(2)
        if mode.startswith("residue"):
            z = Pruned.apply(a, x, ids, slots, width)
        elif mode in ("chain", "chain32", "full32"):
            with torch.autocast("cuda", enabled=False):
                if mode == "chain":
                    f = torch.bmm(a, conv.weight.bfloat16().flatten(1).expand(len(a), -1, -1))
                    z = torch.bmm(f, x.bfloat16()) + torch.matmul(a, conv.bias.bfloat16().view(-1, 1))
                else:
                    f = torch.matmul(a.float(), conv.weight.flatten(1))
                    c = torch.matmul(a.float(), conv.bias.view(-1, 1))
                    if mode == "chain32":
                        z = Bmm32.apply(f, x) + c
                    else:
                        z = torch.bmm(f, x.float()) + c
                    z = z.bfloat16()
        else:
            assert mode == "tight"
            z = torch.bmm(a, x)
        z = z.reshape(*z.shape[:2], h, w)
        for suffix, offset in [("", 0), ("_o2m", n)]:
            out["pred_masks" + suffix] = z
            out["positions" + suffix] = ids - offset
        tr.areas.append([e.size(0), 2 * n, ids.numel(), h, w, width, x.size(1)])

    take_plan = speculate(tr, find) if getattr(tr, "_support_first", False) else find
    net._compute_matching = both

    def select(outputs, targets, indices, num_boxes):
        i, j, k = indices
        ids = torch.searchsorted(outputs["positions"], j.contiguous())
        if getattr(tr, "_valid_masks", False):
            return valid_masks(module, outputs, targets, (i, ids, k), num_boxes, original)
        return original(outputs, targets, (i, ids, k), num_boxes)

    module.get_loss = select


class Bmm32(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f, x):
        a, b = f.bfloat16(), x.bfloat16()
        ctx.save_for_backward(a, b)
        return torch.bmm(a, b, out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        t = g.bfloat16()
        return torch.bmm(t, b.transpose(1, 2), out_dtype=torch.float32), torch.bmm(
            a.transpose(1, 2), t, out_dtype=torch.float32
        )


def speculate(tr, find):
    """The class and box decisions precede all pixel producers."""
    net = tr.model.module
    run = net.forward_grounding
    segment = net._run_segmentation_heads
    match = tr.loss["all"].o2m_matcher
    original = match.forward
    targets = []
    ready = []
    cache = []

    def solve(outputs, batched_targets, **kw):
        key = (
            tuple(outputs[k] for k in ("pred_logits", "pred_boxes"))
            + tuple(batched_targets[k] for k in ("boxes_padded", "num_boxes"))
            + tuple(kw.get(k) for k in ("out_is_valid", "target_is_valid_padded"))
        )
        if cache:
            saved, y = cache.pop()
            assert all(a is b for a, b in zip(saved, key, strict=True))
            return y
        y = original(outputs, batched_targets, **kw)
        cache.append((key, y))
        return y

    def begin(backbone_out, find_input, find_target, geometric_prompt):
        assert not targets and not ready and not cache
        targets.append(net.back_convert(find_target))
        return run(backbone_out, find_input, find_target, geometric_prompt)

    def early(**kw):
        out = kw["out"]
        t = targets.pop()
        plan = find(out, t)
        tr._valid_masks = bool(t["is_valid_mask"].all())
        ready.append((out, t["boxes_padded"], plan))
        return segment(**kw)

    def pop(out, targets):
        y, t, p = ready.pop()
        assert y is out and t is targets["boxes_padded"]
        return p

    net.forward_grounding = begin
    net._run_segmentation_heads = early
    match.forward = solve
    return pop


def valid_masks(m, out, t, indices, count, original):
    from sam3.train.loss import loss_fns as src

    i, j, k = indices
    if not i.numel() or m.num_sample_points is not None or t["masks"] is None:
        return original(out, t, indices, count)
    logits = out["pred_masks"]
    p = logits.flatten(0, 1).index_select(0, i * logits.size(1) + j)
    y = t["masks"] if k is None else t["masks"].index_select(0, k)
    y = y.to(logits)
    s = src.interpolate(
        p[:, None].float(), size=y.shape[-2:], mode="bilinear", align_corners=False
    ).flatten(1)
    y = y.flatten(1)
    return dict(
        loss_mask=src.sigmoid_focal_loss(s, y, count, alpha=m.focal_alpha, gamma=m.focal_gamma),
        loss_dice=src.dice_loss(s, y, count),
    )
