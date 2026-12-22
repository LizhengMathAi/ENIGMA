"""Independent, sampled FP64 reference for the AdamW state transition at fixed incoming gradient."""

from collections import defaultdict
import math
import torch
import torch.nn.functional as F
from audit import digest


def install(tr, report):
    out = report["precision"] = []
    stash = []

    def pick(x):
        return x.detach().reshape(-1)[::512]

    @torch.no_grad()
    def before(opt, args, kw):
        if not opt.state:
            return
        for g in opt.param_groups:
            bystep = defaultdict(list)
            for p in g["params"]:
                if p.grad is not None and p in opt.state:
                    bystep[int(opt.state[p]["step"]) + 1].append(p)
            for k, ps in bystep.items():

                def col(what):
                    return torch.cat([pick(what(p)) for p in ps]).double()

                theta = col(lambda p: p)
                grad = col(lambda p: p.grad)
                coefficient = getattr(getattr(opt, "coverage", None), "clip", None)
                if coefficient is not None:
                    grad = (grad.float() * coefficient).double()
                m = col(lambda p: opt.state[p]["exp_avg"])
                v = col(lambda p: opt.state[p]["exp_avg_sq"])
                b1, b2 = g["betas"]
                m = m * b1 + grad * (1 - b1)
                v = v * b2 + grad.square() * (1 - b2)
                num = m / (1 - b1**k)
                den = (v / (1 - b2**k)).sqrt() + g["eps"]
                w = theta - g["lr"] * (num / den + g["weight_decay"] * theta)
                stash.append((ps, w, m, v))

    @torch.no_grad()
    def after(opt, args, kw):
        if not stash:
            return
        rec = {}
        for i, key in enumerate(["weight", "exp_avg", "exp_avg_sq"]):
            ref = torch.cat([row[i + 1] for row in stash])
            got = torch.cat([pick(p if i == 0 else opt.state[p][key]) for ps, *_ in stash for p in ps])
            d = got.double() - ref
            rec[key] = dict(
                n=got.numel(),
                fp64=digest([(key, ref)]),
                different_from_rounded=int((got != ref.float()).sum()),
                max_abs=float(d.abs().max()),
                rmse=math.sqrt(float(d.square().mean())),
            )
        out.append(rec)
        stash.clear()

    tr.optim.optimizer.register_step_pre_hook(before)
    tr.optim.optimizer.register_step_post_hook(after)

    @torch.no_grad()
    def iou(_, args, result):
        stages, targets = args
        data = stages.output[-1][-1]
        if "pred_masks" not in data:
            return
        i, j, k = data["indices"]
        if "positions" in data:
            j = torch.searchsorted(data["positions"], j.contiguous())
        target = targets[-1]["masks"].bool()
        if k is not None:
            target = target[k]
        z = data["pred_masks"][i, j].float().unsqueeze(1)
        pred = (
            F.interpolate(z, size=target.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
            > 0
        )
        inter = (pred & target).flatten(1).sum(-1)
        union = (pred | target).flatten(1).sum(-1)
        report.setdefault("matched_train_iou", []).append(
            (inter.double() / union.clamp(min=1)).tolist()
        )

    tr.loss["all"].register_forward_hook(iou)
