"""Hold actual operands and upstream adjoints fixed. Test both associations in FP64."""

import torch
from basis5 import Bmm32


def install(tr):
    head = tr.model.module.segmentation_head
    conv = head.instance_seg_head
    capture = {}
    tr.saved = []

    def xhook(_, args, out):
        capture["x"] = args[0].detach()

    def ehook(_, args, out):
        capture["e"] = out.detach()

    def yhook(_, args, out):
        capture["z"] = out.detach()

        def grad(g):
            capture["g"] = g.detach()

        out.register_hook(grad)

    conv.register_forward_hook(xhook)
    head.mask_predictor.mask_embed.register_forward_hook(ehook)
    head.mask_predictor.register_forward_hook(yhook)
    saved = tr._run_step

    def step(*a, **kw):
        result = saved(*a, **kw)
        e, x, z, g = [capture[k] for k in ("e", "x", "z", "g")]
        s = g.ne(0).flatten(2).any(-1).any(0).nonzero().flatten()
        data = [e, x, conv.weight, conv.bias]

        def one(what):
            args = [
                (v.double() if what.startswith("ref") else v).detach().requires_grad_() for v in data
            ]
            t, u, w, b = args
            if what == "base":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = torch.nn.functional.conv2d(u, w, b)
                    out = torch.einsum("bqc,bchw->bqhw", t, p)
                assert torch.equal(out, z)
                grads = torch.autograd.grad(out, args, g)
                assert all(torch.equal(v.grad, r) for v, r in zip(data[2:], grads[2:]))
                return (out.index_select(1, s), grads[0].index_select(1, s), *grads[1:])
            t = t.index_select(1, s)
            if not what.startswith("ref"):
                t = t.float()
            v = u.flatten(2)
            if what == "refDirect":
                out = torch.bmm(t, torch.matmul(w.flatten(1), v) + b.view(1, -1, 1))
            else:
                f = torch.matmul(t, w.flatten(1))
                d = torch.matmul(t, b.view(-1, 1))
                out = (Bmm32.apply(f, v) if what == "chain32" else torch.bmm(f, v.to(f.dtype))) + d
                if not what.startswith("ref"):
                    out = out.bfloat16()
            out = out.view(*t.shape[:2], *x.shape[-2:])
            grads = torch.autograd.grad(out, args, g.index_select(1, s).to(out.dtype))
            return (out, grads[0].index_select(1, s), *grads[1:])

        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            gold = one("refDirect")
            entry = dict(
                width=len(s),
                input_types=[str(t.dtype) for t in data],
                tf32=torch.backends.cuda.matmul.allow_tf32,
            )
            for what in ("refChain", "base", "chain32", "full32"):
                pred = one(what)
                errs = {}
                for k, y, r in zip(["z", "de", "dx", "dw", "db"], pred, gold, strict=True):
                    diff = y.detach().double() - r.detach()
                    errs[k] = dict(
                        err2=diff.square().sum().item(),
                        ref2=r.detach().square().sum().item(),
                        max=diff.abs().max().item(),
                    )
                entry[what] = errs
        tr.saved.append(entry)
        capture.clear()
        return result

    tr._run_step = step
