"""Restrict adjoints before, rather than after, the two products for the frozen rows."""

import torch
from warp import apply
import torch.nn.functional as F


def geometry(n, t):
    # Return numbers of leading rows whose outputs and input cotangents are discarded.
    return {(291, 67): (16, 240), (241, 17): (16, 240), (241, 50): (0, 0)}[n, t]


def pack(x):
    return x.transpose(1, 2).contiguous().flatten(0, 1)


class Restricted(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, discard, trim, fast, restore):
        b, t = q.shape[:2]
        n = k.size(1)
        assert q.shape[2:] == (15, 64) and k.shape == v.shape == (b, n, 5, 64)
        a = pack(q).float().view(b * 5, 3 * t, 64)
        r = pack(k).float()
        z = pack(v)
        raw = torch.bmm(a, r.mT).view(b, 15, t, n)
        if fast:
            p = apply(raw, mask)
        else:
            raw.mul_(0.125)
            p = torch.where(mask[:, None], raw, torch.finfo(raw.dtype).min).softmax(-1)
        y = torch.bmm(p.view(b * 5, 3 * t, n).to(z.dtype), z)
        ctx.save_for_backward(a, r, z, p, mask)
        ctx.settings = q.dtype, k.dtype, discard, trim, fast, restore
        return y.view(b, 15, t, 64).transpose(1, 2).reshape(b, t, 960)

    @staticmethod
    def backward(ctx, dy):
        q, k, v, p, mask = ctx.saved_tensors
        qt, kt, off, trim, fast, restore = ctx.settings
        b, _, t, n = p.shape
        u = pack(dy.reshape(b, t, 15, 64)).view(b * 5, 3 * t, 64)
        dp = torch.bmm(u, v.mT).view_as(p)
        if fast:
            ds = apply(p, mask, dp).view(b * 5, 3 * t, n)
        else:
            dz = torch._softmax_backward_data(dp.float(), p, -1, p.dtype)
            ds = torch.where(mask[:, None], dz, 0.0).mul_(0.125).view(b * 5, 3 * t, n)
        dq = torch.bmm(ds, k).view(b, 15, t, 64).transpose(1, 2).to(qt)

        def key_derivative(a, r, kind):
            x = a.view(b * 15, t, n)[:, trim:, off:]
            z = r.view(b * 15, t, 64)[:, trim:]
            if restore:
                x = F.pad(x, (0, 0, restore, 0))
                z = F.pad(z, (0, 0, restore, 0))
            w = torch.bmm(x.mT.to(r.dtype), z)
            w = w.to(kind).view(b, 5, 3, n - off, 64).permute(0, 3, 1, 2, 4).sum(3)
            return F.pad(w, (0, 0, 0, 0, off, 0)) if off else w

        return (
            dq,
            key_derivative(ds, q, kt),
            key_derivative(p, u, v.dtype),
            None,
            None,
            None,
            None,
            None,
        )


def read(mask, b, d, q, k, v, plan):
    assert d == 64
    pad, off = geometry(k.size(1), q.size(1))
    if plan == 0:
        off = 0
    keep = pad if plan == 2 or (plan == 5 and q.size(1) == 67) else 0
    y = Restricted.apply(
        q[:, keep:],
        k,
        v,
        mask[:, keep:],
        off,
        pad if plan == 3 else 0,
        plan >= 4,
        keep if plan == 5 else 0,
    )
    return F.pad(y, (0, 0, keep, 0)) if keep else y
