"""Check for tied spatial inputs and independent cotangents before sharing their producers."""

import torch


def windows(x):
    return x.reshape(3, 24, 3, 24, -1).transpose(1, 2).reshape(9, -1)


def probe(tr, trunk):
    tr.tiles = []

    def record(mod, args):
        x = args[0]
        assert x.shape == (1, 3, 1008, 1008)
        z = x.view(3, 3, 336, 3, 336).permute(1, 3, 0, 2, 4).reshape(9, -1)
        blank = (z == z[-1, :1]).all(dim=1)
        tr.tiles.append(dict(blank=blank.tolist(), equal=[], adj=[]))

    trunk.register_forward_pre_hook(record)

    def inspect(x, tag, j):
        r = tr.tiles[-1]
        with torch.no_grad():
            a = windows(x.detach().contiguous()).view(torch.int32)
            r[tag].append([j, (a == a[-1]).all(dim=1).tolist()])

    def hook(j):
        def inside(_, args, out):
            inspect(args[0], "equal", j)
            out.register_hook(lambda g: inspect(g, "adj", j))

        return inside

    for j, b in enumerate(trunk.blocks):
        if j < 10 or j in (15, 23, 31):
            b.register_forward_hook(hook(j))


def order(x):
    # With nonoverlapping patches and identical tiled positions, exactly constant
    # equal windows have a common differentiable producer in all trained parameters.
    assert x.shape == (1, 3, 1008, 1008) and not x.requires_grad and x.dtype == torch.float32
    z = x.contiguous().view(torch.int32).view(3, 3, 336, 3, 336).permute(1, 3, 0, 2, 4).reshape(9, -1)
    a, b = torch.aminmax(z, dim=1)
    lo, hi = torch.stack([a, b]).tolist()
    kept, vis, back = [], {}, []
    for i, (low, h) in enumerate(zip(lo, hi)):
        if low == h and low in vis:
            back.append(vis[low])
        else:
            if low == h:
                vis[low] = len(kept)
            back.append(len(kept))
            kept.append(i)
    return kept, back


def raster(x):
    return x.reshape(3, 3, 24, 24, -1).transpose(1, 2).reshape(1, 72, 72, -1)


class Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rep):
        ctx.rep = rep
        ctx.s = x.shape
        return raster(x.reshape(-1, 576, 1024).index_select(0, torch.tensor(rep, device=x.device)))

    @staticmethod
    def backward(ctx, g):
        z = windows(g)
        return torch.stack(
            [sum(z[i] for i, k in enumerate(ctx.rep) if k == j) for j in range(max(ctx.rep) + 1)]
        ).reshape(ctx.s), None


class Short(torch.autograd.Function):
    """Evaluate repeated primal rows once. Retain independent row cotangents."""

    @staticmethod
    def forward(ctx, x, u, c, v, b, take, rep, h, d):
        x = x.reshape(5184, 1024).bfloat16()
        u, v = u.bfloat16(), v.bfloat16()
        z = torch.addmm(c.bfloat16(), x.index_select(0, take), u.t())
        m = h[z.view(torch.int16).int() & 65535]
        y = torch.addmm(b.bfloat16(), m, v.t())
        ctx.save_for_backward(x, u, v, z, m, d, rep)
        return y.index_select(0, rep).view(1, 72, 72, 1024)

    @staticmethod
    def backward(ctx, g):
        x, u, v, z, m, d, rep = ctx.saved_tensors
        g = g.reshape(5184, 1024)
        w = g @ v
        f = z.index_select(0, rep)
        e = (w.float() * d[f.view(torch.int16).int() & 65535]).bfloat16()
        return (
            (e @ u).float().view(1, 72, 72, 1024),
            (e.t() @ x).float(),
            e.sum(0, dtype=torch.float32).bfloat16().float(),
            (g.t() @ m.index_select(0, rep)).float(),
            g.sum(0, dtype=torch.float32).bfloat16().float(),
            None,
            None,
            None,
            None,
        )


def partial(x, u, c, v, b, take, rep, h, d):
    return Short.apply(x, u, c, v, b, take, rep, h, d)


def install(tr, trunk, mode):
    import alphabet

    assert trunk.tile_abs_pos and trunk.pos_embed.shape[1] == 577
    assert all(b.window_size == 24 and not hasattr(b, "_factors") for b in trunk.blocks[:7])
    assert trunk.patch_embed.proj.stride == trunk.patch_embed.proj.kernel_size == (14, 14)
    assert trunk.patch_embed.proj.padding == (0, 0)
    assert not trunk.use_act_checkpoint
    plan = {}
    tr.tiles = []

    def setup(_, args):
        x = args[0]
        take, rep = order(x)
        if mode in ("seven", "orbit") and len(take) == 8:
            take, rep = list(range(9)), list(range(9))
        if mode in ("seven", "orbit") and len(take) < 9:
            take += [take[0]] * (7 - len(take))
        tr.tiles.append(dict(take=take, rep=rep))
        plan.clear()
        if len(take) == 9:
            return
        pick = torch.tensor(take, device=x.device)
        plan.update(pick=pick, rep=rep)
        if mode in ("short", "seven", "orbit"):
            tiles = windows(torch.arange(5184, device=x.device).reshape(1, 72, 72, 1))
            compact = tiles[pick].flatten()
            rev = torch.arange(len(take) * 576, device=x.device).reshape(-1, 576)
            if mode == "orbit":
                plan["win"] = torch.tensor(rep, device=x.device)
            plan.update(take=compact, back=raster(rev[torch.tensor(rep, device=x.device)]).flatten())

    trunk.register_forward_pre_hook(setup)
    if mode in ("short", "seven", "orbit"):
        h, d = alphabet.tables("splitLUT")
        solve = torch.compile(
            partial, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

        def change(m):
            ordinary = m.forward

            def f(x):
                if not plan:
                    return ordinary(x)
                return solve(
                    x,
                    m.fc1.weight,
                    m.fc1.bias,
                    m.fc2.weight,
                    m.fc2.bias,
                    plan["take"],
                    plan["back"],
                    h,
                    d,
                )

            m.forward = f

        for b in trunk.blocks[:7]:
            change(b.mlp)
            if mode == "orbit":
                import orbit

                orbit.replace(b.attn, plan)
        return

    def start(_, args):
        if plan:
            x = windows(args[0]).index_select(0, plan["pick"]).reshape(1, -1, 24, 1024)
            return (x,)

    def end(_, args, y):
        if plan:
            return Expand.apply(y, plan["rep"])

    trunk.blocks[0].register_forward_pre_hook(start)
    trunk.blocks[6].register_forward_hook(end)
