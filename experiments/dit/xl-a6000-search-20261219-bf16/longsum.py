from collections import defaultdict
import gzip
from step import Engine, torch, triton, tl, _advance, indexed, save, trace, shape
from step import rank2

configs = {}


@triton.jit
def product(
    W,
    M,
    V,
    Left,
    Right,
    S,
    C,
    Table,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K: tl.constexpr,
):
    t = tl.program_id(0)
    i = tl.load(Table + t * 6)
    base = tl.load(Table + t * 6 + 1)
    off1 = tl.load(Table + t * 6 + 2)
    off2 = tl.load(Table + t * 6 + 3)
    height = tl.load(Table + t * 6 + 4)
    width = tl.load(Table + t * 6 + 5)
    ll = tl.load(Left + i).to(tl.pointer_type(tl.bfloat16))
    rr = tl.load(Right + i).to(tl.pointer_type(tl.bfloat16))
    a = tl.multiple_of(off1, BM) + tl.arange(0, BM)
    b = tl.multiple_of(off2, BN) + tl.arange(0, BN)
    d = tl.full((BM, BN), 0.0, tl.float32)
    for it in range(0, K // BK):
        u = it * BK + tl.arange(0, BK)
        x = tl.load(tl.multiple_of(ll, 16) + a[:, None] + u[None, :] * tl.multiple_of(height, 16))
        z = tl.load(tl.multiple_of(rr, 16) + b[None, :] + u[:, None] * tl.multiple_of(width, 16))
        d = tl.dot(x, z, d)
    d = d.to(tl.bfloat16).to(tl.float32)
    off = tl.multiple_of(base, 16) + a[:, None] * tl.multiple_of(width, 16) + b[None, :]
    x = tl.load(W + off)
    m = tl.load(M + off) * 0.9 + d * 0.1
    v = tl.load(V + off) * 0.999 + d * d * 0.001
    y = x - tl.load(S + i) * m / (tl.sqrt(v / tl.load(C + i)) + 1.0e-8)
    tl.store(W + off, y)
    tl.store(M + off, m)
    tl.store(V + off, v)


def factor(g, path):
    node = list(g.graph.nodes)[-1]
    items = list(node.args[0])
    lifted = {}
    final = items[:2]
    for i, y in enumerate(items[2:]):
        z = y
        if str(z.target) == "aten._to_copy.default" and z.kwargs["dtype"] == torch.float32:
            z = z.args[0]
        while str(z.target) == "aten.t.default" and str(z.args[0].target) == "aten.t.default":
            z = z.args[0].args[0]
        if (
            str(z.target) == "aten.mm.default"
            and shape(z.args[0])[1] in (2, 512)
            and shape(y)[0] % 128 == 0
        ):
            x, b = z.args
            m, c = shape(y)
            k = shape(x)[1]
            assert all(t.meta["tensor_meta"].dtype == torch.bfloat16 for t in (x, b, z))
            assert y.meta["tensor_meta"].dtype == torch.float32
            assert (
                shape(x) == (m, k)
                and shape(b) == (k, c)
                and shape(z) == (m, c)
                and m * c % 1024 == 0
            )
            lifted[i] = [m, c, k]
            with g.graph.inserting_before(node):
                a = g.graph.call_function(torch.ops.aten.t.default, args=(x,))
            final.extend([a, b])
        else:
            final.append(y)
    assert sum(q[-1] == 2 for q in lifted.values()) == 31
    assert sum(q[-1] == 512 for q in lifted.values()) == 112
    node.args = (tuple(final),)
    g.graph.eliminate_dead_code()
    g.graph.lint()
    g.recompile()
    (path / "reduced.py.gz").write_bytes(gzip.compress(g.code.encode(), mtime=0))
    save(path / "lifted.json", lifted)
    return lifted


class Panels(Engine):
    def __init__(self, path, choices):
        super().__init__(path, choices)
        panel = [k for k in choices if k in configs]
        if not panel:
            return
        folder = path / "panels"
        folder.mkdir()
        g = trace(self)
        (folder / "original.py.gz").write_bytes(gzip.compress(g.code.encode(), mtime=0))
        self.dims = factor(g, folder)
        fn = torch.compile(
            g,
            backend="inductor",
            dynamic=False,
            fullgraph=True,
            options={"triton.cudagraphs": False},
        )
        self.tiling = {}
        for key in panel:
            self.fns[key] = (fn, self.dims)
            m, n, bk, warps = configs[key]
            sparse = defaultdict(list)
            dense = []
            remain = []
            for i, p in enumerate(self.ps):
                off = (p.data_ptr() - self.w.data_ptr()) // 4
                if i not in self.dims:
                    remain.extend(
                        (i, off + j, min(1024, p.numel() - j)) for j in range(0, p.numel(), 1024)
                    )
                else:
                    a, b, k = self.dims[i]
                    if k == 2:
                        sparse[b].extend((i, off + j, j) for j in range(0, a * b, 1024))
                    else:
                        assert k == 512 and a % m == b % n == 0
                        dense.extend(
                            (i, off, x, y, a, b) for x in range(0, a, m) for y in range(0, b, n)
                        )
            as_gpu = lambda rows: torch.tensor(rows, device="cuda", dtype=torch.int32)
            self.tables[key] = as_gpu(remain)
            self.tiling[key] = ({c: as_gpu(v) for c, v in sparse.items()}, as_gpu(dense))

    def bind(self, key):
        assert key in configs
        zones = [[0] * len(self.ps) for _ in range(4)]
        for i, (p, z) in enumerate(zip(self.ps, self.owned[key], strict=True)):
            if len(z) == 2:
                x, y = z
                a, b, k = self.dims[i]
                assert (
                    x.dtype == y.dtype == torch.bfloat16
                    and x.shape == (k, a)
                    and y.shape == (k, b)
                    and x.is_contiguous()
                    and y.is_contiguous()
                )
                assert x.data_ptr() % 64 == y.data_ptr() % 64 == 0
                zones[1][i] = x.data_ptr()
                zones[2][i] = a
                zones[3][i] = y.data_ptr()
            else:
                d = z[0]
                assert d.is_contiguous() and d.shape == p.shape and d.data_ptr() % 16 == 0
                zones[0][i] = d.data_ptr() - (p.data_ptr() - self.w.data_ptr())
        self.addr[key].copy_(torch.tensor(zones, dtype=torch.long))

    def run(self, key):
        pred, loss = super().run(key)
        if key not in configs:
            return pred, loss
        small, table = self.tiling[key]
        for c, tab in small.items():
            rank2[(len(tab),)](
                self.w,
                self.m,
                self.v,
                self.addr[key][1],
                self.addr[key][3],
                self.scale,
                self.divisor,
                tab,
                c,
                1024,
                num_warps=4,
            )
        m, n, bk, warps = configs[key]
        product[(len(table),)](
            self.w,
            self.m,
            self.v,
            self.addr[key][1],
            self.addr[key][3],
            self.scale,
            self.divisor,
            table,
            m,
            n,
            bk,
            512,
            num_warps=warps,
            num_stages=2,
        )
        return pred, loss
