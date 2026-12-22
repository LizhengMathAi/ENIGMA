"""Controlled 2x2: product materialization x task order, with one arithmetic kernel."""
from rewrite import *
from rewrite import _advance

MODES = ('u0v0', 'u0v1', 'u1v0', 'u1v1')
BM = BN = 64
BK = 32

@triton.jit
def product(W, M, V, G, Left, Right, S, C, Table,
            K: tl.constexpr, BF16: tl.constexpr, FUSED: tl.constexpr):
    t = tl.program_id(0)
    i = tl.load(Table + t * 6)
    base = tl.load(Table + t * 6 + 1)
    r = tl.load(Table + t * 6 + 2)
    c = tl.load(Table + t * 6 + 3)
    height = tl.load(Table + t * 6 + 4)
    width = tl.load(Table + t * 6 + 5)
    if BF16:
        ll = tl.load(Left + i).to(tl.pointer_type(tl.bfloat16))
        rr = tl.load(Right + i).to(tl.pointer_type(tl.bfloat16))
    else:
        ll = tl.load(Left + i).to(tl.pointer_type(tl.float32))
        rr = tl.load(Right + i).to(tl.pointer_type(tl.float32))
    a = tl.multiple_of(r, 64) + tl.arange(0, 64)
    b = tl.multiple_of(c, 64) + tl.arange(0, 64)
    d = tl.full((64, 64), 0., tl.float32)
    if K <= 8:
        for u in tl.static_range(K):
            x = tl.load(ll + a + u * height).to(tl.float32)
            y = tl.load(rr + b + u * width).to(tl.float32)
            d = d + x[:, None] * y[None, :]
    else:
        for it in range(tl.cdiv(K, 32)):
            u = it * 32 + tl.arange(0, 32)
            x = tl.load(ll + a[:, None] + u[None, :] * height, u[None, :] < K, 0.)
            y = tl.load(rr + b[None, :] + u[:, None] * width, u[:, None] < K, 0.)
            d = tl.dot(x, y, d, input_precision='ieee')
    if BF16:
        d = d.to(tl.bfloat16).to(tl.float32)
    off = base + a[:, None] * width + b[None, :]
    if FUSED:
        w = tl.load(W + off)
        m = tl.load(M + off) * .9 + d * .1
        v = tl.load(V + off) * .999 + d * d * .001
        w = w - tl.load(S + i) * m / (tl.sqrt(v / tl.load(C + i)) + 1.e-8)
        tl.store(W + off, w)
        tl.store(M + off, m)
        tl.store(V + off, v)
    else:
        tl.store(G + off, d)

def factor(g, path):
    output = list(g.graph.nodes)[-1]
    items = list(output.args[0])
    lifted = {}
    final = items[:2]
    for i, y in enumerate(items[2:]):
        z = y
        if str(z.target) == 'aten._to_copy.default' and z.kwargs.get('dtype') == torch.float32:
            z = z.args[0]
        while str(z.target) == 'aten.t.default' and str(z.args[0].target) == 'aten.t.default':
            z = z.args[0].args[0]
        dims = shape(y)
        if str(z.target) == 'aten.mm.default' and len(dims) == 2:
            x, b = z.args
            m, n = dims
            k = shape(x)[1]
            if m % BM == n % BN == 0 and 1 <= k <= 8192:
                assert shape(x) == (m, k) and shape(b) == (k, n) and shape(z) == dims
                dtype = z.meta['tensor_meta'].dtype
                assert dtype in (torch.float32, torch.bfloat16)
                assert x.meta['tensor_meta'].dtype == b.meta['tensor_meta'].dtype == dtype
                assert y.meta['tensor_meta'].dtype == torch.float32
                with g.graph.inserting_before(output):
                    a = g.graph.call_function(torch.ops.aten.t.default, args=(x,))
                    a = g.graph.call_function(torch.ops.aten.clone.default, args=(a,), kwargs={'memory_format': torch.contiguous_format})
                    b = g.graph.call_function(torch.ops.aten.clone.default, args=(b,), kwargs={'memory_format': torch.contiguous_format})
                final.extend((a, b))
                lifted[i] = [m, n, k, str(dtype)]
                continue
        final.append(y)
    output.args = (tuple(final),)
    g.graph.eliminate_dead_code()
    g.graph.lint()
    g.recompile()
    (path / 'reduced.py.gz').write_bytes(gzip.compress(g.code.encode(), mtime=0))
    save(path / 'lifted.json', lifted)
    assert lifted, 'No eligible finite products'
    return lifted

class Panels(Engine):
    def __init__(self, path, choices):
        super().__init__(path, choices)
        keys = [k for k in choices if k in MODES]
        if not keys:
            return
        folder = path / 'panels'
        folder.mkdir()
        g = trace(self)
        (folder / 'original.py.gz').write_bytes(gzip.compress(g.code.encode(), mtime=0))
        self.dims = factor(g, folder)
        fn = torch.compile(g, backend='inductor', dynamic=False, fullgraph=True, options={'triton.cudagraphs': False})
        self.material = torch.empty_like(self.w) if any(k.startswith('u0') for k in keys) else self.w[:0]
        self.tiling = {}
        for key in keys:
            self.fns[key] = (fn, self.dims)
            remain = []
            products = defaultdict(list)
            for i, p in enumerate(self.ps):
                off = (p.data_ptr() - self.w.data_ptr()) // 4
                if i not in self.dims or key.startswith('u0'):
                    remain.extend((i, off + j, min(1024, p.numel() - j)) for j in range(0, p.numel(), 1024))
                if i in self.dims:
                    m, n, k, dtype = self.dims[i]
                    products[(k, dtype)].extend((i, off, r, c, m, n) for r in range(0, m, BM) for c in range(0, n, BN))
            self.tables[key] = torch.tensor(remain, device='cuda', dtype=torch.int32)
            tables = {}
            for (k, dtype), rows in products.items():
                if key.endswith('v1'):
                    ordered = sorted(rows, key=lambda r: (r[0], r[2] // (BM * 4), r[3], r[2]))
                    assert sorted(ordered) == sorted(rows)
                    rows = ordered
                tables[(k, dtype)] = torch.tensor(rows, device='cuda', dtype=torch.int32)
            self.tiling[key] = tables
        save(folder / 'coverage.json', dict(parameters=self.num,
             lifted_parameters=sum(m*n for m,n,k,d in self.dims.values()),
             products=len(self.dims), tile=[BM,BN,BK], selection='shape/index only; no retuning'))

    def bind(self, key):
        if key not in MODES:
            return super().bind(key)
        zones = [[0] * len(self.ps) for _ in range(4)]
        for i, (p, z) in enumerate(zip(self.ps, self.owned[key], strict=True)):
            if len(z) == 2:
                a, b = z
                m, n, k, dtype = self.dims[i]
                assert a.shape == (k, m) and b.shape == (k, n)
                assert a.is_contiguous() and b.is_contiguous()
                assert a.untyped_storage().data_ptr() != self.w.untyped_storage().data_ptr()
                assert b.untyped_storage().data_ptr() != self.w.untyped_storage().data_ptr()
                zones[1][i], zones[3][i] = a.data_ptr(), b.data_ptr()
                if key.startswith('u0'):
                    zones[0][i] = self.material.data_ptr()
            else:
                d = z[0]
                assert d.shape == p.shape and d.is_contiguous() and d.dtype == torch.float32
                zones[0][i] = d.data_ptr() - (p.data_ptr() - self.w.data_ptr())
        self.addr[key].copy_(torch.tensor(zones, dtype=torch.long))

    def run(self, key):
        if key not in MODES:
            return super().run(key)
        for p in self.ps:
            p.grad = None
        fn, shapes = self.fns[key]
        with torch.no_grad():
            res = iter(fn(*self.ps, *self.inputs[:5]))
        pred, loss = next(res), next(res)
        self.owned[key] = [(next(res).contiguous(), next(res).contiguous()) if i in shapes else (next(res).contiguous(),) for i in range(len(self.ps))]
        assert next(res, None) is None
        if not torch.cuda.is_current_stream_capturing():
            self.bind(key)
        _advance[(1,)](self.steps, self.lr, self.scale, self.divisor, len(self.ps))
        for (k, dtype), table in self.tiling[key].items():
            product[(len(table),)](self.w, self.m, self.v, self.material, self.addr[key][1], self.addr[key][3],
                self.scale, self.divisor, table, k, dtype == 'torch.bfloat16', key.startswith('u1'),
                num_warps=4, num_stages=2, enable_fp_fusion=False)
        table = self.tables[key]
        indexed[(len(table),)](self.w, self.m, self.v, self.addr[key][0], table, self.scale, self.divisor,
                              BLOCK, num_warps=4, enable_fp_fusion=False)
        return pred.detach(), loss.detach()
