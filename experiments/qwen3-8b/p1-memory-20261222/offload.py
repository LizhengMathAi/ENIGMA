"""Materialize selected frozen products once, outside the accelerator activation tape."""

import torch
from torch.nn import functional as F

WIDTHS = {
    "q_proj": 4096,
    "k_proj": 1024,
    "v_proj": 1024,
    "o_proj": 4096,
    "up_proj": 12288,
    "gate_proj": 12288,
    "down_proj": 4096,
}
PLANS = {
    "pair": ("gate_proj", "up_proj"),
    "wide": ("gate_proj", "up_proj", "down_proj"),
    "all": tuple(WIDTHS),
}


class Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, saved):
        assert (
            x.dtype == saved.dtype == w.dtype == torch.bfloat16 and not w.requires_grad
        )
        ctx.save_for_backward(w)
        return saved

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return (g.reshape(-1, w.shape[0]) @ w).view(1, -1, w.shape[1]), None, None


class Store:
    def __init__(self, plan, capacity):
        self.keys = PLANS[plan]
        self.capacity = capacity
        self.stream = torch.cuda.Stream()
        self.host = {}
        self.staged = {}
        self.ready = {}
        self.count = 0
        self.versions = {}

    def put(self, slot, y, weight):
        n = y.size(1)
        j, k = slot
        assert n <= self.capacity and y.shape == (1, n, WIDTHS[k]) and y.is_contiguous()
        if slot not in self.host:
            self.host[slot] = torch.empty(
                (1, self.capacity, WIDTHS[k]),
                dtype=y.dtype,
                device="cpu",
                pin_memory=True,
            )
        self.versions[slot] = weight._version
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.host[slot][:, :n].copy_(y, non_blocking=True)
            y.record_stream(self.stream)
            self.ready[j] = self.stream.record_event()
        if j >= 2:
            current.wait_event(self.ready[j - 2])
        self.count += y.numel() * y.element_size()

    def fetch(self, j, n):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.staged[j] = {
                k: self.host[j, k][:, :n].to("cuda", non_blocking=True)
                for k in self.keys
            }
            self.ready[j] = self.stream.record_event()

    def take(self, slot, x, weight):
        j, k = slot
        assert self.versions[slot] == weight._version
        if j not in self.staged:
            assert j == 35
            self.fetch(j, x.size(1))
        batch = self.staged[j]
        if len(batch) == len(self.keys):
            torch.cuda.current_stream().wait_event(self.ready[j])
            if j:
                self.fetch(j - 1, x.size(1))
        y = batch.pop(k)
        if not batch:
            del self.staged[j]
        y.record_stream(torch.cuda.current_stream())
        return Frozen.apply(x, weight, y)

    def bind(self, m, slot):
        w = m.weight
        assert m.bias is None and not w.requires_grad

        def base(x):
            if x.size(1) <= 192:
                return F.linear(x, w)
            if torch.is_grad_enabled():
                return self.take(slot, x, w)
            y = F.linear(x, w)
            self.put(slot, y, w)
            return y

        m.forward = base

    def attach(self, model):
        layers = model.layers

        def adjust(_, args):
            assert not self.staged and len(layers) == 36
            for layer in layers:
                layer.gradient_checkpointing = args[0].shape[1] > 192

        layers[0].input_layernorm.register_forward_pre_hook(self.first_input)
        model.embed_tokens.register_forward_pre_hook(adjust)
        for j, layer in enumerate(layers):
            assert layer.gradient_checkpointing
            for k in self.keys:
                p = layer.self_attn if hasattr(layer.self_attn, k) else layer.mlp
                self.bind(getattr(p, k).base_layer, (j, k))

    def first_input(self, module, args):
        assert torch.is_grad_enabled() == (args[0].size(1) <= 192 or 0 in self.staged)

    def stats(self):
        assert not self.staged
        return dict(
            pinned_bytes=sum(y.numel() * y.element_size() for y in self.host.values()),
            bytes_each_direction=self.count,
        )
