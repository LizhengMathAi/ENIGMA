"""Coarse event instrumentation only. Do not mix these readings with timed runs."""

import torch
import time


def install(tr, trunk):
    tr.phases = []
    events = []

    def mark(name):
        last = torch.cuda.Event(enable_timing=True)
        last.record()
        events.append((name, time.perf_counter(), last))

    def wrap(m, op, tag):
        original = getattr(m, op)

        def call(*a, **k):
            mark(tag)
            ret = original(*a, **k)
            mark("/" + tag)
            return ret

        setattr(m, op, call)

    net = tr.model.module
    for m, op, tag in [
        (tr, "_run_step", "train"),
        (trunk, "forward", "trunk"),
        (net.backbone.language_backbone, "forward", "text"),
        (net, "_run_encoder", "encoder"),
        (net, "_run_decoder", "decoder"),
        (net, "_run_segmentation_heads", "segment"),
        (net, "_compute_matching", "match"),
        (tr.loss["all"], "forward", "loss"),
        (tr.scaler, "unscale_", "unscale"),
        (tr.scaler, "step", "adam"),
        (tr.optim, "step_schedulers", "scheduler"),
    ]:
        wrap(m, op, tag)

    def hook(m, args, y):
        y[0].register_hook(lambda g: mark("vjp"))

    trunk.register_forward_hook(hook)
    trunk.patch_embed.proj.weight.register_hook(lambda g: mark("/vjp"))
    finish = tr.scaler.update

    def flush(*a, **kw):
        ans = finish(*a, **kw)
        mark("done")
        torch.cuda.synchronize()
        tr.phases.append(
            [
                (name, (ts - events[0][1]) * 1000, events[0][2].elapsed_time(ev))
                for name, ts, ev in events
            ]
        )
        events.clear()
        return ans

    tr.scaler.update = flush
