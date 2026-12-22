"""Delay materializing the clipped gradient until a single consumer per coordinate."""

import torch
from torch.nn.utils import get_total_norm


def install(tr):
    opt = tr.optim.optimizer
    rule = tr.gradient_clipper
    assert rule.max_norm == 0.1 and rule.norm_type == 2 and tr.gradient_logger is None
    assert hasattr(opt, "coverage") and tr.gradient_accumulation_steps == 1
    assert all(g["foreach"] is not False and not g["fused"] for g in opt.param_groups)
    coeff = opt.coverage
    step = tr.scaler.step

    @torch.no_grad()
    def record(model):
        assert coeff.clip is None
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        norm = get_total_norm(grads, rule.norm_type)
        coeff.clip = torch.clamp(rule.max_norm / (norm + 1.0e-6), max=1.0)
        assert coeff.clip.dtype == torch.float32 and coeff.clip.is_cuda

    @torch.no_grad()
    def commit(optimizer, *args, **kw):
        assert optimizer is opt and coeff.clip is not None
        coeff.ran = False
        result = step(optimizer, *args, **kw)
        if not coeff.ran:
            # AMP can skip the optimizer. The public gradient buffers must
            # still agree with the original clip even on an overflow.
            torch._foreach_mul_(
                [p.grad for p in tr.model.parameters() if p.grad is not None], coeff.clip
            )
        coeff.clip = None
        return result

    tr.gradient_clipper = record
    tr.scaler.step = commit
