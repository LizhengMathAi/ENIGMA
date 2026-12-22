"""Combine the incoming power-of-two loss scale with the outgoing clipping coefficient."""

import math
import torch
from torch.nn.utils import get_total_norm


def install(tr):
    scaler = tr.scaler
    assert scaler.is_enabled()
    coverage = tr.optim.optimizer.coverage
    base = scaler._unscale_grads_
    clip = tr.gradient_clipper
    tr.exponents = []

    def normed(opt, inv, found, allow):
        assert opt is tr.optim.optimizer and not allow
        grads = [p.grad for p in tr.model.parameters() if p.grad is not None]
        assert all(t.dtype == torch.float32 and t.is_cuda and t.is_contiguous() for t in grads)
        n = get_total_norm(grads, 2.0)
        power, value = torch.stack([inv, n]).tolist()
        fast = 1.0e-20 < power <= 1.0 and math.frexp(power)[0] == 0.5 and 1.0e-8 < value < 1.0e15
        tr.exponents.append([power, value if math.isfinite(value) else None, fast])
        if not fast:
            return base(opt, inv, found, allow)
        assert coverage.clip is None
        coverage.clip = inv * torch.clamp(0.1 / (n * inv + 1.0e-6), max=1.0)
        return {inv.device: found}

    def no_second_pass(model):
        if coverage.clip is None:
            clip(model)

    scaler._unscale_grads_ = normed
    tr.gradient_clipper = no_second_pass


if __name__ == "__main__":
    import check_clip
    import scaling
    import json
    import sys
    from pathlib import Path

    start = scaling.install

    def both(tr):
        start(tr)
        install(tr)

    scaling.install = both
    a, b = check_clip.test(False), check_clip.test(True)
    Path(sys.argv[1]).write_text(json.dumps(dict(base=a, candidate=b), indent=2) + "\n")
    assert a == b
