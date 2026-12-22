"""Replace only the inner foreach operation during this optimizer's single-process step."""

import ctypes as c
import os
from pathlib import Path
import torch
import torch.optim.adam as adam


class Item(c.Structure):
    _fields_ = [(k, c.c_void_p) for k in "pgmv"] + [("n", c.c_int), ("start", c.c_int)]


def operation(wide):
    extra = {"near": 1, "twofold": 2, "hybrid": 3, "guard": 4, "reference": 5}
    library = "residual.so" if wide in extra else "writeback.so"
    mode = extra.get(wide, wide)
    lib = c.CDLL(str(Path(os.environ["ENIGMA_SAM3_LIB"]) / library))
    update = lib.update
    update.argtypes = [c.POINTER(Item), c.c_int, c.POINTER(c.c_double), c.c_int, c.c_void_p, c.c_void_p]
    original = adam._multi_tensor_adam

    def fused(
        params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, **kw
    ):
        if not params:
            return
        fused.ran = True
        b1, b2, lr, wd, eps = [kw[k] for k in ("beta1", "beta2", "lr", "weight_decay", "eps")]
        t = state_steps[0].item()
        dev = torch.device("cuda", torch.cuda.current_device())
        if (
            grad_scale is not None
            or found_inf is not None
            or not kw["decoupled_weight_decay"]
            or any(
                kw[k] for k in ["capturable", "maximize", "differentiable", "has_complex", "amsgrad"]
            )
            or not all(isinstance(v, float) for v in (b1, b2, lr, wd, eps))
            or b1 < 0.5
            or any(not s.is_cpu or s.item() != t for s in state_steps)
            or not all(
                p.dtype == torch.float32 and p.device == dev and p.is_contiguous() and p.numel() < 2**30
                for seq in (params, grads, exp_avgs, exp_avg_sqs)
                for p in seq
            )
        ):
            if fused.clip is not None:
                torch._foreach_mul_(grads, fused.clip)
            return original(
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                state_steps,
                grad_scale,
                found_inf,
                **kw,
            )
        torch._foreach_add_(state_steps, torch.tensor(1.0, device="cpu"), alpha=1.0)
        table = (Item * len(params))(
            *(
                Item(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel(), 0)
                for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs, strict=True)
            )
        )
        coef = (c.c_double * 11)(
            b1,
            b2,
            1 - lr * wd,
            -lr / (1 - b1 ** (t + 1)),
            (1 - b2 ** (t + 1)) ** 0.5,
            eps,
            -lr * wd,
            lr,
            wd,
            1 - b1 ** (t + 1),
            1 - b2 ** (t + 1),
        )
        status = update(
            table,
            len(params),
            coef,
            mode,
            torch.cuda.current_stream().cuda_stream,
            fused.clip.data_ptr() if fused.clip is not None else None,
        )
        if status:
            raise RuntimeError(f"CUDA error {status}")
        fused.n += sum(p.numel() for p in params)

    fused.n = 0
    fused.clip = None
    return fused


def install(opt, wide):
    original = opt.step
    fused = operation(wide)

    def call(*args, **kw):
        saved = adam._multi_tensor_adam
        try:
            adam._multi_tensor_adam = fused
            return original(*args, **kw)
        finally:
            adam._multi_tensor_adam = saved

    opt.step = call
    opt.coverage = fused
