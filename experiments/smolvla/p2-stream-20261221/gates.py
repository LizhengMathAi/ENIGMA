"""Move the power of two into the normalized signed gate. Keep two roundings in its tail."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def approx(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def tail(x):
    e = tl.exp2(tl.abs(x) * 2.885390043258667)
    r = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[1.0 + e],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    half = tl.where(tl.abs(x) >= 9.010913848876953, 0.5, 0.5 - r)
    return tl.where(x < 0.0, 0.5 - half, 0.5 + half)


@triton.jit
def gate(z, METHOD: tl.constexpr):
    x = (z + (z * z * z) * 0.044715) * 0.7978845608028654
    if METHOD == 0:
        return (z * 0.5) * (1.0 + libdevice.tanh(x))
    elif METHOD == 2:
        return z * tl.fma(0.5, approx(x), 0.5)
    elif METHOD == 5:
        return z * tail(x)
    else:
        if METHOD == 3:
            t = x * x
            w = tl.fma(t, 0.01573968306183815, -0.05230396240949631)
            w = tl.fma(w, t, 0.13315297663211823)
            w = tl.fma(w, t, -0.33332768082618713)
            core = tl.fma(w * t, x, x)
        else:
            core = approx(x)
        return z * tl.where(tl.abs(x) < 0.6, tl.fma(0.5, core, 0.5), tail(x))
