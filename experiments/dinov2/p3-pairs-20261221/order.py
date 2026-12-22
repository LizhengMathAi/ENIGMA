import torch
import ctypes as ct
import subprocess
import tempfile
import os
import sys
import json
from pathlib import Path
from functools import lru_cache
from probe import measure, stats
from layout import matrix, rows


@lru_cache(None)
def module(src):
    with tempfile.TemporaryDirectory() as td:
        lib = Path(td) / "order.so"
        subprocess.run(
            [
                os.environ.get("CUDACXX", "nvcc"),
                "-std=c++17",
                "--shared",
                "-arch=sm_86",
                "-O3",
                "-Xcompiler=-fPIC",
                "--cudart=static",
                "-Xptxas=-v",
                str(Path(__file__).with_name(src + ".cu")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        m = ct.CDLL(str(lib))
        m.compute.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2 + [ct.c_void_p]
        return m


def run(z, variant=0, src="order"):
    assert (
        z.dtype == torch.float32
        and z.is_contiguous()
        and len(z) == 2
        and z.size(2) == 2304
        and z.is_cuda
    )
    n = z.size(1)
    buf = z.new_empty(72 * ((n + 63) // 64) * 64 * 128)
    y = z.new_empty((2, n, 768))
    err = module(src).compute(
        z.data_ptr(), buf.data_ptr(), y.data_ptr(), n, variant, torch.cuda.current_stream().cuda_stream
    )
    if err:
        raise RuntimeError(err)
    return y


def main(side, src, dst):
    y = rows(side)
    obj = dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"], src=src, tests={})
    for n in (8, 64, 128, 137, 1370):
        z = y[:, :n].contiguous()
        ref = matrix(z, "plain", 0)
        data = obj["tests"][n] = []
        for mode in range(8):
            out = run(z, mode, src)
            data.append(dict(mode=mode, **stats(out, ref)))
        print(n, [(a["mode"], a["diff"], "%.3g" % a["relative"]) for a in data], flush=True)
    for z in (y,):
        ref = matrix(z, "plain", 0)
        for mode in [None, min(data, key=lambda a: a["diff"])["mode"]]:
            tm, v = measure(lambda: matrix(z, "plain", 0) if mode is None else run(z, mode, src), 2)
            obj[str(mode)] = dict(**tm, **stats(v, ref))
            print(mode, obj[str(mode)], flush=True)
    (dst / f"s{side}.json").write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
