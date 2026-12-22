"""Search only CUDA BF16 contractions with FP32 accumulation, zero scratch and no split K."""

from functools import lru_cache
import ctypes as ct
import tempfile
import subprocess
import os
from pathlib import Path
import torch


@lru_cache(maxsize=1)
def lib():
    base = Path(torch.__file__).resolve().parent.parent / "nvidia"
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    files = [base / "cublas/lib/libcublasLt.so.12", cuda / "lib64/libcublasLt.so.12"]
    so = next(p for p in files if p.exists())
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "lt.so"
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O3",
                "-I" + str(base / "cublas/include"),
                "-I" + str(cuda / "include"),
                str(Path(__file__).with_name("tune.cpp")),
                str(so),
                "-o",
                str(out),
            ],
            check=True,
        )
        f = ct.CDLL(str(out))
    ptr = ct.c_void_p
    f.create.argtypes = [ct.POINTER(ptr)] + [ct.c_int] * 4 + [ptr]
    f.release.argtypes = [ptr]
    f.release.restype = None
    f.attr.argtypes = [ptr, ct.c_int, ct.c_int]
    f.run.argtypes = [ptr, ct.c_int] + [ptr] * 4
    f.version.restype = ct.c_size_t
    return f


class Layout:
    def __init__(self, m, w, bias=None, trans=False):
        f = lib()
        n, k = w.shape
        assert w.dtype == torch.bfloat16 and w.is_cuda
        self.m, self.n, self.k = m, n, k
        self.weight = w.T.contiguous() if trans else w.contiguous()
        self.bias = bias
        if bias is not None:
            assert (
                bias.dtype == w.dtype
                and bias.is_contiguous()
                and bias.shape == (n,)
                and bias.device == w.device
            )
        self.ptr = ct.c_void_p()
        self.free = f.release
        self.launch = f.run
        self.count = f.create(
            ct.byref(self.ptr), m, n, k, int(trans), bias.data_ptr() if bias is not None else None
        )
        self.codes = [[f.attr(self.ptr, i, j) for j in range(7)] for i in range(self.count)]

    def __del__(self):
        if getattr(self, "ptr", None):
            self.free(self.ptr)

    def apply(self, x, i, weight=None):
        w = self.weight if weight is None else weight
        assert w.is_contiguous() and w.dtype == x.dtype and w.numel() == self.n * self.k
        assert x.is_contiguous() and x.numel() == self.m * self.k and x.shape[-1] == self.k
        assert (
            torch.cuda.current_device() == x.device.index
            and x.device == w.device
            and x.dtype == torch.bfloat16
        )
        assert (
            x.data_ptr() % 16 == w.data_ptr() % 16 == 0
            and self.codes[i][2] in (0, 1)
            and self.codes[i][3] == 0
        )
        y = x.new_empty((*x.shape[:-1], self.n))
        err = self.launch(
            self.ptr,
            i,
            x.data_ptr(),
            w.data_ptr(),
            y.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"Matmul error {err}")
        return y
