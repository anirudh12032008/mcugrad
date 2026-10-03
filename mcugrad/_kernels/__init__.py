"""ctypes loader for the fp32 C kernels in kernels.c.

    from mcugrad import _kernels as K
    K.matmul(A, B, C, M, K, N, transA=0, transB=0, accumulate=0)

Buffers are ``array.array('f')`` (``array.array('i')`` for argmax); dims are ints.
Wrapper names are the C symbols without the ``mg_`` / ``_f32`` affixes.
"""
from __future__ import annotations

import array
import ctypes
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_LIB = _HERE / ("libmcugrad.dylib" if sys.platform == "darwin" else "libmcugrad.so")
_lib: ctypes.CDLL | None = None

# symbol -> arg codes. f: const float*, F: float* (out), C: const int*, I: int* (out), i: int,
# X: double* scratch, D: double
_CONV = "ffF" + "i" * 12
_CONV_FUSED = "fffF" + "i" * 13  # x, w, bias, y, dims..., groups, relu
_POOL = "fF" + "i" * 10
_SIGS = {
    "mg_matmul_f32": "ffF" + "i" * 6,
    "mg_conv2d_nchw_f32": _CONV, "mg_conv2d_nchw_dx_f32": _CONV, "mg_conv2d_nchw_dw_f32": _CONV,
    "mg_conv2d_nhwc_f32": _CONV, "mg_conv2d_nhwc_dx_f32": _CONV, "mg_conv2d_nhwc_dw_f32": _CONV,
    "mg_conv2d_nchw_fused_f32": _CONV_FUSED, "mg_conv2d_nhwc_fused_f32": _CONV_FUSED,
    "mg_maxpool2d_nchw_f32": "fFI" + "i" * 10,
    "mg_maxpool2d_nhwc_f32": "fFI" + "i" * 10,
    "mg_maxpool2d_bwd_f32": "fCF" + "i" * 2,
    "mg_avgpool2d_nchw_f32": _POOL, "mg_avgpool2d_nchw_bwd_f32": _POOL,
    "mg_avgpool2d_nhwc_f32": _POOL, "mg_avgpool2d_nhwc_bwd_f32": _POOL,
    "mg_avgpool2d_nchw_f64acc_f32": _POOL, "mg_avgpool2d_nhwc_f64acc_f32": _POOL,
    "mg_bn_stats_f32": "fFFX" + "i" * 6,
    "mg_bn_fwd_f32": "fffffFXD" + "i" * 5,
    "mg_bn_bwd_f32": "fffffFFFXD" + "i" * 7,
    "mg_relu_f32": "fFi", "mg_relu_bwd_f32": "ffFi", "mg_add_f32": "ffFi",
    "mg_sgd_f32": "FfFiDDDii",
    "mg_adam_f32": "FfFFiDDDDDD",
}
_CTYPE = {
    "f": ctypes.POINTER(ctypes.c_float), "F": ctypes.POINTER(ctypes.c_float),
    "C": ctypes.POINTER(ctypes.c_int), "I": ctypes.POINTER(ctypes.c_int),
    "i": ctypes.c_int, "X": ctypes.POINTER(ctypes.c_double), "D": ctypes.c_double,
}


_PTR = {"f": ("f", ctypes.c_float), "F": ("f", ctypes.c_float), "C": ("i", ctypes.c_int),
        "I": ("i", ctypes.c_int), "X": ("d", ctypes.c_double)}


def _buf(arr: array.array, code: str):
    want, ct = _PTR[code]
    if not isinstance(arr, array.array) or arr.typecode != want:
        raise TypeError(f"expected array.array('{want}'), got {type(arr).__name__}")
    return (ct * len(arr)).from_buffer(arr)


def build() -> Path:
    subprocess.run(["make", "-C", str(_HERE)], check=True, stdout=subprocess.DEVNULL)
    return _LIB


def load() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        if not _LIB.exists() or _LIB.stat().st_mtime < (_HERE / "kernels.c").stat().st_mtime:
            build()
        _lib = ctypes.CDLL(str(_LIB))
        for name, codes in _SIGS.items():
            fn = getattr(_lib, name)
            fn.argtypes = [_CTYPE[c] for c in codes]
            fn.restype = None
    return _lib


def available() -> bool:
    try:
        load()
        return True
    except (OSError, subprocess.CalledProcessError, FileNotFoundError):
        return False


def _wrap(name: str, codes: str):
    def call(*args):
        if len(args) != len(codes):
            raise TypeError(f"{name} takes {len(codes)} args, got {len(args)}")
        lib = load()
        cargs = [_buf(a, c) if c in _PTR else float(a) if c == "D" else int(a)
                 for a, c in zip(args, codes)]
        getattr(lib, name)(*cargs)
    call.__name__ = name[3:-4]
    call.__doc__ = f"{name}({' '.join(codes)})"
    return call


for _name, _codes in _SIGS.items():
    globals()[_name[3:-4]] = _wrap(_name, _codes)
del _name, _codes

__all__ = ["load", "build", "available", *(n[3:-4] for n in _SIGS)]
