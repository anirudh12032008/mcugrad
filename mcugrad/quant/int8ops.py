"""Pure-stdlib, bit-exact Python mirror of mcugrad/codegen/kernels/mg_int8.{h,c}.

All runtime functions are integer-only (no float). int8 tensors are ``array.array('b')``,
int32 tensors ``array.array('i')``. Rounding formulas are documented in mg_int8.h and
mirrored here line for line. ``quantize_multiplier`` / ``softmax_exp_lut`` are compile-time
helpers and may use float.

``load_c()`` returns an object exposing the same function names backed by the C library
(built via the Makefile next to the C sources) so tests can compare the two byte for byte.
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
from array import array

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


# ---------------------------------------------------------------- rounding primitives
def _wrap32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


def _trunc_div(a: int, b: int) -> int:
    """C-style integer division (truncate toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def srdhm(a: int, b: int) -> int:
    """gemmlowp SaturatingRoundingDoublingHighMul."""
    if a == INT32_MIN and b == INT32_MIN:
        return INT32_MAX
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else (1 - (1 << 30))
    return _wrap32(_trunc_div(ab + nudge, 1 << 31))


def rdbpot(x: int, exponent: int) -> int:
    """gemmlowp RoundingDivideByPOT (round half away from zero)."""
    mask = (1 << exponent) - 1
    rem = x & mask
    thr = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> exponent) + (1 if rem > thr else 0)


def requant(acc: int, mult: int, shift: int) -> int:
    """TFLite MultiplyByQuantizedMultiplier."""
    ls = shift if shift > 0 else 0
    rs = 0 if shift > 0 else -shift
    return rdbpot(srdhm(_wrap32(acc << ls), mult), rs)


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else hi if v > hi else v


def _out_dim(n: int, k: int, s: int, p: int) -> int:
    return (n + 2 * p - k) // s + 1


# ---------------------------------------------------------------- compile-time helpers (float ok)
def quantize_multiplier(real: float) -> tuple[int, int]:
    """TFLite QuantizeMultiplier: real -> (mult_q31, shift), real ~= mult * 2^(shift-31)."""
    if real == 0.0:
        return 0, 0
    q, shift = math.frexp(real)
    q_fixed = int(math.copysign(math.floor(abs(q * (1 << 31)) + 0.5), q))
    if q_fixed == (1 << 31):
        q_fixed //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    # No shift > 30 clamp: TFLite applies one only under TFLITE_SINGLE_ROUNDING; this is the
    # double-rounding MultiplyByQuantizedMultiplier path (mg_int8.c), which has none.
    return q_fixed, shift


def softmax_exp_lut(x_scale: float, bits: int = 16) -> array:
    """exp_lut[d] = round(exp(-d * x_scale) * 2^bits), d in [0, 255]; exp_lut[0] = 2^bits > 0."""
    return array("i", [int(math.floor(math.exp(-d * x_scale) * (1 << bits) + 0.5)) for d in range(256)])


# ---------------------------------------------------------------- kernels
def conv2d_nhwc_s8(x, N, H, W, C, w, O, KH, KW, bias, SH, SW, PH, PW, groups,
                   x_zp, y_zp, out_mult, out_shift, act_min, act_max):
    OH, OW = _out_dim(H, KH, SH, PH), _out_dim(W, KW, SW, PW)
    CG, OG = C // groups, O // groups
    y = array("b", bytes(N * OH * OW * O))
    for n in range(N):
        for oy in range(OH):
            for ox in range(OW):
                for o in range(O):
                    g = o // OG
                    acc = bias[o]
                    for ky in range(KH):
                        iy = oy * SH - PH + ky
                        if iy < 0 or iy >= H:
                            continue  # padded tap: (x_zp - x_zp) * w == 0
                        for kx in range(KW):
                            ix = ox * SW - PW + kx
                            if ix < 0 or ix >= W:
                                continue
                            xb = ((n * H + iy) * W + ix) * C + g * CG
                            wb = ((o * KH + ky) * KW + kx) * CG
                            for ci in range(CG):
                                acc += (x[xb + ci] - x_zp) * w[wb + ci]
                    y[((n * OH + oy) * OW + ox) * O + o] = _clamp(
                        requant(acc, out_mult[o], out_shift[o]) + y_zp, act_min, act_max)
    return y


def fc_s8(x, N, K, w, M, bias, x_zp, y_zp, out_mult, out_shift, act_min, act_max):
    y = array("b", bytes(N * M))
    for n in range(N):
        for m in range(M):
            acc = bias[m]
            for k in range(K):
                acc += (x[n * K + k] - x_zp) * w[m * K + k]
            y[n * M + m] = _clamp(requant(acc, out_mult[m], out_shift[m]) + y_zp, act_min, act_max)
    return y


def _pool(x, N, H, W, C, KH, KW, SH, SW, PH, PW, act_min, act_max, reduce):
    OH, OW = _out_dim(H, KH, SH, PH), _out_dim(W, KW, SW, PW)
    y = array("b", bytes(N * OH * OW * C))
    for n in range(N):
        for oy in range(OH):
            for ox in range(OW):
                for c in range(C):
                    vals = [x[((n * H + iy) * W + ix) * C + c]
                            for iy in range(oy * SH - PH, oy * SH - PH + KH) if 0 <= iy < H
                            for ix in range(ox * SW - PW, ox * SW - PW + KW) if 0 <= ix < W]
                    y[((n * OH + oy) * OW + ox) * C + c] = _clamp(reduce(vals), act_min, act_max)
    return y


def maxpool2d_nhwc_s8(x, N, H, W, C, KH, KW, SH, SW, PH, PW, act_min, act_max):
    return _pool(x, N, H, W, C, KH, KW, SH, SW, PH, PW, act_min, act_max, max)


def _avg_round(vals):
    """TFLite: acc > 0 ? (acc + cnt/2)/cnt : (acc - cnt/2)/cnt with truncating division."""
    acc, cnt = sum(vals), len(vals)
    return _trunc_div(acc + cnt // 2, cnt) if acc > 0 else _trunc_div(acc - cnt // 2, cnt)


def avgpool2d_nhwc_s8(x, N, H, W, C, KH, KW, SH, SW, PH, PW, act_min, act_max):
    return _pool(x, N, H, W, C, KH, KW, SH, SW, PH, PW, act_min, act_max, _avg_round)


def add_s8(n, x1, x1_zp, x1_mult, x1_shift, x2, x2_zp, x2_mult, x2_shift,
           y_zp, out_mult, out_shift, act_min, act_max):
    y = array("b", bytes(n))
    for i in range(n):
        s1 = requant((x1[i] - x1_zp) << 20, x1_mult, x1_shift)
        s2 = requant((x2[i] - x2_zp) << 20, x2_mult, x2_shift)
        y[i] = _clamp(requant(s1 + s2, out_mult, out_shift) + y_zp, act_min, act_max)
    return y


def affine_s8(x, n, C, bias, x_zp, y_zp, out_mult, out_shift, act_min, act_max):
    """Per-channel requant of a flat tensor, channel = i % C: unfused bias_add / relu."""
    y = array("b", bytes(n))
    c = 0
    for i in range(n):
        y[i] = _clamp(requant(x[i] - x_zp, out_mult[c], out_shift[c]) + bias[c] + y_zp, act_min, act_max)
        c = c + 1 if c + 1 < C else 0
    return y


def softmax_s8(x, N, C, exp_lut):
    y = array("b", bytes(N * C))
    for n in range(N):
        row = x[n * C:(n + 1) * C]
        mx = max(row)
        es = [exp_lut[mx - v] for v in row]
        s = sum(es)
        for c, e in enumerate(es):
            y[n * C + c] = _clamp(((e << 8) + s // 2) // s - 128, -128, 127)
    return y


def pad_s8(x, N, H, W, C, PT, PB, PL, PR, y_zp):
    OH, OW = H + PT + PB, W + PL + PR
    y = array("b", [y_zp]) * (N * OH * OW * C)
    for n in range(N):
        for iy in range(H):
            for ix in range(W):
                src = ((n * H + iy) * W + ix) * C
                dst = ((n * OH + iy + PT) * OW + ix + PL) * C
                y[dst:dst + C] = x[src:src + C]
    return y


def transpose_nchw_to_nhwc_s8(x, N, C, H, W):
    y = array("b", bytes(N * C * H * W))
    for n in range(N):
        for c in range(C):
            for h in range(H):
                for w in range(W):
                    y[((n * H + h) * W + w) * C + c] = x[((n * C + c) * H + h) * W + w]
    return y


# ---------------------------------------------------------------- ctypes bridge to the C kernels
_KERNEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "codegen", "kernels")


def _p8(a: array):
    return (ctypes.c_int8 * len(a)).from_buffer(a)


def _p32(a):
    a = a if isinstance(a, array) else array("i", a)
    return (ctypes.c_int32 * len(a)).from_buffer(a)


class _CKernels:
    """Same names/signatures as the module-level Python functions, backed by libmgint8."""

    def __init__(self, lib: ctypes.CDLL):
        self._lib = lib
        lib.mg_requant_s32.restype = ctypes.c_int32
        lib.mg_requant_s32.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int]

    def requant(self, acc, mult, shift):
        return self._lib.mg_requant_s32(acc, mult, shift)

    def conv2d_nhwc_s8(self, x, N, H, W, C, w, O, KH, KW, bias, SH, SW, PH, PW, groups,
                       x_zp, y_zp, out_mult, out_shift, act_min, act_max):
        y = array("b", bytes(N * _out_dim(H, KH, SH, PH) * _out_dim(W, KW, SW, PW) * O))
        self._lib.mg_conv2d_nhwc_s8(_p8(x), N, H, W, C, _p8(w), O, KH, KW, _p32(bias), _p8(y),
                                    SH, SW, PH, PW, groups, x_zp, y_zp, _p32(out_mult), _p32(out_shift),
                                    act_min, act_max)
        return y

    def fc_s8(self, x, N, K, w, M, bias, x_zp, y_zp, out_mult, out_shift, act_min, act_max):
        y = array("b", bytes(N * M))
        self._lib.mg_fc_s8(_p8(x), N, K, _p8(w), M, _p32(bias), _p8(y), x_zp, y_zp,
                           _p32(out_mult), _p32(out_shift), act_min, act_max)
        return y

    def _pool(self, fn, x, N, H, W, C, KH, KW, SH, SW, PH, PW, act_min, act_max):
        y = array("b", bytes(N * _out_dim(H, KH, SH, PH) * _out_dim(W, KW, SW, PW) * C))
        fn(_p8(x), N, H, W, C, _p8(y), KH, KW, SH, SW, PH, PW, act_min, act_max)
        return y

    def maxpool2d_nhwc_s8(self, *a):
        return self._pool(self._lib.mg_maxpool2d_nhwc_s8, *a)

    def avgpool2d_nhwc_s8(self, *a):
        return self._pool(self._lib.mg_avgpool2d_nhwc_s8, *a)

    def add_s8(self, n, x1, x1_zp, x1_mult, x1_shift, x2, x2_zp, x2_mult, x2_shift,
               y_zp, out_mult, out_shift, act_min, act_max):
        y = array("b", bytes(n))
        self._lib.mg_add_s8(n, _p8(x1), x1_zp, x1_mult, x1_shift, _p8(x2), x2_zp, x2_mult, x2_shift,
                            _p8(y), y_zp, out_mult, out_shift, act_min, act_max)
        return y

    def affine_s8(self, x, n, C, bias, x_zp, y_zp, out_mult, out_shift, act_min, act_max):
        y = array("b", bytes(n))
        self._lib.mg_affine_s8(_p8(x), n, C, _p32(bias), _p8(y), x_zp, y_zp,
                               _p32(out_mult), _p32(out_shift), act_min, act_max)
        return y

    def softmax_s8(self, x, N, C, exp_lut):
        y = array("b", bytes(N * C))
        self._lib.mg_softmax_s8(_p8(x), N, C, _p32(exp_lut), _p8(y))
        return y

    def pad_s8(self, x, N, H, W, C, PT, PB, PL, PR, y_zp):
        y = array("b", bytes(N * (H + PT + PB) * (W + PL + PR) * C))
        self._lib.mg_pad_s8(_p8(x), N, H, W, C, _p8(y), PT, PB, PL, PR, y_zp)
        return y

    def transpose_nchw_to_nhwc_s8(self, x, N, C, H, W):
        y = array("b", bytes(N * C * H * W))
        self._lib.mg_transpose_nchw_to_nhwc_s8(_p8(x), N, C, H, W, _p8(y))
        return y


def load_c() -> _CKernels:
    """Build (if stale) and load libmgint8; returns an object mirroring this module's kernels."""
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib_path = os.path.join(_KERNEL_DIR, f"libmgint8.{ext}")
    srcs = [os.path.join(_KERNEL_DIR, f) for f in ("mg_int8.c", "mg_int8.h")]
    if not os.path.exists(lib_path) or os.path.getmtime(lib_path) < max(map(os.path.getmtime, srcs)):
        subprocess.run(["make", "-C", _KERNEL_DIR], check=True, capture_output=True)
    return _CKernels(ctypes.CDLL(lib_path))
