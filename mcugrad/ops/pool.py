"""Max / average pooling for NCHW and NHWC. avgpool divides by KH*KW (count_include_pad)."""
from __future__ import annotations

import array
import math

from mcugrad import _kernels as K
from mcugrad import tensor as T
from mcugrad.ops.conv import c_dims, out_hw, use_c

USE_C = True  # tests flip this to force the pure-Python path


def pool_strides(N, C, H, W, OH, OW, layout):
    if layout == "NCHW":
        return (C * H * W, H * W, W, 1), (C * OH * OW, OH * OW, OW, 1)
    if layout == "NHWC":
        return (H * W * C, 1, W * C, C), (OH * OW * C, 1, OW * C, C)
    raise ValueError(f"unknown layout {layout}")


# ---- kernels ------------------------------------------------------------------
def maxpool2d_forward(x, N, C, H, W, KH, KW, SH, SW, PH, PW, layout):
    """Returns (y, argmax_idx): argmax_idx[i] is the flat x index feeding y[i]."""
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    (xn, xc, xh, xw), (yn, yc, yh, yw) = pool_strides(N, C, H, W, OH, OW, layout)
    y = T.new(N * C * OH * OW)
    arg = array.array("i", [0]) * (N * C * OH * OW)
    if use_c(USE_C):
        getattr(K, f"maxpool2d_{layout.lower()}")(x, y, arg, *c_dims(N, C, H, W, layout),
                                                  KH, KW, SH, SW, PH, PW)
        return y, arg
    for n in range(N):
        for c in range(C):
            xb = n * xn + c * xc
            for oh in range(OH):
                for ow in range(OW):
                    best, bi = -math.inf, -1
                    for kh in range(KH):
                        ih = oh * SH - PH + kh
                        if ih < 0 or ih >= H:
                            continue
                        for kw in range(KW):
                            iw = ow * SW - PW + kw
                            if 0 <= iw < W:
                                i = xb + ih * xh + iw * xw
                                if x[i] > best:
                                    best, bi = x[i], i
                    oi = n * yn + c * yc + oh * yh + ow * yw
                    y[oi], arg[oi] = best, bi
    return y, arg


def maxpool2d_backward(dy, argmax_idx, x_numel):
    dx = T.new(x_numel)
    if use_c(USE_C):
        K.maxpool2d_bwd(dy, argmax_idx, dx, len(dy), x_numel)
        return dx
    for g, i in zip(dy, argmax_idx):
        if i >= 0:
            dx[i] += g
    return dx


def avgpool2d_forward(x, N, C, H, W, KH, KW, SH, SW, PH, PW, layout):
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    (xn, xc, xh, xw), (yn, yc, yh, yw) = pool_strides(N, C, H, W, OH, OW, layout)
    y = T.new(N * C * OH * OW)
    # ponytail: forward stays in Python on purpose. The C kernel sums in f32 and multiplies by
    # an f32 1/(KH*KW), which drifts >4 ULP from the f64-accumulating IR interpreter
    # (tests/test_trace.py). Cheap op (one global pool per net); dispatch once kernels.c
    # accumulates in double.
    inv = 1.0 / (KH * KW)
    for n in range(N):
        for c in range(C):
            xb = n * xn + c * xc
            for oh in range(OH):
                for ow in range(OW):
                    acc = 0.0
                    for kh in range(KH):
                        ih = oh * SH - PH + kh
                        if ih < 0 or ih >= H:
                            continue
                        for kw in range(KW):
                            iw = ow * SW - PW + kw
                            if 0 <= iw < W:
                                acc += x[xb + ih * xh + iw * xw]
                    y[n * yn + c * yc + oh * yh + ow * yw] = acc * inv
    return y


def avgpool2d_backward(dy, N, C, H, W, KH, KW, SH, SW, PH, PW, layout):
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    (xn, xc, xh, xw), (yn, yc, yh, yw) = pool_strides(N, C, H, W, OH, OW, layout)
    dx = T.new(N * C * H * W)
    if use_c(USE_C):
        getattr(K, f"avgpool2d_{layout.lower()}_bwd")(dy, dx, *c_dims(N, C, H, W, layout),
                                                      KH, KW, SH, SW, PH, PW)
        return dx
    inv = 1.0 / (KH * KW)
    for n in range(N):
        for c in range(C):
            xb = n * xn + c * xc
            for oh in range(OH):
                for ow in range(OW):
                    g = dy[n * yn + c * yc + oh * yh + ow * yw] * inv
                    for kh in range(KH):
                        ih = oh * SH - PH + kh
                        if ih < 0 or ih >= H:
                            continue
                        for kw in range(KW):
                            iw = ow * SW - PW + kw
                            if 0 <= iw < W:
                                dx[xb + ih * xh + iw * xw] += g
    return dx


# ---- ops ----------------------------------------------------------------------
def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def _dims(x, kernel, stride, padding):
    if x.ndim != 4:
        raise ValueError("pool needs a 4-D tensor")
    KH, KW = _pair(kernel)
    SH, SW = _pair(kernel if stride is None else stride)
    PH, PW = _pair(padding)
    N, C, H, W = x.shape if x.layout == "NCHW" else (x.shape[0], x.shape[3], x.shape[1], x.shape[2])
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    out_shape = (N, C, OH, OW) if x.layout == "NCHW" else (N, OH, OW, C)
    return (N, C, H, W, KH, KW, SH, SW, PH, PW, x.layout), out_shape


def maxpool2d(x, kernel, stride=None, padding=0):
    dims, out_shape = _dims(x, kernel, stride, padding)
    y, arg = maxpool2d_forward(x.data, *dims)

    def backward(g):
        return (maxpool2d_backward(g, arg, x.numel()),)
    return T.result(y, out_shape, (x,), backward, x.layout)


def avgpool2d(x, kernel, stride=None, padding=0):
    dims, out_shape = _dims(x, kernel, stride, padding)
    y = avgpool2d_forward(x.data, *dims)

    def backward(g):
        return (avgpool2d_backward(g, *dims),)
    return T.result(y, out_shape, (x,), backward, x.layout)
