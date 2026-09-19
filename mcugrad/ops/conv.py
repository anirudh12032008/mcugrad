"""2-D convolution with stride, padding, groups; layouts NCHW (weights OIHW) and NHWC (OHWI)."""
from __future__ import annotations

from mcugrad import _kernels as K
from mcugrad import tensor as T

USE_C = True  # tests flip this to force the pure-Python path
_c_ok: bool | None = None  # cached _kernels.available(); None = not yet probed


def use_c(flag: bool) -> bool:
    """True when the fp32 C kernels should be used: flag set, DTYPE 'f', library loads."""
    global _c_ok
    if not flag or T.DTYPE != "f":
        return False
    if _c_ok is None:
        _c_ok = K.available()
        if not _c_ok:
            print("mcugrad: C kernels unavailable (build/load failed); using pure-Python ops")
    return _c_ok


def c_dims(N, C, H, W, layout):
    """Dims in the order the C ABI expects: NCHW -> N,C,H,W; NHWC -> N,H,W,C."""
    return (N, C, H, W) if layout == "NCHW" else (N, H, W, C)


def out_hw(H, W, KH, KW, SH, SW, PH, PW):
    return (H + 2 * PH - KH) // SH + 1, (W + 2 * PW - KW) // SW + 1


def conv_strides(N, C, H, W, O, KH, KW, OH, OW, groups, layout):
    """(x, w, y) strides as (n/o, c, h, w) tuples for the given layout."""
    Cg = C // groups
    if layout == "NCHW":
        return (C * H * W, H * W, W, 1), (Cg * KH * KW, KH * KW, KW, 1), (O * OH * OW, OH * OW, OW, 1)
    if layout == "NHWC":
        return (H * W * C, 1, W * C, C), (KH * KW * Cg, 1, KW * Cg, Cg), (OH * OW * O, 1, OW * O, O)
    raise ValueError(f"unknown layout {layout}")


# ---- kernels (flat arrays + dims) -------------------------------------------
def _conv_c(name, a, b, out, N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout):
    fn = getattr(K, f"conv2d_{layout.lower()}{name}")
    fn(a, b, out, *c_dims(N, C, H, W, layout), O, KH, KW, SH, SW, PH, PW, groups)
    return out


def conv2d_forward(x, w, N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout):
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    if use_c(USE_C):
        return _conv_c("", x, w, T.new(N * O * OH * OW),
                       N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout)
    (xn, xc, xh, xw), (wo, wc, wh, ww), (yn, yo, yh, yw) = conv_strides(
        N, C, H, W, O, KH, KW, OH, OW, groups, layout)
    Cg, Og = C // groups, O // groups
    y = T.new(N * O * OH * OW)
    for n in range(N):
        for o in range(O):
            g = o // Og
            for oh in range(OH):
                ih0 = oh * SH - PH
                for ow in range(OW):
                    iw0 = ow * SW - PW
                    acc = 0.0
                    for ci in range(Cg):
                        xb, wb = n * xn + (g * Cg + ci) * xc, o * wo + ci * wc
                        for kh in range(KH):
                            ih = ih0 + kh
                            if ih < 0 or ih >= H:
                                continue
                            for kw in range(KW):
                                iw = iw0 + kw
                                if 0 <= iw < W:
                                    acc += x[xb + ih * xh + iw * xw] * w[wb + kh * wh + kw * ww]
                    y[n * yn + o * yo + oh * yh + ow * yw] = acc
    return y


def conv2d_backward_x(dy, w, N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout):
    if use_c(USE_C):
        return _conv_c("_dx", dy, w, T.new(N * C * H * W),
                       N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout)
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    (xn, xc, xh, xw), (wo, wc, wh, ww), (yn, yo, yh, yw) = conv_strides(
        N, C, H, W, O, KH, KW, OH, OW, groups, layout)
    Cg, Og = C // groups, O // groups
    dx = T.new(N * C * H * W)
    for n in range(N):
        for o in range(O):
            g = o // Og
            for oh in range(OH):
                ih0 = oh * SH - PH
                for ow in range(OW):
                    iw0 = ow * SW - PW
                    gy = dy[n * yn + o * yo + oh * yh + ow * yw]
                    for ci in range(Cg):
                        xb, wb = n * xn + (g * Cg + ci) * xc, o * wo + ci * wc
                        for kh in range(KH):
                            ih = ih0 + kh
                            if ih < 0 or ih >= H:
                                continue
                            for kw in range(KW):
                                iw = iw0 + kw
                                if 0 <= iw < W:
                                    dx[xb + ih * xh + iw * xw] += gy * w[wb + kh * wh + kw * ww]
    return dx


def conv2d_backward_w(dy, x, N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout):
    if use_c(USE_C):
        return _conv_c("_dw", dy, x, T.new(O * (C // groups) * KH * KW),
                       N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout)
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    (xn, xc, xh, xw), (wo, wc, wh, ww), (yn, yo, yh, yw) = conv_strides(
        N, C, H, W, O, KH, KW, OH, OW, groups, layout)
    Cg, Og = C // groups, O // groups
    dw = T.new(O * Cg * KH * KW)
    for n in range(N):
        for o in range(O):
            g = o // Og
            for oh in range(OH):
                ih0 = oh * SH - PH
                for ow in range(OW):
                    iw0 = ow * SW - PW
                    gy = dy[n * yn + o * yo + oh * yh + ow * yw]
                    for ci in range(Cg):
                        xb, wb = n * xn + (g * Cg + ci) * xc, o * wo + ci * wc
                        for kh in range(KH):
                            ih = ih0 + kh
                            if ih < 0 or ih >= H:
                                continue
                            for kw in range(KW):
                                iw = iw0 + kw
                                if 0 <= iw < W:
                                    dw[wb + kh * wh + kw * ww] += gy * x[xb + ih * xh + iw * xw]
    return dw


# ---- op -----------------------------------------------------------------------
def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def conv2d(x, w, stride=1, padding=0, groups=1):
    """x: 4-D in ``x.layout``; w: OIHW for NCHW, OHWI for NHWC. Bias is a separate add."""
    if x.ndim != 4 or w.ndim != 4:
        raise ValueError("conv2d needs 4-D x and w")
    layout = x.layout
    SH, SW = _pair(stride)
    PH, PW = _pair(padding)
    if layout == "NCHW":
        N, C, H, W = x.shape
        O, Cg, KH, KW = w.shape
    else:
        N, H, W, C = x.shape
        O, KH, KW, Cg = w.shape
    if Cg * groups != C or O % groups:
        raise ValueError(f"conv2d: C={C}, groups={groups}, w={w.shape} inconsistent")
    dims = (N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout)
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    y = conv2d_forward(x.data, w.data, *dims)
    out_shape = (N, O, OH, OW) if layout == "NCHW" else (N, OH, OW, O)

    def backward(g):
        return (conv2d_backward_x(g, w.data, *dims) if x.requires_grad else None,
                conv2d_backward_w(g, x.data, *dims) if w.requires_grad else None)
    return T.result(y, out_shape, (x, w), backward, layout)
