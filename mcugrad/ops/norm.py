"""BatchNorm2d over (N, H, W) per channel, layouts NCHW / NHWC."""
from __future__ import annotations

import array
import math
import sys

from mcugrad import _kernels as K
from mcugrad import tensor as T
from mcugrad.ops.conv import use_c

USE_C = True  # C kernels compute the same f64 expressions, so results are bit-identical
_NEUMAIER = int(sys.version_info >= (3, 12))  # sum() over floats is compensated from 3.12


def _work(n):
    return array.array("d", bytes(8 * n))


def bn_strides(N, C, H, W, layout):
    if layout == "NCHW":
        return C * H * W, H * W, W, 1
    if layout == "NHWC":
        return H * W * C, 1, W * C, C
    raise ValueError(f"unknown layout {layout}")


def _positions(N, C, H, W, layout):
    """Per channel, the list of flat indices belonging to that channel."""
    sn, sc, sh, sw = bn_strides(N, C, H, W, layout)
    return [[n * sn + c * sc + h * sh + w * sw
             for n in range(N) for h in range(H) for w in range(W)] for c in range(C)]


# ---- kernels ------------------------------------------------------------------
def batchnorm2d_stats(x, N, C, H, W, layout):
    """Per-channel (mean, biased variance)."""
    m = N * H * W
    mean, var = T.new(C), T.new(C)
    if use_c(USE_C):
        bn_strides(N, C, H, W, layout)  # validates layout
        K.bn_stats(x, mean, var, _work(3 * C), N, C, H, W, int(layout == "NHWC"), _NEUMAIER)
        return mean, var
    for c, pos in enumerate(_positions(N, C, H, W, layout)):
        mu = sum(x[i] for i in pos) / m
        mean[c] = mu
        var[c] = sum((x[i] - mu) ** 2 for i in pos) / m
    return mean, var


def batchnorm2d_forward(x, gamma, beta, mean, var, eps, N, C, H, W, layout):
    y = T.new(N * C * H * W)
    if use_c(USE_C):
        bn_strides(N, C, H, W, layout)
        K.bn_fwd(x, gamma, beta, mean, var, y, _work(2 * C), eps, N, C, H, W, int(layout == "NHWC"))
        return y
    for c, pos in enumerate(_positions(N, C, H, W, layout)):
        s = gamma[c] / math.sqrt(var[c] + eps)
        b = beta[c] - mean[c] * s
        for i in pos:
            y[i] = x[i] * s + b
    return y


def batchnorm2d_backward(dy, x, gamma, mean, var, eps, N, C, H, W, layout, training):
    """Returns (dx, dgamma, dbeta). In training mode mean/var depend on x."""
    m = N * H * W
    dx, dgamma, dbeta = T.new(N * C * H * W), T.new(C), T.new(C)
    if use_c(USE_C):
        bn_strides(N, C, H, W, layout)
        K.bn_bwd(dy, x, gamma, mean, var, dx, dgamma, dbeta, _work(6 * C), eps,
                 N, C, H, W, int(layout == "NHWC"), int(bool(training)), _NEUMAIER)
        return dx, dgamma, dbeta
    for c, pos in enumerate(_positions(N, C, H, W, layout)):
        rstd = 1.0 / math.sqrt(var[c] + eps)
        xhat = [(x[i] - mean[c]) * rstd for i in pos]
        g = [dy[i] for i in pos]
        sg = sum(g)
        sgx = sum(a * b for a, b in zip(g, xhat))
        dgamma[c], dbeta[c] = sgx, sg
        k = gamma[c] * rstd
        if training:
            for i, gi, xh in zip(pos, g, xhat):
                dx[i] = k * (gi - sg / m - xh * sgx / m)
        else:
            for i, gi in zip(pos, g):
                dx[i] = k * gi
    return dx, dgamma, dbeta


# ---- op -----------------------------------------------------------------------
def batchnorm2d(x, gamma, beta, running_mean, running_var, training=True, momentum=0.1, eps=1e-5):
    """Train: batch stats + in-place running-stat update (unbiased var). Eval: running stats."""
    if x.ndim != 4:
        raise ValueError("batchnorm2d needs a 4-D tensor")
    layout = x.layout
    N, C, H, W = x.shape if layout == "NCHW" else (x.shape[0], x.shape[3], x.shape[1], x.shape[2])
    if training:
        mean, var = batchnorm2d_stats(x.data, N, C, H, W, layout)
        m = N * H * W
        rm, rv = running_mean.data, running_var.data
        for c in range(C):
            rm[c] = (1 - momentum) * rm[c] + momentum * mean[c]
            rv[c] = (1 - momentum) * rv[c] + momentum * var[c] * m / max(m - 1, 1)
    else:
        mean, var = running_mean.data, running_var.data
    y = batchnorm2d_forward(x.data, gamma.data, beta.data, mean, var, eps, N, C, H, W, layout)

    def backward(g):
        return batchnorm2d_backward(g, x.data, gamma.data, mean, var, eps,
                                    N, C, H, W, layout, training)
    return T.result(y, x.shape, (x, gamma, beta), backward, layout)
