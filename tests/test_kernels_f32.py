"""numpy-oracle tests for mcugrad/_kernels/kernels.c (fp32 training kernels).

Run with pytest, or directly: python3 tests/test_kernels_f32.py
"""
from __future__ import annotations

import array
import itertools
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import pytest
except ImportError:  # allow running without pytest
    pytest = None

RTOL, ATOL = 1e-5, 1e-5
_K = None


def setup_module(_=None):
    global _K
    if shutil.which("cc") is None and shutil.which("gcc") is None:
        msg = "no C compiler (cc/gcc) on PATH; cannot build libmcugrad"
        if pytest:
            pytest.skip(msg, allow_module_level=True)
        raise RuntimeError(msg)
    from mcugrad import _kernels
    try:
        _kernels.build()
    except subprocess.CalledProcessError as e:
        msg = f"make failed for mcugrad/_kernels: {e}"
        if pytest:
            pytest.skip(msg, allow_module_level=True)
        raise RuntimeError(msg)
    assert _kernels.available()
    _K = _kernels


def f32(a):
    return array.array("f", np.ascontiguousarray(a, dtype=np.float32).ravel().tolist())


def zeros_f(n):
    return array.array("f", bytes(4 * n))


def to_np(arr, shape):
    return np.frombuffer(arr, dtype=np.float32 if arr.typecode == "f" else np.int32).reshape(shape)


def rng():
    return np.random.default_rng(0)


# ---------------------------------------------------------------- oracles (NCHW)

def out_hw(H, W, KH, KW, SH, SW, PH, PW):
    return (H + 2 * PH - KH) // SH + 1, (W + 2 * PW - KW) // SW + 1


def ref_conv(x, w, SH, SW, PH, PW, groups):
    """x[N,C,H,W], w[O,C/g,KH,KW] -> y[N,O,OH,OW] (float64)."""
    N, C, H, W = x.shape
    O, Cg, KH, KW = w.shape
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    xp = np.pad(x, ((0, 0), (0, 0), (PH, PH), (PW, PW)))
    y = np.zeros((N, O, OH, OW))
    Og = O // groups
    for o in range(O):
        g = o // Og
        for kh in range(KH):
            for kw in range(KW):
                patch = xp[:, g * Cg:(g + 1) * Cg, kh:kh + SH * OH:SH, kw:kw + SW * OW:SW]
                y[:, o] += np.einsum("nchw,c->nhw", patch, w[o, :, kh, kw])
    return y


def ref_conv_grads(x, w, dy, SH, SW, PH, PW, groups):
    N, C, H, W = x.shape
    O, Cg, KH, KW = w.shape
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    xp = np.pad(x, ((0, 0), (0, 0), (PH, PH), (PW, PW)))
    dxp = np.zeros_like(xp)
    dw = np.zeros_like(w)
    Og = O // groups
    for o in range(O):
        g = o // Og
        cs = slice(g * Cg, (g + 1) * Cg)
        for kh in range(KH):
            for kw in range(KW):
                hs, ws_ = slice(kh, kh + SH * OH, SH), slice(kw, kw + SW * OW, SW)
                dw[o, :, kh, kw] = np.einsum("nchw,nhw->c", xp[:, cs, hs, ws_], dy[:, o])
                dxp[:, cs, hs, ws_] += np.einsum("nhw,c->nchw", dy[:, o], w[o, :, kh, kw])
    return dxp[:, :, PH:PH + H, PW:PW + W], dw


def ref_pool(x, KH, KW, SH, SW, PH, PW, mode):
    N, C, H, W = x.shape
    OH, OW = out_hw(H, W, KH, KW, SH, SW, PH, PW)
    fill = -np.inf if mode == "max" else 0.0
    xp = np.pad(x, ((0, 0), (0, 0), (PH, PH), (PW, PW)), constant_values=fill)
    win = np.stack([xp[:, :, kh:kh + SH * OH:SH, kw:kw + SW * OW:SW]
                    for kh in range(KH) for kw in range(KW)], axis=-1)
    return win.max(-1) if mode == "max" else win.sum(-1) / (KH * KW)


# ---------------------------------------------------------------- matmul

def test_matmul():
    r = rng()
    M, K, N = 5, 7, 6
    for tA, tB, acc in itertools.product((0, 1), (0, 1), (0, 1)):
        A = r.standard_normal((K, M) if tA else (M, K)).astype(np.float32)
        B = r.standard_normal((N, K) if tB else (K, N)).astype(np.float32)
        C0 = r.standard_normal((M, N)).astype(np.float32)
        opA, opB = (A.T if tA else A), (B.T if tB else B)
        want = opA.astype(np.float64) @ opB.astype(np.float64) + (C0 if acc else 0)
        Cb = f32(C0)
        _K.matmul(f32(A), f32(B), Cb, M, K, N, tA, tB, acc)
        np.testing.assert_allclose(to_np(Cb, (M, N)), want, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------- conv2d

CONV_CASES = [  # (C, O, groups, stride, pad)
    (3, 4, 1, 1, 0), (3, 4, 1, 1, 1), (3, 4, 1, 2, 0), (3, 4, 1, 2, 1),
    (4, 4, 4, 1, 0), (4, 4, 4, 1, 1), (4, 4, 4, 2, 0), (4, 4, 4, 2, 1),  # depthwise
    (4, 8, 2, 2, 1),
]


def _conv_case(layout, C, O, groups, s, p):
    r = rng()
    N, H, W, KH, KW = 2, 6, 5, 3, 3
    x = r.standard_normal((N, C, H, W)).astype(np.float32)
    w = r.standard_normal((O, C // groups, KH, KW)).astype(np.float32)
    y = ref_conv(x, w, s, s, p, p, groups)
    dy = r.standard_normal(y.shape).astype(np.float32)
    dx, dw = ref_conv_grads(x, w, dy, s, s, p, p, groups)
    OH, OW = y.shape[2:]
    if layout == "nchw":
        dims = (N, C, H, W, O, KH, KW, s, s, p, p, groups)
        bx, bw, by, bdy = x, w, y, dy
    else:
        dims = (N, H, W, C, O, KH, KW, s, s, p, p, groups)
        bx, by, bdy = x.transpose(0, 2, 3, 1), y.transpose(0, 2, 3, 1), dy.transpose(0, 2, 3, 1)
        bw = w.transpose(0, 2, 3, 1)
    fwd, fdx, fdw = (getattr(_K, f"conv2d_{layout}{sfx}") for sfx in ("", "_dx", "_dw"))

    out = zeros_f(by.size)
    fwd(f32(bx), f32(bw), out, *dims)
    np.testing.assert_allclose(to_np(out, by.shape), by, rtol=RTOL, atol=ATOL)

    out = f32(np.full(bx.shape, 99.0))  # must be overwritten, not accumulated
    fdx(f32(bdy), f32(bw), out, *dims)
    want = dx if layout == "nchw" else dx.transpose(0, 2, 3, 1)
    np.testing.assert_allclose(to_np(out, bx.shape), want, rtol=RTOL, atol=ATOL)

    out = f32(np.full(bw.shape, 99.0))
    fdw(f32(bdy), f32(bx), out, *dims)
    want = dw if layout == "nchw" else dw.transpose(0, 2, 3, 1)
    np.testing.assert_allclose(to_np(out, bw.shape), want, rtol=RTOL, atol=ATOL)


def test_conv2d_nchw():
    for case in CONV_CASES:
        _conv_case("nchw", *case)


def test_conv2d_nhwc():
    for case in CONV_CASES:
        _conv_case("nhwc", *case)


def test_conv2d_dw_finite_difference():
    """Independent check of dw against finite differences of the forward kernel."""
    r = rng()
    N, C, H, W, O, KH, KW, s, p, g = 1, 2, 5, 5, 2, 3, 3, 2, 1, 1
    dims = (N, C, H, W, O, KH, KW, s, s, p, p, g)
    x = r.standard_normal((N, C, H, W)).astype(np.float32)
    w = r.standard_normal((O, C, KH, KW)).astype(np.float32)
    OH, OW = out_hw(H, W, KH, KW, s, s, p, p)
    dy = r.standard_normal((N, O, OH, OW)).astype(np.float32)

    def loss(wv):
        y = zeros_f(N * O * OH * OW)
        _K.conv2d_nchw(f32(x), f32(wv), y, *dims)
        return float((to_np(y, dy.shape).astype(np.float64) * dy).sum())

    dw = zeros_f(w.size)
    _K.conv2d_nchw_dw(f32(dy), f32(x), dw, *dims)
    dw = to_np(dw, w.shape)
    eps = 1e-2
    for idx in [(0, 0, 0, 0), (1, 1, 2, 2), (0, 1, 1, 0)]:
        wp, wm = w.copy(), w.copy()
        wp[idx] += eps
        wm[idx] -= eps
        fd = (loss(wp) - loss(wm)) / (2 * eps)
        assert abs(fd - dw[idx]) < 1e-2 * max(1.0, abs(dw[idx])), (idx, fd, dw[idx])


# ---------------------------------------------------------------- pooling

POOL_CASES = [(2, 2, 1, 0), (2, 2, 2, 0), (3, 3, 1, 1), (3, 3, 2, 1), (2, 3, 2, 1)]


def _pool_bufs(layout, x):
    return x if layout == "nchw" else x.transpose(0, 2, 3, 1)


def _dims(layout, N, C, H, W):
    return (N, C, H, W) if layout == "nchw" else (N, H, W, C)


def _maxpool_case(layout, KH, KW, s, p):
    r = rng()
    N, C, H, W = 2, 3, 6, 5
    x = r.standard_normal((N, C, H, W)).astype(np.float32)
    OH, OW = out_hw(H, W, KH, KW, s, s, p, p)
    y = ref_pool(x, KH, KW, s, s, p, p, "max")
    bx, by = _pool_bufs(layout, x), _pool_bufs(layout, y)
    dims = (*_dims(layout, N, C, H, W), KH, KW, s, s, p, p)

    out, arg = zeros_f(by.size), array.array("i", bytes(4 * by.size))
    getattr(_K, f"maxpool2d_{layout}")(f32(bx), out, arg, *dims)
    np.testing.assert_allclose(to_np(out, by.shape), by, rtol=RTOL, atol=ATOL)
    arg_np = to_np(arg, by.shape)
    assert (arg_np >= 0).all()
    np.testing.assert_array_equal(bx.ravel()[arg_np], by)  # argmax points at the max

    # backward: dx = scatter(dy, argmax); oracle via one-hot on a distinct-valued x
    dy = r.standard_normal(by.shape).astype(np.float32)
    want = np.zeros(bx.size)
    np.add.at(want, arg_np.ravel(), dy.ravel().astype(np.float64))
    dx = f32(np.full(bx.size, 99.0))
    _K.maxpool2d_bwd(f32(dy), arg, dx, by.size, bx.size)
    np.testing.assert_allclose(to_np(dx, (bx.size,)), want, rtol=RTOL, atol=ATOL)


def _avgpool_case(layout, KH, KW, s, p):
    r = rng()
    N, C, H, W = 2, 3, 6, 5
    x = r.standard_normal((N, C, H, W)).astype(np.float32)
    y = ref_pool(x, KH, KW, s, s, p, p, "avg")
    bx, by = _pool_bufs(layout, x), _pool_bufs(layout, y)
    dims = (*_dims(layout, N, C, H, W), KH, KW, s, s, p, p)

    out = zeros_f(by.size)
    getattr(_K, f"avgpool2d_{layout}")(f32(bx), out, *dims)
    np.testing.assert_allclose(to_np(out, by.shape), by, rtol=RTOL, atol=ATOL)

    # backward oracle: avgpool is linear, so dx = J^T dy; J built column by column.
    dy = r.standard_normal(by.shape).astype(np.float32)
    J = np.stack([ref_pool(e.reshape(x.shape), KH, KW, s, s, p, p, "avg").ravel()
                  for e in np.eye(x.size)], axis=1)  # [y.size, x.size] in NCHW order
    dx_nchw = (J.T @ _pool_bufs("nchw", dy if layout == "nchw" else dy.transpose(0, 3, 1, 2)).ravel()
               ).reshape(x.shape)
    want = _pool_bufs(layout, dx_nchw)
    dx = f32(np.full(bx.size, 99.0))
    getattr(_K, f"avgpool2d_{layout}_bwd")(f32(dy), dx, *dims)
    np.testing.assert_allclose(to_np(dx, bx.shape), want, rtol=RTOL, atol=ATOL)


def test_maxpool2d_nchw():
    for case in POOL_CASES:
        _maxpool_case("nchw", *case)


def test_maxpool2d_nhwc():
    for case in POOL_CASES:
        _maxpool_case("nhwc", *case)


def test_avgpool2d_nchw():
    for case in POOL_CASES:
        _avgpool_case("nchw", *case)


def test_avgpool2d_nhwc():
    for case in POOL_CASES:
        _avgpool_case("nhwc", *case)


def test_maxpool_all_padding_window():
    # 1x1 input, k=1, s=1, p=1 -> 3x3 output; only the centre window sees real data.
    x = f32(np.array([[[[1.5]]]], dtype=np.float32))
    y, arg = zeros_f(9), array.array("i", bytes(36))
    _K.maxpool2d_nchw(x, y, arg, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    assert list(arg) == [-1, -1, -1, -1, 0, -1, -1, -1, -1], list(arg)
    assert y[4] == 1.5 and all(v == -np.inf for i, v in enumerate(y) if i != 4)
    dx = zeros_f(1)
    _K.maxpool2d_bwd(f32(range(1, 10)), arg, dx, 9, 1)
    assert list(dx) == [5.0]


if __name__ == "__main__":
    setup_module()
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} PASSED")
    print("all tests passed")
