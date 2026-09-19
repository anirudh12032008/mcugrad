"""C kernel dispatch (USE_C=True) must match the pure-Python ops (USE_C=False) in fp32."""
from __future__ import annotations

import random

import pytest

from mcugrad import _kernels
from mcugrad.ops import conv, matmul, pool
from mcugrad.tensor import Tensor

pytestmark = pytest.mark.skipif(not _kernels.available(), reason="C kernels not built")
TOL = 1e-5
MODS = (conv, matmul, pool)


def _run(build_fn, use_c):
    """Forward + backward of sum(out * r) for a random projection r. Returns (out, grads)."""
    for m in MODS:
        m.USE_C = use_c
    try:
        random.seed(0)
        ins, out = build_fn()
        r = Tensor.rand(out.shape, layout=out.layout)
        (out * r).sum().backward()
        return list(out.data), [list(t.grad.data) for t in ins]
    finally:
        for m in MODS:
            m.USE_C = True


def _close(a, b):
    assert len(a) == len(b)
    assert max(abs(x - y) for x, y in zip(a, b)) <= TOL


def _check(build_fn):
    out_c, g_c = _run(build_fn, True)
    out_py, g_py = _run(build_fn, False)
    _close(out_c, out_py)
    for gc, gp in zip(g_c, g_py):
        _close(gc, gp)


def _img(N, C, H, W, layout):
    shape = (N, C, H, W) if layout == "NCHW" else (N, H, W, C)
    return Tensor.rand(shape, layout=layout, requires_grad=True)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("stride,pad", [(1, 0), (2, 1)])
def test_conv2d(layout, groups, stride, pad):
    C, O = 4, 8

    def build():
        x = _img(2, C, 7, 6, layout)
        wshape = (O, C // groups, 3, 3) if layout == "NCHW" else (O, 3, 3, C // groups)
        w = Tensor.rand(wshape, layout=layout, requires_grad=True)
        return (x, w), conv.conv2d(x, w, stride=stride, padding=pad, groups=groups)
    _check(build)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("op", [pool.maxpool2d, pool.avgpool2d])
@pytest.mark.parametrize("stride,pad", [(None, 0), (2, 1)])
def test_pool(layout, op, stride, pad):
    def build():
        x = _img(2, 3, 7, 6, layout)
        return (x,), op(x, 3, stride=stride, padding=pad)
    _check(build)


def test_matmul_2d():
    def build():
        a = Tensor.rand((5, 7), requires_grad=True)
        b = Tensor.rand((7, 3), requires_grad=True)
        return (a, b), a @ b
    _check(build)


@pytest.mark.parametrize("b_ndim", [2, 3])
def test_matmul_batched(b_ndim):
    def build():
        a = Tensor.rand((4, 5, 7), requires_grad=True)
        b = Tensor.rand((4, 7, 3) if b_ndim == 3 else (7, 3), requires_grad=True)
        return (a, b), a @ b
    _check(build)


def test_python_path_when_dtype_d():
    from mcugrad import tensor as T
    assert conv.use_c(True)
    T.DTYPE = "d"
    try:
        assert not conv.use_c(True)
    finally:
        T.DTYPE = "f"
