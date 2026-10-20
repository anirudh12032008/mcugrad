import numpy as np
import pytest
from conftest import from_np, rand, to_np

from mcugrad import ops
from mcugrad.gradcheck import gradcheck


def np_conv2d(x, w, stride, pad, groups):
    """Reference NCHW / OIHW conv (cross-correlation)."""
    N, C, H, W = x.shape
    O, Cg, KH, KW = w.shape
    xp = np.pad(x, [(0, 0), (0, 0), (pad, pad), (pad, pad)])
    OH, OW = (H + 2 * pad - KH) // stride + 1, (W + 2 * pad - KW) // stride + 1
    y = np.zeros((N, O, OH, OW))
    Og = O // groups
    for o in range(O):
        g = o // Og
        for i in range(OH):
            for j in range(OW):
                patch = xp[:, g * Cg:(g + 1) * Cg, i * stride:i * stride + KH, j * stride:j * stride + KW]
                y[:, o, i, j] = (patch * w[o]).sum(axis=(1, 2, 3))
    return y


CASES = [  # (C, O, k, stride, pad, groups)
    (2, 3, 3, 1, 0, 1),
    (2, 3, 3, 2, 1, 1),
    (4, 4, 3, 1, 1, 2),
    (3, 3, 3, 2, 1, 3),  # depthwise
    (2, 2, 2, 1, 0, 1),  # even kernel
]


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("C,O,k,stride,pad,groups", CASES)
def test_conv2d_forward_vs_numpy(layout, C, O, k, stride, pad, groups):
    x = np.random.randn(2, C, 5, 5)
    w = np.random.randn(O, C // groups, k, k)
    ref = np_conv2d(x, w, stride, pad, groups)
    if layout == "NCHW":
        y = ops.conv2d(from_np(x), from_np(w), stride, pad, groups)
        got = to_np(y)
    else:
        y = ops.conv2d(from_np(x.transpose(0, 2, 3, 1), "NHWC"), from_np(w.transpose(0, 2, 3, 1)),
                       stride, pad, groups)
        assert y.layout == "NHWC"
        got = to_np(y).transpose(0, 3, 1, 2)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("C,O,k,stride,pad,groups", CASES)
def test_conv2d_grad(layout, C, O, k, stride, pad, groups):
    xs = (1, C, 5, 5) if layout == "NCHW" else (1, 5, 5, C)
    ws = (O, C // groups, k, k) if layout == "NCHW" else (O, k, k, C // groups)
    assert gradcheck(lambda x, w: ops.conv2d(x, w, stride, pad, groups), [rand(xs, layout), rand(ws)])


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_conv2d_1xk_on_height1(layout):
    """Time-series shape used by fall_cnn: H=1, (1,5) kernel, (0,2) pad, then (1,2) pool."""
    C, O, T = 3, 4, 9
    xs = (1, C, 1, T) if layout == "NCHW" else (1, 1, T, C)
    ws = (O, C, 1, 5) if layout == "NCHW" else (O, 1, 5, C)

    def f(x, w):
        return ops.maxpool2d(ops.conv2d(x, w, 1, (0, 2), 1), (1, 2), None, 0)

    y = f(rand(xs, layout), rand(ws))
    assert y.shape == ((1, O, 1, T // 2) if layout == "NCHW" else (1, 1, T // 2, O))
    assert gradcheck(f, [rand(xs, layout), rand(ws)])


def test_conv2d_shape_errors():
    with pytest.raises(ValueError):
        ops.conv2d(rand((1, 3, 4, 4)), rand((2, 2, 3, 3)))
