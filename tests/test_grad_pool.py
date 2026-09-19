import numpy as np
import pytest

from conftest import from_np, rand, to_np
from mcugrad import ops
from mcugrad.gradcheck import gradcheck


def np_pool(x, k, s, p, mode):
    N, C, H, W = x.shape
    fill = -np.inf if mode == "max" else 0.0
    xp = np.pad(x, [(0, 0), (0, 0), (p, p), (p, p)], constant_values=fill)
    OH, OW = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    y = np.zeros((N, C, OH, OW))
    for i in range(OH):
        for j in range(OW):
            win = xp[:, :, i * s:i * s + k, j * s:j * s + k]
            y[:, :, i, j] = win.max(axis=(2, 3)) if mode == "max" else win.sum(axis=(2, 3)) / (k * k)
    return y


CASES = [(2, 2, 0), (3, 2, 1), (2, 1, 0), (3, 1, 1)]  # (k, stride, pad)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("mode", ["max", "avg"])
@pytest.mark.parametrize("k,s,p", CASES)
def test_pool_forward_vs_numpy(layout, mode, k, s, p):
    fn = ops.maxpool2d if mode == "max" else ops.avgpool2d
    x = np.random.randn(2, 3, 6, 5)
    ref = np_pool(x, k, s, p, mode)
    if layout == "NCHW":
        got = to_np(fn(from_np(x), k, s, p))
    else:
        y = fn(from_np(x.transpose(0, 2, 3, 1), "NHWC"), k, s, p)
        assert y.layout == "NHWC"
        got = to_np(y).transpose(0, 3, 1, 2)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("mode", ["max", "avg"])
@pytest.mark.parametrize("k,s,p", CASES)
def test_pool_grad(layout, mode, k, s, p):
    fn = ops.maxpool2d if mode == "max" else ops.avgpool2d
    xs = (1, 2, 6, 5) if layout == "NCHW" else (1, 6, 5, 2)
    assert gradcheck(lambda x: fn(x, k, s, p), [rand(xs, layout)])


def test_maxpool_default_stride_equals_kernel():
    assert ops.maxpool2d(rand((1, 1, 6, 6)), 3).shape == (1, 1, 2, 2)
