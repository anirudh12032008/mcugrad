import numpy as np
import pytest
from conftest import from_np, rand, to_np

from mcugrad import ops
from mcugrad.gradcheck import gradcheck
from mcugrad.tensor import Tensor


def _params(C):
    return (Tensor.rand((C,), 0.5, 1.5), Tensor.rand((C,)), Tensor.rand((C,)), Tensor.rand((C,), 0.5, 2.0))


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("training", [True, False])
def test_batchnorm_forward_vs_numpy(layout, training):
    C = 3
    x = np.random.randn(2, C, 4, 3)
    gamma, beta, rm, rv = _params(C)
    rm0, rv0 = to_np(rm).copy(), to_np(rv).copy()
    xt = from_np(x) if layout == "NCHW" else from_np(x.transpose(0, 2, 3, 1), "NHWC")
    y = ops.batchnorm2d(xt, gamma, beta, rm, rv, training, momentum=0.1, eps=1e-5)
    got = to_np(y) if layout == "NCHW" else to_np(y).transpose(0, 3, 1, 2)
    if training:
        mu, var = x.mean(axis=(0, 2, 3)), x.var(axis=(0, 2, 3))
        m = x.shape[0] * x.shape[2] * x.shape[3]
        np.testing.assert_allclose(to_np(rm), 0.9 * rm0 + 0.1 * mu, rtol=1e-5)
        np.testing.assert_allclose(to_np(rv), 0.9 * rv0 + 0.1 * var * m / (m - 1), rtol=1e-5)
    else:
        mu, var = rm0, rv0
        np.testing.assert_array_equal(to_np(rm), rm0)
    bc = lambda v: v.reshape(1, C, 1, 1)  # noqa: E731
    ref = (x - bc(mu)) / np.sqrt(bc(var) + 1e-5) * bc(to_np(gamma)) + bc(to_np(beta))
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("training", [True, False])
def test_batchnorm_grad(layout, training):
    C = 2
    gamma, beta, rm, rv = _params(C)
    xs = (2, C, 3, 3) if layout == "NCHW" else (2, 3, 3, C)
    assert gradcheck(lambda x, g, b: ops.batchnorm2d(x, g, b, rm, rv, training),
                     [rand(xs, layout), gamma, beta])
