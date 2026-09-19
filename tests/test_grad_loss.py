import numpy as np

from conftest import rand, to_np
from mcugrad import ops
from mcugrad.gradcheck import gradcheck
from mcugrad.tensor import Tensor


def np_log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def test_softmax():
    x = rand((3, 5))
    assert gradcheck(ops.softmax, [x])
    np.testing.assert_allclose(to_np(ops.softmax(x)), np.exp(np_log_softmax(to_np(x))), rtol=1e-5)


def test_log_softmax_3d():
    x = rand((2, 3, 4))
    assert gradcheck(ops.log_softmax, [x])
    np.testing.assert_allclose(to_np(ops.log_softmax(x)), np_log_softmax(to_np(x)), rtol=1e-5)


def test_cross_entropy():
    x, labels = rand((4, 5)), [0, 3, 4, 1]
    assert gradcheck(lambda a: ops.cross_entropy(a, labels), [x])
    loss = ops.cross_entropy(x, labels)
    ref = -np_log_softmax(to_np(x))[np.arange(4), labels].mean()
    assert loss.shape == ()
    np.testing.assert_allclose(loss.item(), ref, rtol=1e-5)
    assert ops.cross_entropy(x, Tensor([0, 3, 4, 1])).item() == loss.item()


def test_cross_entropy_stable_with_large_logits():
    x = Tensor([[1000.0, 0.0], [-1000.0, 0.0]])
    loss = ops.cross_entropy(x, [0, 1])
    assert np.isfinite(loss.item()) and abs(loss.item()) < 1e-6
