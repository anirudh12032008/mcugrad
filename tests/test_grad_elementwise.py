import numpy as np
import pytest
from conftest import rand, to_np

from mcugrad import ops
from mcugrad.gradcheck import gradcheck
from mcugrad.tensor import Tensor


@pytest.mark.parametrize("op", [ops.add, ops.sub, ops.mul, ops.div])
def test_binary_same_shape(op):
    assert gradcheck(op, [rand((3, 4)), rand((3, 4)) + 3.0])


@pytest.mark.parametrize("op", [ops.add, ops.sub, ops.mul, ops.div])
@pytest.mark.parametrize("sb", [(4,), (1, 4), (3, 1), ()])
def test_binary_broadcast(op, sb):
    b = Tensor.rand(sb, 1.0, 2.0)
    assert gradcheck(op, [rand((3, 4)), b])
    assert gradcheck(op, [b, rand((3, 4)) + 3.0])


def test_scalar_operands_and_operators():
    x = rand((2, 3))
    assert gradcheck(lambda a: (2.0 * a + 1.0) / 3.0 - a * a - (-a) / (a * a + 1.0), [x])
    y = (x + 1) - 1
    np.testing.assert_allclose(to_np(y), to_np(x), rtol=1e-6)


@pytest.mark.parametrize("op", [ops.neg, ops.exp, ops.relu])
def test_unary(op):
    assert gradcheck(op, [rand((2, 3, 4))])


def test_log():
    assert gradcheck(ops.log, [Tensor.rand((5, 3), 0.5, 3.0)])


@pytest.mark.parametrize("op", [ops.sum, ops.mean, ops.max])
@pytest.mark.parametrize("axis,keepdims", [(None, False), (0, False), (1, True), (-1, False), ((0, 2), True)])
def test_reductions(op, axis, keepdims):
    x = rand((2, 3, 4))
    assert gradcheck(lambda a: op(a, axis, keepdims), [x])
    ref = {ops.sum: np.sum, ops.mean: np.mean, ops.max: np.max}[op]
    got = op(x, axis, keepdims)
    exp = ref(to_np(x), axis=axis, keepdims=keepdims)
    assert got.shape == np.shape(exp)
    np.testing.assert_allclose(to_np(got), exp, rtol=1e-5)


def test_grad_accumulates_across_uses():
    x = Tensor([1.0, 2.0], requires_grad=True)
    (x * x + x).sum().backward()
    assert list(x.grad.data) == [3.0, 5.0]
    (x * 2).sum().backward()
    assert list(x.grad.data) == [5.0, 7.0]


def test_default_dtype_float32():
    assert Tensor([1.0]).data.typecode == "f"
    assert (Tensor([1.0]) + 1).data.typecode == "f"
