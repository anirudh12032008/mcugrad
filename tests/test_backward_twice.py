"""Calling backward() twice on one graph accumulates leaf grads exactly 2x (intermediate grads are per-pass)."""
from mcugrad import Tensor


def test_second_backward_doubles_leaf_grad_not_quadruples():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = (x * x).sum()
    y.backward()
    assert list(x.grad.data) == [2.0, 4.0]
    y.backward()
    assert list(x.grad.data) == [4.0, 8.0]
