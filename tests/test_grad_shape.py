import numpy as np
import pytest
from conftest import rand, to_np

from mcugrad import ops
from mcugrad.gradcheck import gradcheck


def test_reshape():
    x = rand((2, 3, 4))
    assert gradcheck(lambda a: ops.reshape(a, (4, -1)), [x])
    np.testing.assert_array_equal(to_np(x.reshape(6, 4)), to_np(x).reshape(6, 4))


def test_flatten():
    x = rand((2, 3, 4))
    assert gradcheck(lambda a: a.flatten(), [x])
    assert x.flatten().shape == (2, 12)
    assert ops.flatten(x, 0).shape == (24,)


@pytest.mark.parametrize("perm", [(1, 0, 2), (2, 0, 1), (0, 2, 1)])
def test_transpose(perm):
    x = rand((2, 3, 4))
    assert gradcheck(lambda a: ops.transpose(a, perm), [x])
    np.testing.assert_array_equal(to_np(x.transpose(perm)), to_np(x).transpose(perm))


def test_transpose_sets_layout():
    x = rand((1, 2, 3, 4))
    assert x.transpose((0, 2, 3, 1), layout="NHWC").layout == "NHWC"


def test_pad():
    x = rand((2, 3, 4))
    p = [(1, 0), (0, 2), (1, 1)]
    assert gradcheck(lambda a: ops.pad(a, p, 0.5), [x])
    np.testing.assert_array_equal(to_np(x.pad(p, 0.5)), np.pad(to_np(x), p, constant_values=0.5))
