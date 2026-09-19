import numpy as np
from conftest import rand, to_np

from mcugrad import ops
from mcugrad.gradcheck import gradcheck
from mcugrad.ops.matmul import matmul_forward


def test_matmul_2d():
    a, b = rand((3, 4)), rand((4, 5))
    assert gradcheck(ops.matmul, [a, b])
    np.testing.assert_allclose(to_np(a @ b), to_np(a) @ to_np(b), rtol=1e-5)


def test_matmul_batched_shared_b():
    a, b = rand((2, 3, 4)), rand((4, 5))
    assert gradcheck(ops.matmul, [a, b])
    np.testing.assert_allclose(to_np(a @ b), to_np(a) @ to_np(b), rtol=1e-5)


def test_matmul_batched_3d():
    a, b = rand((2, 3, 4)), rand((2, 4, 5))
    assert gradcheck(ops.matmul, [a, b])
    np.testing.assert_allclose(to_np(a @ b), to_np(a) @ to_np(b), rtol=1e-5)


def test_kernel_signature():
    a, b = rand((3, 4)), rand((4, 2))
    c = matmul_forward(a.data, b.data, 3, 4, 2)
    np.testing.assert_allclose(np.array(c).reshape(3, 2), to_np(a) @ to_np(b), rtol=1e-5)
