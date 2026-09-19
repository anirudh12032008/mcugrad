import numpy as np
import pytest

import mcugrad
from mcugrad.tensor import Tensor


@pytest.fixture(autouse=True)
def _seed():
    mcugrad.seed(0)
    np.random.seed(0)


def to_np(t: Tensor) -> np.ndarray:
    return np.array(t.data, dtype=np.float64).reshape(t.shape)


def from_np(a: np.ndarray, layout="NCHW", **kw) -> Tensor:
    return Tensor(a.astype(np.float64).ravel().tolist(), a.shape, layout=layout, **kw)


def rand(shape, layout="NCHW", **kw) -> Tensor:
    return Tensor.randn(shape, layout=layout, **kw)
