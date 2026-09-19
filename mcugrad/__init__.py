"""mcugrad: stdlib-only tensors, autograd and ops."""
import random as _random

from mcugrad import tensor
from mcugrad.tensor import Tensor
from mcugrad import ops


def seed(n: int) -> None:
    """Seed every RNG the framework uses (parameter init, Tensor.rand/randn)."""
    _random.seed(n)


__all__ = ["Tensor", "tensor", "ops", "seed"]
