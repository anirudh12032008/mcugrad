"""mcugrad: stdlib-only tensors, autograd and ops."""
import random as _random

from mcugrad import ops, tensor
from mcugrad.tensor import Tensor


def seed(n: int) -> None:
    """Seed the stdlib `random` module, which drives parameter init and Tensor.rand/randn.

    Does not touch data-loader shuffling or the planner's hill-climb: both take their own
    explicit `seed=` argument (`mcugrad.data.to_float_batches(..., seed=...)`,
    `mcugrad.planner.hill_climb(..., seed=...)`) — pass one there too for a fully
    reproducible run.
    """
    _random.seed(n)


__all__ = ["Tensor", "tensor", "ops", "seed"]
