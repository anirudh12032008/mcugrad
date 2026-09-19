"""Finite-difference gradient check, run in float64 (DTYPE='d')."""
from __future__ import annotations

import random

from mcugrad import tensor as T
from mcugrad.tensor import Tensor


def gradcheck(fn, inputs, eps=1e-6, rtol=1e-3, atol=1e-4) -> bool:
    """Compare autograd of ``sum(fn(*inputs) * r)`` (r fixed random) to central differences.

    Every Tensor in ``inputs`` is copied to float64 with requires_grad=True; non-Tensor inputs
    (e.g. label lists) pass through. Raises AssertionError on mismatch, returns True otherwise.
    """
    saved = T.DTYPE
    T.DTYPE = "d"
    try:
        ins = [Tensor(list(t.data), t.shape, requires_grad=True, layout=t.layout)
               if isinstance(t, Tensor) else t for t in inputs]
        out = fn(*ins)
        r = [random.uniform(0.5, 1.5) for _ in range(out.numel())]

        def scalar(o):
            return sum(a * b for a, b in zip(o.data, r))

        (out * Tensor(r, out.shape)).sum().backward()
        for k, t in enumerate(ins):
            if not isinstance(t, Tensor):
                continue
            g = t.grad.data if t.grad is not None else [0.0] * t.numel()
            for i in range(t.numel()):
                orig = t.data[i]
                t.data[i] = orig + eps
                fp = scalar(fn(*ins))
                t.data[i] = orig - eps
                fm = scalar(fn(*ins))
                t.data[i] = orig
                num = (fp - fm) / (2 * eps)
                err = abs(g[i] - num)
                if err > atol + rtol * abs(num):
                    raise AssertionError(
                        f"gradcheck failed: input {k} elem {i}: analytic={g[i]:.6g} "
                        f"numeric={num:.6g} err={err:.3g}")
        return True
    finally:
        T.DTYPE = saved
