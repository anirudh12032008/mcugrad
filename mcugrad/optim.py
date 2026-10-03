"""SGD / Adam with PyTorch-identical update semantics, plus lr schedules.

Params are duck-typed: `.data: array.array('f')`, `.grad` with `.data` of the same length.
Math is done in Python float (f64) and stored back to f32 arrays.
"""

from __future__ import annotations

import array
import math
from collections.abc import Callable, Iterable
from typing import Any

from mcugrad import _kernels as K
from mcugrad.ops.conv import use_c

USE_C = True  # SGD/Adam.step in C: same f64 expressions, rounded to f32 at the same points


class _Optimizer:
    def __init__(self, params: Iterable[Any], lr: float, weight_decay: float) -> None:
        self.params = list(params)
        self.lr = lr
        self.weight_decay = weight_decay
        self.t = 0

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def _grads(self):
        for p in self.params:
            if p.grad is None:
                continue
            g = list(p.grad.data)
            if self.weight_decay:
                d = p.data
                g = [gi + self.weight_decay * di for gi, di in zip(g, d)]
            yield p, g


class SGD(_Optimizer):
    def __init__(self, params, lr: float, momentum: float = 0.0, weight_decay: float = 0.0, nesterov: bool = False) -> None:
        super().__init__(params, lr, weight_decay)
        self.momentum, self.nesterov = momentum, nesterov
        self.buf: dict[int, array.array] = {}

    def step(self) -> None:
        self.t += 1
        if use_c(USE_C) and all(_f32(p.data) and (p.grad is None or _f32(p.grad.data))
                                 for p in self.params):
            for p in self.params:
                if p.grad is None:
                    continue
                k, n = id(p), len(p.data)
                first = self.momentum and k not in self.buf
                if first:
                    self.buf[k] = array.array("f", bytes(4 * n))
                buf = self.buf[k] if self.momentum else p.data  # buf unused without momentum
                K.sgd(p.data, p.grad.data, buf, n, self.lr, self.momentum, self.weight_decay,
                      int(self.nesterov), int(bool(first)))
            return
        for p, g in self._grads():
            if self.momentum:
                k = id(p)
                if k not in self.buf:
                    self.buf[k] = array.array("f", g)
                else:
                    b = self.buf[k]
                    b[:] = array.array("f", [self.momentum * bi + gi for bi, gi in zip(b, g)])
                b = self.buf[k]
                g = [gi + self.momentum * bi for gi, bi in zip(g, b)] if self.nesterov else list(b)
            p.data[:] = array.array("f", [di - self.lr * gi for di, gi in zip(p.data, g)])


def _f32(a) -> bool:
    return isinstance(a, array.array) and a.typecode == "f"


class Adam(_Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0) -> None:
        super().__init__(params, lr, weight_decay)
        self.betas, self.eps = betas, eps
        self.m: dict[int, array.array] = {}
        self.v: dict[int, array.array] = {}

    def step(self) -> None:
        self.t += 1
        b1, b2 = self.betas
        bc1 = 1 - b1**self.t
        bc2 = 1 - b2**self.t
        step_size = self.lr / bc1
        sq_bc2 = math.sqrt(bc2)
        if use_c(USE_C) and all(_f32(p.data) and (p.grad is None or _f32(p.grad.data))
                                 for p in self.params):
            for p in self.params:
                if p.grad is None:
                    continue
                k, n = id(p), len(p.data)
                if k not in self.m:
                    self.m[k] = array.array("f", bytes(4 * n))
                    self.v[k] = array.array("f", bytes(4 * n))
                K.adam(p.data, p.grad.data, self.m[k], self.v[k], n, step_size, b1, b2,
                       self.eps, sq_bc2, self.weight_decay)
            return
        for p, g in self._grads():
            k = id(p)
            if k not in self.m:
                self.m[k] = array.array("f", bytes(4 * len(g)))
                self.v[k] = array.array("f", bytes(4 * len(g)))
            m, v = self.m[k], self.v[k]
            m[:] = array.array("f", [b1 * mi + (1 - b1) * gi for mi, gi in zip(m, g)])
            v[:] = array.array("f", [b2 * vi + (1 - b2) * gi * gi for vi, gi in zip(v, g)])
            p.data[:] = array.array(
                "f", [di - step_size * mi / (math.sqrt(vi) / sq_bc2 + self.eps) for di, mi, vi in zip(p.data, m, v)]
            )


# --- lr schedules: callables step -> lr -------------------------------------


def cosine(base_lr: float, total_steps: int, warmup: int = 0) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < warmup:
            return base_lr * (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * base_lr * (1 + math.cos(math.pi * prog))

    return f


def step_decay(base_lr: float, milestones: Iterable[int], gamma: float) -> Callable[[int], float]:
    ms = sorted(milestones)

    def f(step: int) -> float:
        return base_lr * gamma ** sum(step >= m for m in ms)

    return f


def set_lr(opt: _Optimizer, lr: float) -> None:
    opt.lr = lr
