"""Optimizer semantics vs a numpy re-implementation of torch.optim on f(x) = 0.5 * sum(a * x^2)."""

import array
import math

import numpy as np
import pytest

from mcugrad.optim import SGD, Adam, cosine, set_lr, step_decay

A = np.array([1.0, 3.0, 0.5, 10.0], dtype=np.float32)
X0 = np.array([1.0, -2.0, 0.5, 4.0], dtype=np.float32)
STEPS = 20


class _Grad:
    def __init__(self, data):
        self.data = data


class _Param:
    def __init__(self, x):
        self.data, self.shape, self.grad = array.array("f", x.tolist()), (len(x),), None


def _run(make_opt):
    p = _Param(X0)
    opt = make_opt([p])
    for _ in range(STEPS):
        opt.zero_grad()
        assert p.grad is None
        p.grad = _Grad(array.array("f", (A * np.array(p.data, np.float32)).tolist()))
        opt.step()
    return np.array(p.data, dtype=np.float32)


def _f32(x):
    return np.asarray(x, np.float64).astype(np.float32)


def _ref_sgd(lr, momentum, wd, nesterov):
    x, buf = X0.copy(), None
    for _ in range(STEPS):
        g = (A * x).astype(np.float64) + wd * x.astype(np.float64)
        if momentum:
            buf = _f32(g) if buf is None else _f32(momentum * buf.astype(np.float64) + g)
            g = g + momentum * buf.astype(np.float64) if nesterov else buf.astype(np.float64)
        x = _f32(x.astype(np.float64) - lr * g)
    return x


def _ref_adam(lr, b1, b2, eps, wd):
    x, m, v = X0.copy(), np.zeros(4, np.float32), np.zeros(4, np.float32)
    for t in range(1, STEPS + 1):
        g = (A * x).astype(np.float64) + wd * x.astype(np.float64)
        m = _f32(b1 * m.astype(np.float64) + (1 - b1) * g)
        v = _f32(b2 * v.astype(np.float64) + (1 - b2) * g * g)
        denom = np.sqrt(v.astype(np.float64)) / math.sqrt(1 - b2**t) + eps
        x = _f32(x.astype(np.float64) - (lr / (1 - b1**t)) * m.astype(np.float64) / denom)
    return x


@pytest.mark.parametrize("momentum,wd,nesterov", [(0.0, 0.0, False), (0.9, 0.0, False), (0.9, 0.01, False), (0.9, 0.01, True)])
def test_sgd(momentum, wd, nesterov):
    got = _run(lambda ps: SGD(ps, lr=0.05, momentum=momentum, weight_decay=wd, nesterov=nesterov))
    np.testing.assert_allclose(got, _ref_sgd(0.05, momentum, wd, nesterov), rtol=1e-6, atol=0)


@pytest.mark.parametrize("wd", [0.0, 0.01])
def test_adam(wd):
    got = _run(lambda ps: Adam(ps, lr=0.1, weight_decay=wd))
    np.testing.assert_allclose(got, _ref_adam(0.1, 0.9, 0.999, 1e-8, wd), rtol=1e-6, atol=0)
    assert not np.allclose(got, X0)  # it actually moved


def test_schedules():
    f = cosine(1.0, total_steps=10, warmup=2)
    assert f(0) == pytest.approx(0.5) and f(1) == pytest.approx(1.0)
    assert f(2) == pytest.approx(1.0) and f(6) == pytest.approx(0.5) and f(10) == pytest.approx(0.0)
    assert f(999) == pytest.approx(0.0)
    g = cosine(2.0, total_steps=4)
    assert g(0) == pytest.approx(2.0) and g(2) == pytest.approx(1.0)
    s = step_decay(1.0, milestones=[3, 6], gamma=0.1)
    assert [s(i) for i in (0, 2, 3, 5, 6, 100)] == pytest.approx([1.0, 1.0, 0.1, 0.1, 0.01, 0.01])
    opt = SGD([], lr=1.0)
    set_lr(opt, s(3))
    assert opt.lr == pytest.approx(0.1)
