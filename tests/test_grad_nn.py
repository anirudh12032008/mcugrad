import numpy as np
import pytest
from conftest import rand, to_np

import mcugrad
from mcugrad import nn, ops
from mcugrad.gradcheck import gradcheck


def make_net(layout):
    return nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1, layout=layout), nn.BatchNorm2d(4), nn.ReLU(),
        nn.MaxPool2d(2), nn.Conv2d(4, 4, 3, groups=4, stride=2, layout=layout), nn.AvgPool2d(1),
        nn.Flatten(), nn.Linear(4, 3))


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_sequential_end_to_end(layout):
    net = make_net(layout)
    x = rand((2, 2, 6, 6) if layout == "NCHW" else (2, 6, 6, 2), layout)
    out = net(x)
    assert out.shape == (2, 3)
    loss = ops.cross_entropy(out, [0, 2])
    loss.backward()
    params = list(net.parameters())
    assert len(params) == 8 and all(p.grad is not None and p.grad.shape == p.shape for p in params)
    net.zero_grad()
    assert all(p.grad is None for p in params)


def test_module_params_gradcheck():
    net = make_net("NCHW").eval()
    x = rand((1, 2, 6, 6))
    conv, lin = net[0], net[7]

    def fn(w, b, lw):
        conv.weight, conv.bias, lin.weight = w, b, lw
        return ops.cross_entropy(net(x), [1])
    assert gradcheck(fn, [conv.weight, conv.bias, lin.weight])


def test_train_eval_propagates():
    net = make_net("NCHW")
    assert net[1].training
    net.eval()
    assert not net[1].training and not net.training
    net.train()
    assert net[1].training


def test_seed_determinism_and_init_bound():
    mcugrad.seed(3)
    a = nn.Linear(16, 4).weight
    mcugrad.seed(3)
    b = nn.Linear(16, 4).weight
    np.testing.assert_array_equal(to_np(a), to_np(b))
    assert np.abs(to_np(a)).max() <= np.sqrt(6 / 16)


def test_linear_matches_numpy():
    lin = nn.Linear(5, 3)
    x = rand((4, 5))
    ref = to_np(x) @ to_np(lin.weight).T + to_np(lin.bias)
    np.testing.assert_allclose(to_np(lin(x)), ref, rtol=1e-5)
