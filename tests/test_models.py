"""M2 reference models: shapes, parameter budgets, and that the training loop learns."""
from __future__ import annotations

import mcugrad
from mcugrad import models, ops, optim
from mcugrad.tensor import Tensor


def test_mnist_cnn_forward_shape():
    for layout, shape in (("NCHW", (2, 1, 28, 28)), ("NHWC", (2, 28, 28, 1))):
        model = models.mnist_cnn(layout=layout)
        y = model(Tensor.randn(shape, layout=layout))
        assert y.shape == (2, 10)


def test_cifar_mobilenet_forward_shape():
    for layout, shape in (("NHWC", (2, 32, 32, 3)), ("NCHW", (2, 3, 32, 32))):
        model = models.cifar_mobilenet(layout=layout)
        y = model(Tensor.randn(shape, layout=layout))
        assert y.shape == (2, 10)


def test_param_counts():
    assert models.param_count(models.mnist_cnn()) == 9_122
    assert models.param_count(models.cifar_mobilenet()) == 38_602
    # the budget the MCU target actually cares about
    assert models.param_count(models.cifar_mobilenet()) < 150_000
    assert models.param_count(models.cifar_mobilenet(width=0.5)) < \
        models.param_count(models.cifar_mobilenet())


def test_state_names_cover_every_tensor():
    model = models.mnist_cnn()
    state = models.State(model)
    params = dict(state.named_parameters())
    buffers = dict(state.named_buffers())
    assert len(params) == len(list(model.parameters()))
    assert not set(params) & set(buffers)
    # BatchNorm running stats must be checkpointed too
    assert sum("running_" in k for k in buffers) == 4


def test_overfits_sixteen_samples():
    """30 Adam steps on 16 fixed samples must drive the loss down: the loop learns."""
    mcugrad.seed(0)
    model = models.mnist_cnn()
    x = Tensor.randn((16, 1, 28, 28), layout="NCHW")
    labels = [i % 10 for i in range(16)]
    opt = optim.Adam(model.parameters(), lr=3e-3)
    loss = None
    for _ in range(30):
        loss = ops.cross_entropy(model(x), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5, f"train loss stuck at {loss.item():.3f}"
