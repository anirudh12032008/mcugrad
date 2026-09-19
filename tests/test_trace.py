"""Trace eager nn.Modules into the IR and check the interpreter reproduces eager execution.

Bit-identity (raw f32 bytes) is asserted with the C kernels disabled. See test docstrings for
which ops are bit-exact against interp and which only agree to tolerance.
"""
import random

import pytest

from mcugrad import nn, ops
from mcugrad.ir import infer_shapes, interp
from mcugrad.ir.nodes import Graph
from mcugrad.ir.passes import optimize
from mcugrad.ir.trace import trace
from mcugrad.ir.verify import verify_bit_identical, verify_close
from mcugrad.tensor import Tensor


@pytest.fixture(autouse=True)
def _python_kernels(monkeypatch):
    for mod in (ops.conv, ops.matmul, ops.pool):
        if hasattr(mod, "USE_C"):
            monkeypatch.setattr(mod, "USE_C", False)


def _randomize_bn(m: nn.Module):
    """Make BN non-trivial so fold_bn actually changes numbers."""
    for bn in (c for c in _walk(m) if isinstance(c, nn.BatchNorm2d)):
        for t, lo, hi in ((bn.weight, 0.5, 1.5), (bn.bias, -0.5, 0.5),
                          (bn.running_mean, -0.5, 0.5), (bn.running_var, 0.5, 2.0)):
            for i in range(len(t.data)):
                t.data[i] = random.uniform(lo, hi)


def _walk(m):
    yield m
    for c in m.children():
        yield from _walk(c)


def mnist_nchw():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(784, 10),
    ), (1, 1, 28, 28), "NCHW"


def dw_sep_nhwc():
    C = 8
    return nn.Sequential(
        nn.Conv2d(C, C, 3, padding=1, groups=C, layout="NHWC"), nn.BatchNorm2d(C), nn.ReLU(),
        nn.Conv2d(C, 16, 1, layout="NHWC"), nn.BatchNorm2d(16), nn.ReLU(),
        nn.AvgPool2d(2), nn.Flatten(), nn.Linear(16 * 4 * 4, 5),
    ), (1, 8, 8, C), "NHWC"


MODELS = {"mnist_nchw": mnist_nchw, "dwsep_nhwc": dw_sep_nhwc}


def _inputs(shape, layout, n=4):
    return [Tensor.randn(shape, layout=layout) for _ in range(n)]


@pytest.mark.parametrize("name", MODELS)
def test_trace_roundtrip(name):
    """Untransformed graph: every op except matmul is byte-identical to interp.

    Bit-identity is asserted on the model minus its final Linear. It cannot hold across matmul
    (not owned here): eager ``matmul_forward`` accumulates into the f32 output array (rounds after
    every k), while interp accumulates in f64 and rounds once, so logits differ by up to a few
    hundred ULP (~1e-5 relative). conv2d / bias_add / batchnorm / relu / pools / flatten agree
    bit-for-bit with the pure-Python kernels (the C kernels also accumulate in f32 and do not).
    """
    model, shape, layout = MODELS[name]()
    _randomize_bn(model)
    x = Tensor.randn(shape, layout=layout)
    g = trace(model, x)
    g.validate()
    assert g.values[g.inputs[0]].layout == layout
    ops_in = [n.op for n in g.nodes]
    assert ops_in.count("conv2d") == 2 and ops_in.count("batchnorm") == 2 and "matmul" in ops_in
    assert ops_in.count("bias_add") == 3 and "add" not in ops_in
    assert all(v.layout is None for k, v in g.values.items() if k in g.consts or len(v.shape) != 4)
    conv = next(n for n in g.nodes if n.op == "conv2d")
    assert conv.attrs["layout"] == layout
    assert conv.attrs["weight_layout"] == ("OIHW" if layout == "NCHW" else "OHWI")
    if name == "dwsep_nhwc":
        assert conv.attrs["groups"] == 8

    inputs = _inputs(shape, layout)
    features = nn.Sequential(*model.modules[:-1])  # everything up to the Linear: bit-exact
    assert verify_bit_identical(features, trace(features, x), inputs) == (0, 0)
    max_ulp, n_bad = verify_bit_identical(model, g, inputs)
    assert n_bad <= 4 * 10 and max_ulp < 2 ** 12, (max_ulp, n_bad)  # matmul-only drift
    assert verify_close(model, g, inputs, rtol=1e-5, atol=1e-5) < 1e-4

    # JSON round trip runs identically to the in-memory graph
    g2 = Graph.from_json(g.to_json())
    for x in inputs:
        feed = {g.inputs[0]: (x.data, x.shape)}
        a = interp.run(g, feed)[g.outputs[0]][0]
        b = interp.run(g2, feed)[g2.outputs[0]][0]
        assert a.tobytes() == b.tobytes()

    # optimize: BN folded + fused, output equal within 1e-4
    go = optimize(Graph.from_json(g.to_json()))
    go.validate()
    infer_shapes(go)
    ops_out = [n.op for n in go.nodes]
    assert "batchnorm" not in ops_out and "conv2d" not in ops_out
    assert ops_out.count("conv2d_fused") == 2 and "matmul_fused" in ops_out
    assert verify_close(model, go, inputs, rtol=1e-4, atol=1e-4) < 1e-4


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_conv_block_bit_identical(layout):
    """conv2d + bias_add + relu + maxpool + avgpool + flatten: byte-for-byte equal to interp."""
    model = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1, stride=2, layout=layout), nn.ReLU(),
                          nn.MaxPool2d(2), nn.Conv2d(6, 6, 3, groups=3, layout=layout), nn.ReLU(),
                          nn.AvgPool2d(2), nn.Flatten())
    shape = (2, 3, 16, 16) if layout == "NCHW" else (2, 16, 16, 3)
    inputs = _inputs(shape, layout)
    g = trace(model, inputs[0])
    assert verify_bit_identical(model, g, inputs) == (0, 0)


def test_unrecoverable_ops_are_errors():
    class M(nn.Module):
        def forward(self, x):
            return ops.log_softmax(x)
    with pytest.raises(ValueError, match="no IR equivalent"):
        trace(M(), Tensor.randn((2, 4)))


@pytest.mark.parametrize("name", ["mnist", "cifar10"])
def test_trace_reference_models(name):
    """M3: the real `mcugrad.models` graphs trace, optimize to one fused conv per block, and verify."""
    from mcugrad import models
    from mcugrad.ir.passes import PIPELINE

    _, build = models.MODELS[name]
    model = build()
    _randomize_bn(model)
    layout = model.modules[0].layout
    shape = (2, 1, 28, 28) if name == "mnist" else (2, 32, 32, 3)
    inputs = _inputs(shape, layout, n=2)
    g = trace(model, inputs[0])
    assert verify_bit_identical(model, g, inputs) == (0, 0)
    n_conv = sum(n.op == "conv2d" for n in g.nodes)
    for p in PIPELINE:
        g = p(g)
        g.validate()
    ops_out = [n.op for n in g.nodes]
    assert ops_out.count("conv2d_fused") == n_conv and "batchnorm" not in ops_out
    assert all(n.attrs["layout"] == "NHWC" for n in g.nodes if n.op in ("conv2d_fused", "maxpool2d", "avgpool2d"))
    assert verify_close(model, g, inputs, rtol=1e-4, atol=1e-5) < 1e-4
