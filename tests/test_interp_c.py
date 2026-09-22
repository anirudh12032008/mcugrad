"""interp.run(use_c=True) must agree with the pure-Python reference path.

The C kernels accumulate in f32 and the Python path in f64, so agreement is to
rtol=1e-5, not bit-exact (that is what `use_c=False` is for). Covers both real models
at every pass stage plus the single-op edge cases: groups/depthwise, stride, padding,
fused bias+relu, and both layouts.
"""
from __future__ import annotations

import array
import random

import mcugrad
from mcugrad import models
from mcugrad.ir import Graph, Node, infer_shapes, interp
from mcugrad.ir.passes import PIPELINE
from mcugrad.ir.trace import trace
from mcugrad.tensor import Tensor


def rnd(n, lo=-1.0, hi=1.0):
    return [random.uniform(lo, hi) for _ in range(n)]


def assert_close(a, b, msg="", rtol=1e-5, atol=1e-6):
    assert len(a) == len(b), msg
    scale = max((abs(v) for v in a), default=1.0)
    err = max((abs(p - q) for p, q in zip(a, b)), default=0.0)
    assert err <= rtol * scale + atol, f"{msg}: max |c - py| = {err} (scale {scale})"


def both(g, feed):
    py = list(interp.run(g, feed)[g.outputs[0]][0])
    c = list(interp.run(g, feed, use_c=True)[g.outputs[0]][0])
    return py, c


# ---- single ops --------------------------------------------------------------
def conv_graph(xshape, wshape, layout, weight_layout, *, groups=1, stride=(1, 1), pad=(0, 0),
               bias=False, relu=False):
    random.seed(len(xshape) + groups + stride[0] + pad[0] + int(bias) + int(relu))
    g = Graph(inputs=["x"], outputs=["y"])
    g.add_value("x", xshape, layout=layout)
    g.add_const("w", rnd(_prod(wshape)), wshape)
    attrs = {"stride": stride, "pad": pad, "groups": groups,
             "layout": layout, "weight_layout": weight_layout}
    inputs = ["x", "w"]
    if bias or relu:
        attrs.update(has_bias=bias, has_relu=relu)
        if bias:
            g.add_const("b", rnd(wshape[0]), (wshape[0],))
            inputs.append("b")
    g.nodes.append(Node("conv2d_fused" if (bias or relu) else "conv2d", inputs, ["y"], attrs))
    infer_shapes(g)
    g.validate()
    return g, {"x": (array.array("f", rnd(_prod(xshape))), xshape)}


def _prod(s):
    n = 1
    for d in s:
        n *= d
    return n


CONV_CASES = [
    # (name, xshape, wshape, layout, weight_layout, kwargs)
    ("nchw_plain", (2, 3, 7, 7), (4, 3, 3, 3), "NCHW", "OIHW", {"pad": (1, 1)}),
    ("nchw_stride2_pad", (1, 3, 8, 8), (5, 3, 3, 3), "NCHW", "OIHW", {"stride": (2, 2), "pad": (1, 1)}),
    ("nchw_depthwise", (2, 6, 7, 7), (6, 1, 3, 3), "NCHW", "OIHW", {"groups": 6, "pad": (1, 1)}),
    ("nchw_groups2", (1, 4, 6, 6), (6, 2, 3, 3), "NCHW", "OIHW", {"groups": 2, "pad": (2, 2)}),
    ("nchw_valid", (1, 3, 5, 5), (2, 3, 3, 3), "NCHW", "OIHW", {}),
    ("nchw_asym", (1, 3, 6, 5), (4, 3, 3, 1), "NCHW", "OIHW", {"stride": (2, 1), "pad": (1, 0)}),
    ("nhwc_plain", (2, 7, 7, 3), (4, 3, 3, 3), "NHWC", "OHWI", {"pad": (1, 1)}),
    ("nhwc_depthwise_s2", (1, 8, 8, 6), (6, 3, 3, 1), "NHWC", "OHWI",
     {"groups": 6, "stride": (2, 2), "pad": (1, 1)}),
    ("nhwc_pointwise", (2, 5, 5, 6), (8, 1, 1, 6), "NHWC", "OHWI", {}),
]


def test_conv_c_matches_python():
    for name, xs, ws, layout, wl, kw in CONV_CASES:
        for bias, relu in ((False, False), (True, False), (True, True), (False, True)):
            g, feed = conv_graph(xs, ws, layout, wl, bias=bias, relu=relu, **kw)
            py, c = both(g, feed)
            assert len(py) == _prod(g.values["y"].shape), name
            assert_close(py, c, f"{name} bias={bias} relu={relu}")


def test_conv_mixed_layout_falls_back_to_python():
    """NCHW activations with OHWI weights: no C kernel, must still be correct."""
    g, feed = conv_graph((1, 3, 6, 6), (4, 3, 3, 3), "NCHW", "OHWI", pad=(1, 1))
    py, c = both(g, feed)
    assert py == c  # fell back to the very same Python op


def pool_graph(op, xshape, layout, kernel, stride, pad):
    random.seed(len(op) + xshape[1] + kernel[0] + stride[0] + pad[0])
    g = Graph(inputs=["x"], outputs=["y"])
    g.add_value("x", xshape, layout=layout)
    g.nodes.append(Node(op, ["x"], ["y"],
                        {"kernel": kernel, "stride": stride, "pad": pad, "layout": layout}))
    infer_shapes(g)
    return g, {"x": (array.array("f", rnd(_prod(xshape))), xshape)}


def test_pool_c_matches_python():
    for op in ("maxpool2d", "avgpool2d"):
        for xshape, layout in (((2, 3, 8, 8), "NCHW"), ((2, 8, 8, 3), "NHWC")):
            for kernel, stride, pad in (((2, 2), (2, 2), (0, 0)),
                                        ((3, 3), (2, 2), (1, 1)),
                                        ((4, 4), (4, 4), (0, 0))):
                g, feed = pool_graph(op, xshape, layout, kernel, stride, pad)
                py, c = both(g, feed)
                assert_close(py, c, f"{op} {layout} {kernel} {stride} {pad}")


def test_matmul_fused_c_matches_python():
    for bias, relu in ((False, False), (True, False), (True, True)):
        random.seed(7)
        g = Graph(inputs=["x"], outputs=["y"])
        g.add_value("x", (3, 16))
        g.add_const("w", rnd(16 * 5), (16, 5))
        inputs, attrs = ["x", "w"], {}
        if bias or relu:
            attrs = {"has_bias": bias, "has_relu": relu}
            if bias:
                g.add_const("b", rnd(5), (5,))
                inputs.append("b")
        g.nodes.append(Node("matmul_fused" if attrs else "matmul", inputs, ["y"], attrs))
        infer_shapes(g)
        py, c = both(g, {"x": (array.array("f", rnd(3 * 16)), (3, 16))})
        assert_close(py, c, f"matmul bias={bias} relu={relu}")


# ---- real models, every pass stage -------------------------------------------
def model_cases():
    mcugrad.seed(0)
    mnist = models.mnist_cnn()
    cifar = models.cifar_mobilenet(width=0.25)  # same ops (depthwise/NHWC), fewer channels
    return [("mnist_cnn", mnist, (1, 1, 28, 28), "NCHW"),
            ("cifar_mobilenet", cifar, (1, 32, 32, 3), "NHWC")]


def test_real_graphs_every_stage():
    for name, model, shape, layout in model_cases():
        model.eval()
        random.seed(3)
        x = array.array("f", rnd(_prod(shape)))
        g = trace(model, Tensor(x, shape, layout=layout))
        feed = {g.inputs[0]: (x, shape)}
        stages = [("traced", Graph.from_json(g.to_json()))]
        for p in PIPELINE:
            g = p(g)
            stages.append((p.__module__.rsplit(".", 1)[1], Graph.from_json(g.to_json())))
        assert any(n.op == "conv2d_fused" for n in stages[-1][1].nodes), name
        for stage, sg in stages:
            py, c = both(sg, feed)
            assert_close(py, c, f"{name}/{stage}")


def test_use_c_default_is_the_python_path():
    """Default must stay byte-identical to the documented reference path."""
    g, feed = conv_graph((1, 3, 6, 6), (4, 3, 3, 3), "NCHW", "OIHW", pad=(1, 1), bias=True, relu=True)
    assert list(interp.run(g, feed)[g.outputs[0]][0]) == list(interp.run(g, feed, False)[g.outputs[0]][0])
