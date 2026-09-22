"""IR + passes: interp equivalence before/after every pass, fusion, DCE, JSON, layout, shapes.

Tolerance is 1e-5 (not bit-exact): fold_bn rewrites w*gamma/sqrt(var+eps) into the weights,
which changes fp32 rounding order; every other pass is a pure graph rewrite.
"""
import array
import random

from mcugrad.ir import Graph, Node, infer_shapes, interp
from mcugrad.ir.passes import PIPELINE, dce, fold_bn, fold_const, fuse, layout, optimize


def rnd(n, lo=-1.0, hi=1.0):
    return [random.uniform(lo, hi) for _ in range(n)]


def build():
    random.seed(0)
    g = Graph(inputs=["x"], outputs=["y"])
    g.add_value("x", (1, 3, 8, 8), layout="NCHW")
    g.add_const("w1", rnd(4 * 3 * 3 * 3), (4, 3, 3, 3))
    for p, C in (("bn1", 4), ("bn2", 4)):
        g.add_const(p + "_g", rnd(C, 0.5, 1.5), (C,))
        g.add_const(p + "_b", rnd(C), (C,))
        g.add_const(p + "_m", rnd(C), (C,))
        g.add_const(p + "_v", rnd(C, 0.5, 2.0), (C,))
    g.add_const("w2", rnd(4 * 1 * 3 * 3), (4, 1, 3, 3))  # depthwise, groups=4
    g.add_const("w3", rnd(64 * 10, -0.2, 0.2), (64, 10))
    g.add_const("b3a", rnd(10), (10,))
    g.add_const("b3b", rnd(10), (10,))
    g.add_const("unused", rnd(3), (3,))
    g.nodes += [
        Node("conv2d", ["x", "w1"], ["c1"], {"stride": (1, 1), "pad": (1, 1), "groups": 1, "layout": "NCHW", "weight_layout": "OIHW"}),
        Node("batchnorm", ["c1", "bn1_g", "bn1_b", "bn1_m", "bn1_v"], ["n1"], {"eps": 1e-5}),
        Node("relu", ["n1"], ["r1"]),
        Node("maxpool2d", ["r1"], ["p1"], {"kernel": (2, 2), "stride": (2, 2), "pad": (0, 0), "layout": "NCHW"}),
        Node("conv2d", ["p1", "w2"], ["c2"], {"stride": (1, 1), "pad": (1, 1), "groups": 4, "layout": "NCHW", "weight_layout": "OIHW"}),
        Node("batchnorm", ["c2", "bn2_g", "bn2_b", "bn2_m", "bn2_v"], ["n2"], {"eps": 1e-5}),
        Node("relu", ["n2"], ["r2"]),
        Node("flatten", ["r2"], ["f"]),
        Node("matmul", ["f", "w3"], ["m"]),
        Node("add", ["b3a", "b3b"], ["b3"]),  # const-only subgraph -> fold_const
        Node("bias_add", ["m", "b3"], ["mb"], {"axis": 1}),
        Node("softmax", ["mb"], ["y"], {"axis": 1}),
        Node("relu", ["x"], ["orphan"]),  # unreachable -> dce
    ]
    infer_shapes(g)
    g.validate()
    return g


X = {"x": (array.array("f", [random.Random(1).uniform(-1, 1) for _ in range(3 * 64)]), (1, 3, 8, 8))}


def out(g):
    return list(interp.run(g, X)["y"][0])


def assert_close(a, b, tol=1e-5):
    assert len(a) == len(b)
    assert max(abs(p - q) for p, q in zip(a, b)) < tol, max(abs(p - q) for p, q in zip(a, b))


def test_shape_inference():
    g = build()
    s = {k: v.shape for k, v in g.values.items()}
    assert s["c1"] == (1, 4, 8, 8) and s["p1"] == (1, 4, 4, 4) and s["c2"] == (1, 4, 4, 4)
    assert s["f"] == (1, 64) and s["m"] == (1, 10) and s["y"] == (1, 10)
    assert g.values["c1"].layout == "NCHW" and g.values["f"].layout is None


def test_each_pass_preserves_output():
    g = build()
    ref = out(g)
    assert abs(sum(ref) - 1.0) < 1e-6  # softmax sanity
    for p in PIPELINE:
        g = p(g)
        g.validate()
        assert_close(out(g), ref)


def test_fold_const():
    g = fold_const.run(build())
    assert "b3" in g.consts and g.producer("b3") is None


def test_fold_bn():
    g = fold_bn.run(build())
    assert not [n for n in g.nodes if n.op == "batchnorm"]
    assert [n.op for n in g.nodes if n.op == "bias_add"].count("bias_add") == 3


def test_fuse_and_dce():
    g = build()
    ref = out(g)
    for p in (fold_const.run, fold_bn.run, fuse.run):
        g = p(g)
    ops = [n.op for n in g.nodes]
    assert ops.count("conv2d_fused") == 2 and "conv2d" not in ops
    assert "matmul_fused" in ops and "matmul" not in ops
    fused = [n for n in g.nodes if n.op == "conv2d_fused"]
    assert all(n.attrs["has_bias"] and n.attrs["has_relu"] for n in fused)
    assert g.producer("orphan") is not None and "unused" in g.consts
    g = dce.run(g)
    assert g.producer("orphan") is None and "unused" not in g.consts
    assert not [c for c in g.consts if c.startswith("bn")]  # bn params folded away
    g.validate()
    assert_close(out(g), ref)


def test_layout_nhwc():
    g = build()
    ref = out(g)
    g = layout.run(g)
    g.validate()
    assert_close(out(g), ref)
    back = {n.outputs[0] for n in g.nodes if n.op == "transpose" and n.attrs["perm"] == (0, 3, 1, 2)}
    for k, v in g.values.items():  # all 4-D activations NHWC except the deliberate NCHW re-transposes
        if len(v.shape) == 4 and k not in g.consts and k != "x" and k not in back:
            assert v.layout == "NHWC", (k, v)
    assert back == {"r2_nchw"}
    for n in g.nodes:
        if n.op in ("conv2d", "conv2d_fused"):
            assert n.attrs["layout"] == "NHWC" and n.attrs["weight_layout"] == "OHWI"
            assert g.consts[n.inputs[1]].shape[1:3] == (3, 3)
    assert g.nodes[0].op == "transpose" and g.nodes[0].inputs == ["x"]
    fl = next(n for n in g.nodes if n.op == "flatten")
    assert g.producer(fl.inputs[0]).op == "transpose"  # back to NCHW before flatten


def test_full_pipeline_and_json_roundtrip():
    g = build()
    ref = out(g)
    g = optimize(g)
    g.validate()
    assert_close(out(g), ref)
    s = g.to_json()
    g2 = Graph.from_json(s)
    assert g2.to_json() == s
    assert_close(out(g2), ref)
    assert "conv2d_fused" in str(g2)


def test_pad_transpose_reshape_interp():
    g = Graph(inputs=["x"], outputs=["y"])
    g.add_value("x", (1, 2, 2, 2), layout="NCHW")
    g.nodes += [
        Node("pad", ["x"], ["p"], {"before": (0, 0, 1, 0), "after": (0, 0, 0, 1)}),
        Node("transpose", ["p"], ["t"], {"perm": (0, 2, 3, 1)}),
        Node("reshape", ["t"], ["y"], {"shape": (1, -1)}),
    ]
    infer_shapes(g)
    assert g.values["p"].shape == (1, 2, 3, 3) and g.values["t"].shape == (1, 3, 3, 2) and g.values["y"].shape == (1, 18)
    x = array.array("f", range(8))
    y = interp.run(g, {"x": (x, (1, 2, 2, 2))})["y"]
    assert y[1] == (1, 18)
    # t[0,h,w,c] = p[0,c,h,w]; p has a zero row on top and zero col on right
    assert list(y[0])[:6] == [0, 0, 0, 0, 0, 0] and list(y[0])[6:10] == [0, 4, 1, 5]


def test_residual_add_relu_fuses_and_matches_eager():
    """The traced residual model: `add -> relu` folds into `add{has_relu}` and the optimized
    graph still matches the eager module (fold_bn changes rounding, hence verify_close)."""
    import mcugrad
    from mcugrad import models
    from mcugrad.ir.trace import trace
    from mcugrad.ir.verify import verify_close
    from mcugrad.tensor import Tensor

    mcugrad.seed(0)
    model = models.cifar_resnet_tiny(layout="NHWC", width=0.25)
    xs = [Tensor.randn((1, 32, 32, 3), layout="NHWC") for _ in range(2)]
    g = trace(model, xs[0])
    assert [n.op for n in g.nodes].count("add") == 3
    g = optimize(g)
    ops = [n.op for n in g.nodes]
    assert "relu" not in ops and "batchnorm" not in ops and "conv2d" not in ops, ops
    adds = [n for n in g.nodes if n.op == "add"]
    assert len(adds) == 3 and all(n.attrs["has_relu"] for n in adds)
    g.validate()
    verify_close(model, g, xs, rtol=1e-4, atol=1e-5)
