"""gpu-m4, constant folding (ir/passes/fold_const.py) as the CUDA backend sees it.

Work whose inputs are all constants is done once at compile time: the folded graph launches no
kernel for it and uploads the result as one more weight, and the output does not change.
"""
from array import array

from test_cuda_fp32 import rnd, within

from mcugrad.codegen.cuda import build, emit_cuda, run
from mcugrad.ir import interp
from mcugrad.ir.nodes import Graph, Node, infer_shapes
from mcugrad.ir.passes import dce, fold_const


def _graph():
    """y = conv(x, w) + (b1 + b2) * k: the bias sum and the scale are const-only subgraphs.
    (Conv/fc weights must be consts for this backend, as for the C backend, so a weight
    transpose is not runnable unfolded.)"""
    g = Graph(inputs=["x"], outputs=["y"])
    g.add_value("x", (1, 5, 5, 3), layout="NHWC")
    g.add_const("w", rnd(4 * 3 * 3 * 3, seed=2), (4, 3, 3, 3))
    g.add_const("k", rnd(4, seed=5), (4,))
    g.add_const("b1", rnd(4, seed=3), (4,))
    g.add_const("b2", rnd(4, seed=4), (4,))
    g.nodes += [
        Node("add", ["b1", "b2"], ["b0"], {}),
        Node("mul", ["b0", "k"], ["b"], {}),
        Node("conv2d", ["x", "w"], ["c"], {"layout": "NHWC", "weight_layout": "OHWI", "pad": (1, 1)}),
        Node("add", ["c", "b"], ["y"], {}),
    ]
    return infer_shapes(g)


def test_folded_graph_launches_no_const_work(tmp_path):
    g = _graph()
    x = rnd(75)
    ref = interp.run(g, {"x": (x, (1, 5, 5, 3))})["y"][0]
    unfolded = emit_cuda(g)["model.cu"]
    gf = dce.run(fold_const.run(_graph()))
    assert [n.op for n in gf.nodes] == ["conv2d", "add"]
    assert "b" in gf.consts and gf.producer("b") is None
    folded = emit_cuda(gf)["model.cu"]
    assert unfolded.count("MG_LAUNCH(") - folded.count("MG_LAUNCH(") == 2
    for name, gg in (("unfolded", g), ("folded", gf)):
        y = run(build(emit_cuda(gg), str(tmp_path / name)), array("f", x))
        assert within(y, ref), name
