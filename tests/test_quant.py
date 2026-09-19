"""M5: PTQ int8 quantization + bit-exact simulator."""
import random
from array import array

import numpy as np

from mcugrad.ir import Graph, Node, infer_shapes, interp
from mcugrad.quant import (
    collect_ranges,
    dequantize,
    int8ops,
    layer_sensitivity,
    quantize,
    quantize_input,
    run_int8,
)

IN_SHAPE = (1, 8, 8, 3)


def build_graph(seed=0) -> Graph:
    rng = random.Random(seed)

    def rnd(n, s):
        return array("f", [rng.uniform(-s, s) for _ in range(n)])

    g = Graph(inputs=["x"], outputs=["p"])
    g.add_value("x", IN_SHAPE, layout="NHWC")
    conv = dict(stride=(1, 1), pad=(1, 1), groups=1, layout="NHWC", weight_layout="OHWI")
    g.add_const("w1", rnd(8 * 3 * 3 * 3, 0.4), (8, 3, 3, 3))
    g.add_const("b1", rnd(8, 0.2), (8,))
    g.add_node(Node("conv2d_fused", ["x", "w1", "b1"], ["c1"], {**conv, "has_bias": True, "has_relu": True}))
    g.add_node(Node("maxpool2d", ["c1"], ["p1"], dict(kernel=(2, 2), stride=(2, 2), pad=(0, 0), layout="NHWC")))
    g.add_const("w2", rnd(8 * 3 * 3 * 1, 0.4), (8, 3, 3, 1))
    g.add_const("b2", rnd(8, 0.2), (8,))
    g.add_node(Node("conv2d_fused", ["p1", "w2", "b2"], ["c2"],
                    {**conv, "groups": 8, "has_bias": True, "has_relu": True}))
    g.add_const("w3", rnd(8 * 1 * 1 * 8, 0.4), (8, 1, 1, 8))
    g.add_node(Node("conv2d_fused", ["c2", "w3"], ["c3"],
                    {**conv, "pad": (0, 0), "has_bias": False, "has_relu": False}))
    g.add_node(Node("flatten", ["c3"], ["f"], {}))
    g.add_const("w4", rnd(128 * 10, 0.15), (128, 10))
    g.add_const("b4", rnd(10, 0.2), (10,))
    g.add_node(Node("matmul_fused", ["f", "w4", "b4"], ["l"], dict(has_bias=True, has_relu=False)))
    g.add_node(Node("softmax", ["l"], ["p"], dict(axis=-1)))
    infer_shapes(g)
    g.validate()
    return g


def rand_inputs(n, seed):
    rng = random.Random(seed)
    k = 1
    for d in IN_SHAPE:
        k *= d
    return [array("f", [rng.uniform(-1, 1) for _ in range(k)]) for _ in range(n)]


def setup(per_channel=True):
    g = build_graph()
    ranges = collect_ranges(g, ({"x": (x, IN_SHAPE)} for x in rand_inputs(16, 1)), 16)
    return g, quantize(g, ranges, per_channel=per_channel)


def run_both(g, gq, x):
    xq = quantize_input(x, *[gq.values["x"].quant[k][0] for k in ("scale", "zero_point")])
    yq = run_int8(gq, {"x": (xq, IN_SHAPE)})["p"]
    pq = np.array(dequantize(yq, 1 / 256, -128))
    pf = np.array(interp.run(g, {"x": (x, IN_SHAPE)})["p"][0])
    return pf, pq


def test_int8_close_to_fp32():
    g, gq = setup()
    agree, maxerr = 0, 0.0
    for x in rand_inputs(50, 2):
        pf, pq = run_both(g, gq, x)
        agree += int(pf.argmax() == pq.argmax())
        maxerr = max(maxerr, float(np.abs(pf - pq).max()))
    assert agree >= 45, agree
    assert maxerr < 0.1, maxerr


def test_sim_matches_c_kernels_bytewise():
    _, gq = setup()
    C = int8ops.load_c()
    for x in rand_inputs(5, 3):
        xq = quantize_input(x, gq.values["x"].quant["scale"][0], gq.values["x"].quant["zero_point"][0])
        py = run_int8(gq, {"x": (xq, IN_SHAPE)})["p"]
        c = run_int8(gq, {"x": (xq, IN_SHAPE)}, ops=C)["p"]
        assert py.tobytes() == c.tobytes()


def test_per_tensor_weights_runs():
    g, gq = setup(per_channel=False)
    w = gq.consts["w1"]
    assert w.dtype == "i8" and len(set(w.quant["scale"])) == 1 and len(w.quant["scale"]) == 8
    pf, pq = run_both(g, gq, rand_inputs(1, 4)[0])
    assert np.abs(pf - pq).max() < 0.2


def test_layer_sensitivity_one_entry_per_fused_node():
    g = build_graph()
    ranges = collect_ranges(g, ({"x": (x, IN_SHAPE)} for x in rand_inputs(4, 1)))
    xs = rand_inputs(5, 5)
    ref = [np.array(interp.run(g, {"x": (x, IN_SHAPE)})["p"][0]) for x in xs]

    def eval_fn(gf):
        assert gf.consts["w1"].dtype == "f32"
        return float(np.mean([np.abs(r - np.array(interp.run(gf, {"x": (x, IN_SHAPE)})["p"][0])).max()
                              for r, x in zip(ref, xs)]))

    sens = layer_sensitivity(g, ranges, eval_fn)
    fused = [n.outputs[0] for n in g.nodes if n.op in ("conv2d_fused", "matmul_fused")]
    assert sorted(sens) == sorted(fused) and len(sens) == 4
    assert all(0 <= v < 0.1 for v in sens.values())


def test_schema_and_json_roundtrip():
    _, gq = setup()
    for name in ("x", "c1", "p1", "c2", "c3", "f", "l"):
        v = gq.values[name]
        assert v.dtype == "i8" and v.quant["axis"] is None and len(v.quant["scale"]) == 1
    assert gq.values["p"].quant == {"scale": [1 / 256], "zero_point": [-128], "axis": None}
    assert gq.consts["w1"].quant["axis"] == 0 and gq.consts["w1"].data.typecode == "b"
    assert gq.consts["w4"].quant["axis"] == 1 and len(gq.consts["w4"].quant["scale"]) == 10
    assert gq.consts["b1"].dtype == "i32" and gq.consts["b1"].data.typecode == "i"
    c3 = next(n for n in gq.nodes if n.outputs == ["c3"])
    assert c3.attrs["has_bias"] and gq.consts[c3.inputs[2]].dtype == "i32"
    c1 = next(n for n in gq.nodes if n.outputs == ["c1"])
    assert c1.attrs["act_min"] == c1.attrs["y_zp"] and c1.attrs["act_max"] == 127
    assert set(c1.attrs) >= {"x_zp", "y_zp", "out_mult", "out_shift", "act_min", "act_max"}
    sm = next(n for n in gq.nodes if n.op == "softmax")
    assert len(sm.attrs["exp_lut"]) == 256 and sm.attrs["lut_bits"] == 16

    g2 = Graph.from_json(gq.to_json())
    for k, c in gq.consts.items():
        assert g2.consts[k].dtype == c.dtype and g2.consts[k].quant == c.quant
        assert g2.consts[k].data.typecode == c.data.typecode and g2.consts[k].data == c.data
    for k, v in gq.values.items():
        assert g2.values[k].quant == v.quant and g2.values[k].dtype == v.dtype
    x = rand_inputs(1, 6)[0]
    xq = quantize_input(x, gq.values["x"].quant["scale"][0], gq.values["x"].quant["zero_point"][0])
    assert run_int8(g2, {"x": (xq, IN_SHAPE)})["p"] == run_int8(gq, {"x": (xq, IN_SHAPE)})["p"]
