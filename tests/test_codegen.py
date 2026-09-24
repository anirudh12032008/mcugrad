"""M6: emitted C99 model.c is byte-identical to the Python int8 simulator (int8ops) on the host."""
import random
import re
import subprocess
from array import array

import pytest

from mcugrad.codegen import emit, emit_testset, plan_graph
from mcugrad.codegen.hosttest import compile_and_load, run_c, verify, write_bitexact_csv
from mcugrad.ir.nodes import Graph, Node, infer_shapes, prod
from mcugrad.quant import int8ops

R = random.Random(1234)


# ---------------------------------------------------------------- hand-built INT8 graphs
def _requant_attrs(n_out):
    return {"out_mult": [R.randint(1 << 30, (1 << 31) - 1) for _ in range(n_out)],
            "out_shift": [R.randint(-10, -2) for _ in range(n_out)]}


def _act(g, name, shape, layout=None, zp=None, scale=None):
    v = g.add_value(name, shape, "i8", layout)
    v.quant = {"scale": [scale if scale is not None else R.uniform(0.01, 0.1)],
               "zero_point": [zp if zp is not None else R.randint(-20, 20)], "axis": None}
    return v


def _conv(g, x, name, cin, cout, k, pad, groups=1, relu=True, stride=1):
    g.add_const(f"w_{name}", [R.randint(-127, 127) for _ in range(cout * k * k * (cin // groups))],
                (cout, k, k, cin // groups), "i8")
    g.add_const(f"b_{name}", [R.randint(-2000, 2000) for _ in range(cout)], (cout,), "i32")
    y_zp = R.randint(-128, 0) if relu else R.randint(-20, 20)
    g.nodes.append(Node("conv2d_fused", [x, f"w_{name}", f"b_{name}"], [name], {
        "stride": (stride, stride), "pad": (pad, pad), "groups": groups, "layout": "NHWC",
        "weight_layout": "OHWI", "has_bias": True, "has_relu": relu,
        "x_zp": g.values[x].quant["zero_point"][0], "y_zp": y_zp,
        "act_min": y_zp if relu else -128, "act_max": 127, **_requant_attrs(cout)}))
    return name, y_zp


def _fc(g, x, name, k, m):
    g.add_const(f"w_{name}", [R.randint(-127, 127) for _ in range(k * m)], (k, m), "i8")
    g.add_const(f"b_{name}", [R.randint(-2000, 2000) for _ in range(m)], (m,), "i32")
    g.nodes.append(Node("matmul_fused", [x, f"w_{name}", f"b_{name}"], [name], {
        "has_bias": True, "has_relu": False, "x_zp": g.values[x].quant["zero_point"][0], "y_zp": 3,
        "act_min": -128, "act_max": 127, **_requant_attrs(m)}))
    return name


def _finish(g, x, k, m, x_scale=0.05):
    """flatten -> matmul_fused -> softmax; sets graph output."""
    g.nodes.append(Node("flatten", [x], ["flat"], {}))
    infer_shapes(g)
    _act(g, "flat", g.values["flat"].shape, zp=g.values[x].quant["zero_point"][0])
    fc = _fc(g, "flat", "fc", k, m)
    infer_shapes(g)
    _act(g, fc, (1, m), zp=3, scale=x_scale)
    g.nodes.append(Node("softmax", [fc], ["probs"], {"axis": 1, "x_zp": 3, "lut_bits": 16,
                                                     "exp_lut": list(int8ops.softmax_exp_lut(x_scale))}))
    _act(g, "probs", (1, m), zp=-128, scale=1 / 256)
    g.outputs = ["probs"]
    g.validate()
    return g


def graph_a():
    """1x8x8x3 -> conv3x3 relu 8ch -> maxpool2 -> dw conv3x3 relu -> conv1x1 -> flatten -> fc -> softmax."""
    g = Graph(inputs=["x"])
    _act(g, "x", (1, 8, 8, 3), "NHWC", zp=-1, scale=1 / 128)
    c1, zp1 = _conv(g, "x", "c1", 3, 8, 3, 1)
    infer_shapes(g)
    _act(g, c1, g.values[c1].shape, "NHWC", zp=zp1)
    g.nodes.append(Node("maxpool2d", [c1], ["p1"], {"kernel": (2, 2), "stride": (2, 2), "pad": (0, 0), "layout": "NHWC"}))
    infer_shapes(g)
    _act(g, "p1", g.values["p1"].shape, "NHWC", zp=zp1)
    c2, zp2 = _conv(g, "p1", "c2", 8, 8, 3, 1, groups=8)
    infer_shapes(g)
    _act(g, c2, g.values[c2].shape, "NHWC", zp=zp2)
    c3, zp3 = _conv(g, c2, "c3", 8, 4, 1, 0, relu=False)
    infer_shapes(g)
    _act(g, c3, g.values[c3].shape, "NHWC", zp=zp3)
    return _finish(g, c3, 4 * 4 * 4, 10)


def graph_b():
    """pad -> two convs of the same input -> add -> avgpool -> transpose NHWC->NCHW -> transpose back -> fc."""
    g = Graph(inputs=["x"])
    _act(g, "x", (1, 6, 6, 4), "NHWC", zp=5)
    g.nodes.append(Node("pad", ["x"], ["xp"], {"before": (0, 1, 1, 0), "after": (0, 1, 1, 0), "value": 5}))
    infer_shapes(g)
    _act(g, "xp", g.values["xp"].shape, "NHWC", zp=5)
    ca, zpa = _conv(g, "xp", "ca", 4, 8, 3, 0, relu=False)
    cb, zpb = _conv(g, "xp", "cb", 4, 8, 3, 0, relu=False)
    infer_shapes(g)
    _act(g, ca, g.values[ca].shape, "NHWC", zp=zpa)
    _act(g, cb, g.values[cb].shape, "NHWC", zp=zpb)
    g.nodes.append(Node("add", [ca, cb], ["sum"], {
        "x1_zp": zpa, "x2_zp": zpb, "y_zp": -7, "left_shift": 20,
        "x1_mult": R.randint(1 << 30, (1 << 31) - 1), "x1_shift": -1,
        "x2_mult": R.randint(1 << 30, (1 << 31) - 1), "x2_shift": -2,
        "out_mult": R.randint(1 << 30, (1 << 31) - 1), "out_shift": -18,
        "act_min": -128, "act_max": 127}))
    infer_shapes(g)
    _act(g, "sum", g.values["sum"].shape, "NHWC", zp=-7)
    g.nodes.append(Node("avgpool2d", ["sum"], ["ap"], {"kernel": (3, 3), "stride": (2, 2), "pad": (1, 1), "layout": "NHWC"}))
    infer_shapes(g)
    _act(g, "ap", g.values["ap"].shape, "NHWC", zp=-7)
    s = g.values["ap"].shape
    _act(g, "t1", (s[0], s[3], s[1], s[2]), "NCHW", zp=-7)
    g.nodes.append(Node("transpose", ["ap"], ["t1"], {"perm": (0, 3, 1, 2)}))
    _act(g, "t2", s, "NHWC", zp=-7)
    g.nodes.append(Node("transpose", ["t1"], ["t2"], {"perm": (0, 2, 3, 1)}))
    g.nodes.append(Node("reshape", ["t2"], ["r"], {"shape": (1, -1)}))
    infer_shapes(g)
    _act(g, "r", g.values["r"].shape, zp=-7)
    return _finish(g, "r", prod(s), 5)


# ---------------------------------------------------------------- per-node Python reference (int8ops)
def sim(g, x):
    env = {g.inputs[0]: x, **{k: c.data for k, c in g.consts.items()}}
    for n in g.nodes:
        a, op = n.attrs, n.op
        xi = env[n.inputs[0]]
        xs = g.values[n.inputs[0]].shape
        amin, amax = a.get("act_min", -128), a.get("act_max", 127)
        if op == "conv2d_fused":
            O, KH, KW, _ = g.consts[n.inputs[1]].shape
            y = int8ops.conv2d_nhwc_s8(xi, *xs, env[n.inputs[1]], O, KH, KW, env[n.inputs[2]],
                                       *a["stride"], *a["pad"], a["groups"], a["x_zp"], a["y_zp"],
                                       a["out_mult"], a["out_shift"], amin, amax)
        elif op == "matmul_fused":
            K, M = g.consts[n.inputs[1]].shape
            w = env[n.inputs[1]]
            wt = array("b", [w[k * M + m] for m in range(M) for k in range(K)])
            y = int8ops.fc_s8(xi, xs[0], K, wt, M, env[n.inputs[2]], a["x_zp"], a["y_zp"],
                              a["out_mult"], a["out_shift"], amin, amax)
        elif op in ("maxpool2d", "avgpool2d"):
            fn = int8ops.maxpool2d_nhwc_s8 if op == "maxpool2d" else int8ops.avgpool2d_nhwc_s8
            y = fn(xi, *xs, *a["kernel"], *a["stride"], *a["pad"], amin, amax)
        elif op == "add":
            y = int8ops.add_s8(prod(xs), xi, a["x1_zp"], a["x1_mult"], a["x1_shift"], env[n.inputs[1]],
                               a["x2_zp"], a["x2_mult"], a["x2_shift"], a["y_zp"], a["out_mult"], a["out_shift"], amin, amax)
        elif op == "softmax":
            y = int8ops.softmax_s8(xi, prod(xs[:-1]), xs[-1], a["exp_lut"])
        elif op == "pad":
            b, e = a["before"], a["after"]
            y = int8ops.pad_s8(xi, *xs, b[1], e[1], b[2], e[2], a["value"])
        elif op == "transpose":
            if tuple(a["perm"]) == (0, 2, 3, 1):
                y = int8ops.transpose_nchw_to_nhwc_s8(xi, *xs)
            else:  # NHWC->NCHW: [N][HW][C] -> [N][C][HW]
                y = int8ops.transpose_nchw_to_nhwc_s8(xi, xs[0], xs[1] * xs[2], xs[3], 1)
        elif op in ("flatten", "reshape"):
            y = xi
        else:
            raise ValueError(op)
        env[n.outputs[0]] = y
    return env[g.outputs[0]]


def _inputs(g, n=20):
    size = prod(g.values[g.inputs[0]].shape)
    return [array("b", [R.randint(-128, 127) for _ in range(size)]) for _ in range(n)]


def _strip_comments(src):
    return re.sub(r"/\*.*?\*/", "", src, flags=re.S)


@pytest.mark.parametrize("build", [graph_a, graph_b])
def test_c_matches_python_bitexact(build, tmp_path):
    g = build()
    files = emit(g)
    lib = compile_and_load(files, str(tmp_path))  # -Werror -pedantic
    xs = _inputs(g)
    ref = [sim(g, x) for x in xs]
    out = [run_c(lib, x) for x in xs]
    assert out == ref
    assert len({bytes(r) for r in ref}) > 1  # outputs actually vary with the input
    code = _strip_comments(files["model.c"])
    for bad in ("malloc", "float", "double", "math.h"):
        assert bad not in code, bad
    if build is graph_a:  # 3x3, depthwise and 1x1 convs each get their own kernel
        for k in ("mg_conv2d_nhwc_s8(", "mg_dwconv2d_nhwc_s8(", "mg_conv1x1_nhwc_s8("):
            assert k in code, k
    _, p, _ = plan_graph(g)
    assert p.peak > 0
    assert f"#define MODEL_ARENA_BYTES  {p.peak}" in files["model.h"]
    assert verify(g, xs[:5], sim, workdir=str(tmp_path / "v")) == 0


def test_testset_emission_compiles(tmp_path):
    g = graph_a()
    files = emit(g)
    xs = _inputs(g, 4)
    files.update(emit_testset(xs, [0, 1, 2, 3], 3))
    assert "#define TESTSET_N 3" in files["testset.h"]
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-pedantic", "-Werror", "-c", "testset.c"],
                   cwd=tmp_path, check=True)


def test_bitexact_csv(tmp_path):
    p = tmp_path / "host_bitexact.csv"
    write_bitexact_csv("m", 20, 0, str(p))
    assert p.read_text().splitlines() == ["model,n_images,mismatches", "m,20,0"]


# ---------------------------------------------------------------- real traced residual model
def _resnet_int8(width=0.25, n_calib=2):
    """models.cifar_resnet_tiny -> trace -> optimize -> calibrate -> quantize (random init).

    RANDOM WEIGHTS, RANDOM CALIBRATION DATA: this proves the compiler pipeline, never accuracy.
    width=0.25 keeps the same topology (3 residual adds) but makes the fp32 calibration
    interpreter affordable in a unit test.
    """
    import mcugrad
    from mcugrad import models
    from mcugrad.ir.passes import optimize
    from mcugrad.ir.trace import trace
    from mcugrad.quant import collect_ranges, quantize
    from mcugrad.tensor import Tensor

    mcugrad.seed(0)
    shape = (1, 32, 32, 3)
    model = models.cifar_resnet_tiny(layout="NHWC", width=width)
    g = optimize(trace(model, Tensor.randn(shape, layout="NHWC")))
    rnd = lambda: array("f", [R.gauss(0, 1) for _ in range(prod(shape))])  # noqa: E731
    ranges = collect_ranges(g, [{g.inputs[0]: (rnd(), shape)} for _ in range(n_calib)])
    return quantize(g, ranges, per_channel=True), shape


def test_traced_residual_model_c_matches_sim(tmp_path):
    """End-to-end on a real traced model with skip connections: emitted C == quant.sim, bit for bit."""
    from mcugrad.quant import quantize_input, run_int8

    gq, shape = _resnet_int8()
    adds = [n for n in gq.nodes if n.op == "add"]
    assert len(adds) == 3 and all(n.attrs["has_relu"] for n in adds), [n.op for n in gq.nodes]

    files = emit(gq, model_name="cifar_resnet_tiny_randinit")
    assert "mg_add_s8" in _strip_comments(files["model.c"])  # the add kernel really is executed
    lib = compile_and_load(files, str(tmp_path))  # cc -std=c99 -Wall -Wextra -pedantic -Werror
    q = gq.values[gq.inputs[0]].quant
    xs = [quantize_input(array("f", [R.gauss(0, 1) for _ in range(prod(shape))]),
                         q["scale"][0], q["zero_point"][0]) for _ in range(50)]

    # int8ops.load_c() and the pure-Python int8ops are proven equal byte for byte in
    # test_int8_kernels.py / test_quant.py, so the 50-input sweep uses the fast one and only
    # a few inputs go through the (much slower) pure-Python simulator.
    c_ops = int8ops.load_c()
    out = [run_c(lib, x) for x in xs]
    assert out == [run_int8(gq, {gq.inputs[0]: (x, shape)}, ops=c_ops)[gq.outputs[0]] for x in xs]
    assert out[:3] == [run_int8(gq, {gq.inputs[0]: (x, shape)})[gq.outputs[0]] for x in xs[:3]]
    assert len({bytes(o) for o in out}) > 1

    code = _strip_comments(files["model.c"])
    for bad in ("malloc", "float", "double", "math.h"):
        assert bad not in code, bad
    _, p, _ = plan_graph(gq)
    assert f"#define MODEL_ARENA_BYTES  {p.peak}" in files["model.h"]


# ---------------------------------------------------------------- fusion off (M6 ablation)
def _nofuse_int8(name, layout, shape, n_calib=2, **kw):
    """Trace a real model with `ir.passes.fuse` removed, calibrate, quantize (random init).

    RANDOM WEIGHTS, RANDOM CALIBRATION DATA: this proves the compiler pipeline, never accuracy.
    The graph keeps bare `conv2d`/`matmul` plus `bias_add`/`relu`, which quantize turns into
    conv/matmul with a zero bias and `affine` nodes (mcugrad/quant/QUANT.md).
    """
    import mcugrad
    from mcugrad import models
    from mcugrad.ir.passes import PIPELINE, fuse, optimize
    from mcugrad.ir.trace import trace
    from mcugrad.quant import collect_ranges, quantize
    from mcugrad.tensor import Tensor

    mcugrad.seed(0)
    model = getattr(models, name)(layout=layout, **kw)
    model.eval()
    rnd = lambda: array("f", [R.gauss(0, 1) for _ in range(prod(shape))])  # noqa: E731
    g = optimize(trace(model, Tensor(rnd(), shape, layout=layout)),
                 [p for p in PIPELINE if p is not fuse.run])
    assert {n.op for n in g.nodes} >= {"bias_add", "relu"}
    ranges = collect_ranges(g, [{g.inputs[0]: (rnd(), shape)} for _ in range(n_calib)])
    return quantize(g, ranges, per_channel=True), shape


@pytest.mark.parametrize("name,layout,shape,kw", [
    ("mnist_cnn", "NCHW", (1, 1, 28, 28), {}),
    ("cifar_mobilenet", "NHWC", (1, 32, 32, 3), {"width": 0.25}),
])
def test_fusion_off_model_c_matches_sim(name, layout, shape, kw, tmp_path):
    """The fusion-off graph really is emittable: C == quant.sim, bit for bit, over 50 inputs."""
    from mcugrad.quant import quantize_input, run_int8

    gq, shape = _nofuse_int8(name, layout, shape, **kw)
    ops = [n.op for n in gq.nodes]
    assert "affine" in ops and not any(o.endswith("_fused") for o in ops), ops

    files = emit(gq, model_name=f"{name}_nofuse")
    code = _strip_comments(files["model.c"])
    assert "mg_affine_s8" in code
    assert "conv2d_fused" not in code and "matmul_fused" not in code
    lib = compile_and_load(files, str(tmp_path))  # cc -std=c99 -Wall -Wextra -pedantic -Werror
    q = gq.values[gq.inputs[0]].quant
    xs = [quantize_input(array("f", [R.gauss(0, 1) for _ in range(prod(shape))]),
                         q["scale"][0], q["zero_point"][0]) for _ in range(50)]
    c_ops = int8ops.load_c()   # proven byte-identical to pure Python in test_int8_kernels.py
    out = [run_c(lib, x) for x in xs]
    assert out == [run_int8(gq, {gq.inputs[0]: (x, shape)}, ops=c_ops)[gq.outputs[0]] for x in xs]
    assert out[:2] == [run_int8(gq, {gq.inputs[0]: (x, shape)})[gq.outputs[0]] for x in xs[:2]]
    assert len({bytes(o) for o in out}) > 1

    for bad in ("malloc", "float", "double", "math.h"):
        assert bad not in code, bad
    _, p, _ = plan_graph(gq)
    assert f"#define MODEL_ARENA_BYTES  {p.peak}" in files["model.h"]


def test_write_bitexact_csv_replaces_same_model(tmp_path):
    from mcugrad.codegen.hosttest import write_bitexact_csv
    p = str(tmp_path / "hb.csv")
    write_bitexact_csv("a", 10, 0, p)
    write_bitexact_csv("b", 20, 1, p)
    write_bitexact_csv("a", 30, 0, p)  # re-run replaces, does not append
    assert open(p).read().splitlines() == ["model,n_images,mismatches", "a,30,0", "b,20,1"]
