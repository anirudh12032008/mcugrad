"""bench/export_onnx.py: decode the hand-encoded ONNX QDQ protobuf with a stdlib reader.

No onnx package (hard rule). The reader below understands exactly the wire types the exporter
writes; numpy is only the oracle for the weight layout transposes (OHWI -> OIHW, depthwise
[C,KH,KW,1] -> [C,1,KH,KW]) that silently broke the TFLite exporter once (MILESTONE_8.md).
"""
import base64
import random
import struct

import numpy as np

from bench.export_onnx import to_onnx

FLOAT, INT8, INT32, INT64 = 1, 3, 6, 7


# ---- minimal protobuf reader -------------------------------------------------------------------
def _varint(b: bytes, i: int) -> tuple[int, int]:
    n = shift = 0
    while True:
        c = b[i]
        i += 1
        n |= (c & 0x7F) << shift
        shift += 7
        if not c & 0x80:
            return n, i


def fields(b: bytes) -> dict[int, list]:
    """message bytes -> {field_number: [value, ...]} (varint ints, raw bytes, f32 floats)."""
    out: dict[int, list] = {}
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
            v = v - (1 << 64) if v >= 1 << 63 else v
        elif wt == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif wt == 5:
            v, i = struct.unpack("<f", b[i:i + 4])[0], i + 4
        else:
            raise ValueError(f"unexpected wire type {wt}")
        out.setdefault(f, []).append(v)
    return out


def decode(blob: bytes) -> dict:
    m = fields(blob)
    g = fields(m[7][0])
    inits = {}
    for t in g.get(5, []):
        t = fields(t)
        dt, dims, raw = t[2][0], t.get(1, []), t[9][0]
        fmt = {FLOAT: "f", INT8: "b", INT32: "i", INT64: "q"}[dt]
        inits[t[8][0].decode()] = (dt, dims, list(struct.unpack(f"<{len(raw) // struct.calcsize(fmt)}{fmt}", raw)))
    nodes = []
    for n in g[1]:
        n = fields(n)
        attrs = {}
        for a in n.get(5, []):
            a = fields(a)
            attrs[a[1][0].decode()] = a[3][0] if 3 in a else a.get(8, []) if 8 in a else a[2][0]
        nodes.append({"op": n[4][0].decode(), "in": [s.decode() for s in n.get(1, [])],
                      "out": [s.decode() for s in n[2]], "attrs": attrs})

    def vi(b: bytes) -> tuple[str, int, list[int]]:
        v = fields(b)
        tt = fields(fields(v[2][0])[1][0])
        dims = [fields(d)[1][0] for d in fields(tt[2][0]).get(1, [])]
        return v[1][0].decode(), tt[1][0], dims

    opset = fields(m[8][0])
    return {"ir_version": m[1][0], "opset": (opset.get(1, [b""])[0], opset[2][0]),
            "inputs": [vi(x) for x in g[11]], "outputs": [vi(x) for x in g[12]],
            "inits": inits, "nodes": nodes}


# ---- a tiny int8 IR graph in Graph.to_json() form ----------------------------------------------
def _const(dtype: str, shape: list[int], data: list[int], quant=None) -> dict:
    fmt = {"i8": "b", "i32": "i"}[dtype]
    return {"dtype": dtype, "shape": shape, "quant": quant,
            "data": base64.b64encode(struct.pack(f"<{len(data)}{fmt}", *data)).decode()}


def _val(name, shape, layout, scale, zp):
    return {"name": name, "shape": shape, "dtype": "i8", "layout": layout,
            "quant": {"scale": [scale], "zero_point": [zp], "axis": None}}


def _conv_attrs(groups: int, relu: bool, y_zp: int, c: int) -> dict:
    return {"stride": [1, 1], "pad": [1, 1], "groups": groups, "layout": "NHWC",
            "weight_layout": "OHWI", "has_bias": True, "has_relu": relu, "x_zp": 0, "y_zp": y_zp,
            "out_mult": [1 << 30] * c, "out_shift": [0] * c,
            "act_min": y_zp if relu else -128, "act_max": 127}


def tiny_graph(seed: int = 0) -> tuple[dict, dict]:
    """NHWC [1,6,6,3] -> conv3x3 (4 out, relu) -> depthwise3x3 -> maxpool2 -> flatten -> fc 5."""
    r = random.Random(seed)
    ri8 = lambda n: [r.randint(-127, 127) for _ in range(n)]  # noqa: E731
    wq = lambda c, axis: {"scale": [r.uniform(1e-3, 1e-2) for _ in range(c)],  # noqa: E731
                          "zero_point": [0] * c, "axis": axis}
    w = {"w1": (_const("i8", [4, 3, 3, 3], ri8(108), wq(4, 0))),
         "w2": (_const("i8", [4, 3, 3, 1], ri8(36), wq(4, 0))),
         "w3": (_const("i8", [36, 5], ri8(180), wq(5, 1)))}
    consts = {**w, "b1": _const("i32", [4], [1, -2, 3, -4]), "b2": _const("i32", [4], [0, 5, 0, -5]),
              "b3": _const("i32", [5], [7, 0, -7, 1, 2])}
    g = {
        "inputs": ["x"], "outputs": ["y"],
        "values": [_val("x", [1, 6, 6, 3], "NHWC", 0.02, -3), _val("c1", [1, 6, 6, 4], "NHWC", 0.05, -128),
                   _val("c2", [1, 6, 6, 4], "NHWC", 0.04, 10), _val("p", [1, 3, 3, 4], "NHWC", 0.04, 10),
                   _val("f", [1, 36], None, 0.04, 10), _val("y", [1, 5], None, 0.1, -1)],
        "nodes": [
            {"op": "conv2d_fused", "inputs": ["x", "w1", "b1"], "outputs": ["c1"], "attrs": _conv_attrs(1, True, -128, 4)},
            {"op": "conv2d_fused", "inputs": ["c1", "w2", "b2"], "outputs": ["c2"], "attrs": _conv_attrs(4, False, 10, 4)},
            {"op": "maxpool2d", "inputs": ["c2"], "outputs": ["p"],
             "attrs": {"kernel": [2, 2], "stride": [2, 2], "pad": [0, 0], "layout": "NHWC"}},
            {"op": "flatten", "inputs": ["p"], "outputs": ["f"], "attrs": {}},
            {"op": "matmul_fused", "inputs": ["f", "w3", "b3"], "outputs": ["y"],
             "attrs": {"has_bias": True, "has_relu": False, "x_zp": 10, "y_zp": -1, "out_mult": [1 << 30] * 5,
                       "out_shift": [0] * 5, "act_min": -128, "act_max": 127}},
        ],
        "consts": consts,
    }
    return g, {k: np.frombuffer(base64.b64decode(c["data"]), np.int8).reshape(c["shape"]) for k, c in w.items()}


def _producer(m: dict, name: str) -> dict:
    (n,) = [n for n in m["nodes"] if name in n["out"]]
    return n


def test_model_header_and_io():
    g, _ = tiny_graph()
    m = decode(to_onnx(g, "tiny"))
    assert m["ir_version"] == 8 and m["opset"] == (b"", 13)
    # input keeps testset.c's NHWC int8 bytes; output is the int8 logits
    assert m["inputs"] == [("x", INT8, [1, 6, 6, 3])]
    ((yname, ydt, ydims),) = m["outputs"]
    assert (ydt, ydims) == (INT8, [1, 5])
    assert _producer(m, yname)["op"] == "QuantizeLinear"
    first = _producer(m, _producer(m, [n for n in m["nodes"] if n["op"] == "Conv"][0]["in"][0])["in"][0])
    assert first["op"] == "Transpose" and first["attrs"]["perm"] == [0, 3, 1, 2]


def test_every_tensor_is_defined_once_and_topologically():
    g, _ = tiny_graph()
    m = decode(to_onnx(g))
    known = {"x", *m["inits"]}
    for n in m["nodes"]:
        assert all(i in known for i in n["in"]), n
        assert not set(n["out"]) & known, n
        known |= set(n["out"])


def test_weights_are_the_same_int8_values_in_onnx_layout():
    g, w = tiny_graph()
    m = decode(to_onnx(g))
    convs = [n for n in m["nodes"] if n["op"] == "Conv"]
    assert [c["attrs"]["group"] for c in convs] == [1, 4]
    assert all(c["attrs"]["pads"] == [1, 1, 1, 1] and c["attrs"]["kernel_shape"] == [3, 3] for c in convs)
    for conv, key in zip(convs, ("w1", "w2")):
        dq = _producer(m, conv["in"][1])
        assert dq["op"] == "DequantizeLinear" and dq["attrs"]["axis"] == 0
        dt, dims, data = m["inits"][dq["in"][0]]
        want = w[key].transpose(0, 3, 1, 2)              # OHWI -> OIHW (depthwise: [C,1,KH,KW])
        assert dt == INT8 and dims == list(want.shape)
        assert np.array_equal(np.array(data, np.int8).reshape(dims), want)
        _, sdims, scale = m["inits"][dq["in"][1]]
        assert sdims == [4] and np.allclose(scale, g["consts"][key]["quant"]["scale"], rtol=1e-7)
    mm = [n for n in m["nodes"] if n["op"] == "MatMul"][0]
    dq = _producer(m, mm["in"][1])
    assert dq["attrs"]["axis"] == 1                       # mcugrad [K,N], per-channel on N
    dt, dims, data = m["inits"][dq["in"][0]]
    assert dims == [36, 5] and np.array_equal(np.array(data, np.int8).reshape(dims), w["w3"])


def test_bias_scale_is_x_scale_times_w_scale():
    g, _ = tiny_graph()
    m = decode(to_onnx(g))
    conv = [n for n in m["nodes"] if n["op"] == "Conv"][0]
    dq = _producer(m, conv["in"][2])
    dt, dims, data = m["inits"][dq["in"][0]]
    assert dt == INT32 and data == [1, -2, 3, -4]
    want = [0.02 * s for s in g["consts"]["w1"]["quant"]["scale"]]
    assert np.allclose(m["inits"][dq["in"][1]][2], want, rtol=1e-6)


def test_requant_points_and_nhwc_flatten_order():
    """Q after every conv/fc with that value's own scale/zp; relu before Q only where fused;
    maxpool stays f32 (no requant); flattening an NHWC value transposes to NHWC first."""
    g, _ = tiny_graph()
    m = decode(to_onnx(g))
    ops = [n["op"] for n in m["nodes"]]
    assert ops.count("Relu") == 1 and "Pad" not in ops
    q = [n for n in m["nodes"] if n["op"] == "QuantizeLinear"]
    got = [(m["inits"][n["in"][1]][2][0], m["inits"][n["in"][2]][2][0]) for n in q]
    assert [(round(s, 6), z) for s, z in got] == [(0.05, -128), (0.04, 10), (0.1, -1)]
    assert _producer(m, q[0]["in"][0])["op"] == "Relu"
    reshape = [n for n in m["nodes"] if n["op"] == "Reshape"][0]
    t = _producer(m, reshape["in"][0])
    assert t["op"] == "Transpose" and t["attrs"]["perm"] == [0, 2, 3, 1]
    assert _producer(m, t["in"][0])["op"] == "MaxPool"
    assert m["inits"][reshape["in"][1]][1:] == ([2], [1, 36])
