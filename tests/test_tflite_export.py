"""Round-trip a tiny int8 conv->relu->pool->fc->softmax graph through bench/tflite_export.

Structure is always checked via flatbuffers reflection. If a TFLite interpreter
(ai-edge-litert or tflite-runtime) is importable, the model is also executed.
"""

import base64
import pathlib
import random
import re
import struct

import pytest

from bench.tflite_export.export import (
    AVERAGE_POOL_2D,
    CONV_2D,
    DEPTHWISE_CONV_2D,
    FULLY_CONNECTED,
    MAX_POOL_2D,
    PAD,
    RESHAPE,
    SOFTMAX,
    TRANSPOSE,
    export_int8,
    inspect,
)

INT32, INT8 = 2, 9   # schema TensorType


def _b64(fmt: str, xs: list[int]) -> str:
    return base64.b64encode(struct.pack(f"<{len(xs)}{fmt}", *xs)).decode()


def _rand_i8(n: int, rng: random.Random) -> list[int]:
    return [rng.randint(-127, 127) for _ in range(n)]


def _act(shape: list[int], scale: float, zp: int) -> dict:
    return {
        "shape": shape,
        "dtype": "int8",
        "layout": "NHWC",
        "quant": {"scale": [scale], "zero_point": [zp], "axis": 0},
    }


def tiny_graph(seed: int = 0, depthwise: bool = False) -> dict:
    """1x8x8x4 -> conv3x3(pad1,relu) -> maxpool2 -> 4x4x4 -> flatten 64 -> fc 10 -> softmax."""
    rng = random.Random(seed)
    cin, cout = 4, 4
    w_scale = [rng.uniform(0.002, 0.01) for _ in range(cout)]
    kshape = [cout, 3, 3, 1 if depthwise else cin]
    g = {
        "inputs": ["x"],
        "outputs": ["y"],
        "values": {
            "x": _act([1, 8, 8, cin], 0.02, -3),
            "w1": {
                "shape": kshape,
                "dtype": "int8",
                "layout": "OHWI",
                "quant": {"scale": w_scale, "zero_point": [0] * cout, "axis": 0},
            },
            "b1": {"shape": [cout], "dtype": "int32"},  # no quant: exporter derives in*w
            "c1": _act([1, 8, 8, cout], 0.05, -128),
            "p1": _act([1, 4, 4, cout], 0.05, -128),
            "f1": _act([1, 64], 0.05, -128),
            # mcugrad matmul weights are [K,N] with per-channel axis 1 (mcugrad/quant/QUANT.md);
            # the exporter transposes them to TFLite's [N,K] / axis 0.
            "w2": {
                "shape": [64, 10],
                "dtype": "int8",
                "quant": {"scale": [0.004], "zero_point": [0], "axis": 1},
            },
            "b2": {
                "shape": [10],
                "dtype": "int32",
                "quant": {"scale": [0.05 * 0.004], "zero_point": [0], "axis": 0},
            },
            "l1": _act([1, 10], 0.1, 0),
            "y": _act([1, 10], 1 / 256, -128),
        },
        "nodes": [
            {
                "op": "conv2d_fused",
                "inputs": ["x", "w1", "b1"],
                "outputs": ["c1"],
                "attrs": {
                    "stride": 1,
                    "pad": 1,
                    "groups": cin if depthwise else 1,
                    "has_relu": True,
                    "has_bias": True,
                },
            },
            {
                "op": "maxpool2d",
                "inputs": ["c1"],
                "outputs": ["p1"],
                "attrs": {"kernel": 2, "stride": 2, "pad": 0},
            },
            {"op": "flatten", "inputs": ["p1"], "outputs": ["f1"], "attrs": {}},
            {
                "op": "matmul_fused",
                "inputs": ["f1", "w2", "b2"],
                "outputs": ["l1"],
                "attrs": {"has_relu": False, "has_bias": True},
            },
            {"op": "softmax", "inputs": ["l1"], "outputs": ["y"], "attrs": {}},
        ],
        "consts": {
            "w1": {
                "dtype": "int8",
                "shape": kshape,
                "data_b64": _b64("b", _rand_i8(9 * kshape[3] * cout, rng)),
            },
            "b1": {
                "dtype": "int32",
                "shape": [cout],
                "data_b64": _b64("i", [rng.randint(-50, 50) for _ in range(cout)]),
            },
            "w2": {"dtype": "int8", "shape": [64, 10], "data_b64": _b64("b", _rand_i8(640, rng))},
            "b2": {
                "dtype": "int32",
                "shape": [10],
                "data_b64": _b64("i", [rng.randint(-50, 50) for _ in range(10)]),
            },
        },
    }
    return g


@pytest.mark.parametrize("depthwise", [False, True])
def test_structure_roundtrip(tmp_path, depthwise):
    path = tmp_path / "tiny.tflite"
    g = tiny_graph(depthwise=depthwise)
    buf = export_int8(g, path)
    assert path.read_bytes() == buf and buf[4:8] == b"TFL3"

    m = inspect(buf)
    conv = DEPTHWISE_CONV_2D if depthwise else CONV_2D
    assert m["version"] == 3
    assert set(m["opcodes"]) == {PAD, conv, MAX_POOL_2D, RESHAPE, FULLY_CONNECTED, SOFTMAX}
    ops = [m["opcodes"][o["opcode_index"]] for o in m["operators"]]
    assert ops == [PAD, conv, MAX_POOL_2D, RESHAPE, FULLY_CONNECTED, SOFTMAX]
    names = [t["name"] for t in m["tensors"]]
    assert names[m["inputs"][0]] == "x" and names[m["outputs"][0]] == "y"
    # buffers[0] is the empty sentinel; every const got its own buffer
    assert m["n_buffers"] == 1 + sum(t["buffer"] != 0 for t in m["tensors"])
    assert all(
        t["buffer"] == 0 for t in m["tensors"] if t["name"] in ("x", "c1", "p1", "f1", "l1", "y")
    )
    w1 = next(t for t in m["tensors"] if t["name"] == "w1")
    assert w1["shape"] == ([1, 3, 3, 4] if depthwise else [4, 3, 3, 4]) and w1["type"] == 9
    padded = next(t for t in m["tensors"] if t["name"] == "x_padded")
    assert padded["shape"] == [1, 10, 10, 4]
    w2 = next(t for t in m["tensors"] if t["name"] == "w2")
    assert w2["shape"] == [10, 64] and w2["quant"]["axis"] == 0   # [K,N] -> [N,K]
    b1 = next(t for t in m["tensors"] if t["name"] == "b1")       # derived: in_scale * w_scale
    w1_scales = tiny_graph(depthwise=depthwise)["values"]["w1"]["quant"]["scale"]
    assert b1["quant"]["scale"] == pytest.approx([0.02 * s for s in w1_scales], rel=1e-6)
    # every const's buffer holds exactly prod(shape) * itemsize bytes
    itemsize = {2: 4, 9: 1}
    for t in m["tensors"]:
        if t["buffer"]:
            n = 1
            for d in t["shape"]:
                n *= d
            assert m["buffer_sizes"][t["buffer"]] == n * itemsize[t["type"]], t["name"]


def _interpreter():
    for mod in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            return __import__(mod, fromlist=["Interpreter"]).Interpreter
        except ImportError:
            pass
    pytest.skip("no TFLite interpreter installed (ai-edge-litert / tflite-runtime)")


@pytest.mark.parametrize("depthwise", [False, True])
def test_interpreter_runs(tmp_path, depthwise):
    Interpreter = _interpreter()
    np = pytest.importorskip("numpy")
    g = tiny_graph(depthwise=depthwise)
    buf = export_int8(g, None)

    it = Interpreter(model_content=buf)
    it.allocate_tensors()
    (inp,), (out,) = it.get_input_details(), it.get_output_details()
    assert inp["dtype"] == np.int8 and list(inp["shape"]) == g["values"]["x"]["shape"]
    assert out["dtype"] == np.int8 and list(out["shape"]) == g["values"]["y"]["shape"]
    assert out["quantization"] == (pytest.approx(1 / 256), -128)

    x = np.random.default_rng(0).integers(-128, 128, size=inp["shape"], dtype=np.int8)
    it.set_tensor(inp["index"], x)
    it.invoke()
    y = it.get_tensor(out["index"])
    assert y.shape == tuple(out["shape"]) and y.dtype == np.int8
    # int8 softmax with scale 1/256, zp -128: probabilities sum to ~1
    assert abs(int((y.astype(np.int32) + 128).sum()) - 256) <= 10


# --- M8: the real exported model -------------------------------------------------------
# bench/export_tflite.py writes these; it takes minutes (calibration), so the test checks the
# committed artefact rather than regenerating it.
MODELS_DIR = pathlib.Path(__file__).resolve().parent.parent / "firmware" / "tflm" / "models"


def _real(name: str) -> dict:
    path = MODELS_DIR / f"{name}.tflite"
    if not path.exists():
        pytest.skip(f"{path} missing -- run `make m8-tflm`")
    return inspect(path.read_bytes())


def _macros(path: pathlib.Path) -> dict[str, str]:
    return dict(re.findall(r"#define\s+(\w+)\s+(\(?-?[\d.]+\)?f?)", path.read_text()))


def test_real_mnist_cnn_structure():
    """firmware/tflm/models/mnist_cnn.tflite matches the graph mcugrad's C backend compiles."""
    m = _real("mnist_cnn")
    assert m["version"] == 3
    ops = [m["opcodes"][o["opcode_index"]] for o in m["operators"]]
    # trace -> optimize gives: transpose NCHW->NHWC, conv/pool x2, transpose back, flatten, fc.
    # Each padded conv/pool becomes an explicit PAD + a VALID op.
    assert ops == [TRANSPOSE, PAD, CONV_2D, MAX_POOL_2D, PAD, CONV_2D, MAX_POOL_2D,
                   TRANSPOSE, RESHAPE, FULLY_CONNECTED]
    assert len(m["tensors"]) == 22
    by = {t["name"]: t for t in m["tensors"]}

    x, y = m["tensors"][m["inputs"][0]], m["tensors"][m["outputs"][0]]
    assert (x["name"], x["shape"], x["type"]) == ("x", [1, 1, 28, 28], INT8)
    assert (y["name"], y["shape"], y["type"]) == ("bias_add", [1, 10], INT8)

    # conv weights stay OHWI per-output-channel; the fc weight is transposed to [N,K]
    assert by["modules.0.weight_bn_t"]["shape"] == [8, 3, 3, 1]
    assert by["modules.4.weight_bn_t"]["shape"] == [16, 3, 3, 8]
    assert by["modules.9.weight.T"]["shape"] == [10, 784]
    for w, c in (("modules.0.weight_bn_t", 8), ("modules.4.weight_bn_t", 16),
                 ("modules.9.weight.T", 10)):
        q = by[w]["quant"]
        assert len(q["scale"]) == c and q["zero_point"] == [0] * c and q["axis"] == 0

    # int32 bias, per channel, scale == input_scale * weight_scale (TFLite's requirement)
    for b, w, a in (("batchnorm_bias", "modules.0.weight_bn_t", "x_nhwc_padded"),
                    ("batchnorm_1_bias", "modules.4.weight_bn_t", "maxpool2d_padded"),
                    ("modules.9.bias", "modules.9.weight.T", "flatten")):
        assert by[b]["type"] == INT32
        want = [by[a]["quant"]["scale"][0] * s for s in by[w]["quant"]["scale"]]
        assert by[b]["quant"]["scale"] == pytest.approx(want, rel=1e-5)

    # activations are per-tensor; PAD/pool/transpose/reshape pass the quant through unchanged
    for name in ("x", "x_nhwc", "x_nhwc_padded", "relu", "maxpool2d", "flatten", "bias_add"):
        assert len(by[name]["quant"]["scale"]) == 1 and by[name]["buffer"] == 0
    for a, b in (("x", "x_nhwc"), ("x_nhwc", "x_nhwc_padded"), ("maxpool2d_1", "flatten")):
        assert by[a]["quant"] == by[b]["quant"]

    # same quant params the C backend baked into firmware/generated/mnist_cnn/model.h
    gen = MODELS_DIR.parent.parent / "generated" / "mnist_cnn" / "model.h"
    if gen.exists():
        mac = _macros(gen)
        assert by["x"]["quant"]["scale"][0] == pytest.approx(float(mac["MODEL_INPUT_SCALE"][:-1]), rel=1e-6)
        assert by["x"]["quant"]["zero_point"][0] == int(mac["MODEL_INPUT_ZP"].strip("()"))
        assert by["bias_add"]["quant"]["scale"][0] == pytest.approx(float(mac["MODEL_OUTPUT_SCALE"][:-1]), rel=1e-6)
        assert by["bias_add"]["quant"]["zero_point"][0] == int(mac["MODEL_OUTPUT_ZP"].strip("()"))

    # buffers: sentinel + one per const, each exactly prod(shape) * itemsize
    assert m["n_buffers"] == 1 + sum(t["buffer"] != 0 for t in m["tensors"])
    assert m["buffer_sizes"][0] == 0
    for t in m["tensors"]:
        if t["buffer"]:
            n = 1
            for d in t["shape"]:
                n *= d
            assert m["buffer_sizes"][t["buffer"]] == n * (4 if t["type"] == INT32 else 1), t["name"]


def test_real_cifar_mobilenet_structure():
    """The depthwise-separable model: DEPTHWISE_CONV_2D with per-channel scales on axis 3."""
    m = _real("cifar_mobilenet")
    codes = set(m["opcodes"])
    assert {CONV_2D, DEPTHWISE_CONV_2D, AVERAGE_POOL_2D, FULLY_CONNECTED} <= codes
    assert TRANSPOSE not in codes   # the model is already NHWC, so no layout transposes
    dw = [o for o in m["operators"] if m["opcodes"][o["opcode_index"]] == DEPTHWISE_CONV_2D]
    assert dw
    for o in dw:
        w = m["tensors"][o["inputs"][1]]
        assert w["shape"][0] == 1 and w["type"] == INT8          # [1,KH,KW,C]
        assert w["quant"]["axis"] == 3                            # per-channel on the last dim
        assert len(w["quant"]["scale"]) == w["shape"][3]
        b = m["tensors"][o["inputs"][2]]
        assert b["type"] == INT32 and len(b["quant"]["scale"]) == w["shape"][3]


def test_fc_weights_are_transposed_not_reshaped():
    """mcugrad matmul weights are [K,N] (axis 1); TFLite FULLY_CONNECTED wants [N,K] (axis 0).

    The shape and the quant axis alone do not catch it: relabelling the tensor without moving
    the bytes leaves every field valid and silently scrambles the logits. Only the buffer does.
    """
    g = tiny_graph()
    src = base64.b64decode(g["consts"]["w2"]["data_b64"])   # [K,N] = [64,10], row-major
    m = inspect(export_int8(g, None), with_buffers=True)
    w2 = next(t for t in m["tensors"] if t["name"] == "w2")
    assert w2["shape"] == [10, 64] and w2["quant"]["axis"] == 0
    want = bytes(src[i * 10 + j] for j in range(10) for i in range(64))
    got = bytes(m["buffers"][w2["buffer"]])
    assert got != src          # a pass-through would be the bug
    assert got == want


def test_depthwise_weights_are_transposed_not_reshaped():
    """mcugrad OHWI depthwise weights are [C,KH,KW,1]; TFLite's are [1,KH,KW,C].

    Reshaping instead of transposing keeps every byte and every shape/quant field valid, so
    only the buffer contents catch it -- and the model then predicts one class for everything.
    """
    c, kh, kw = 4, 3, 3
    vals = list(range(c * kh * kw))                # distinct: w[ch][y][x] == (ch*kh + y)*kw + x
    g = tiny_graph(depthwise=True)
    g["consts"]["w1"]["data_b64"] = _b64("b", vals)

    m = inspect(export_int8(g, None), with_buffers=True)
    w1 = next(t for t in m["tensors"] if t["name"] == "w1")
    assert w1["shape"] == [1, kh, kw, c]
    got = list(m["buffers"][w1["buffer"]])
    want = [(ch * kh + y) * kw + x for y in range(kh) for x in range(kw) for ch in range(c)]
    assert got == want


def _with_explicit_pad(value: int) -> dict:
    """tiny_graph with an explicit IR pad node (asymmetric before/after) in front of the conv."""
    g = tiny_graph()
    g["values"]["xp"] = _act([1, 9, 11, 4], 0.02, -3)
    g["nodes"].insert(0, {"op": "pad", "inputs": ["x"], "outputs": ["xp"],
                          "attrs": {"before": [0, 1, 2, 0], "after": [0, 0, 1, 0], "value": value}})
    g["nodes"][1]["inputs"][0] = "xp"
    return g


def test_explicit_pad_node_uses_before_after():
    m = inspect(export_int8(_with_explicit_pad(-3), None), with_buffers=True)
    t = next(t for t in m["tensors"] if t["name"] == "xp_paddings")
    assert t["shape"] == [4, 2]
    assert list(struct.unpack("<8i", m["buffers"][t["buffer"]])) == [0, 0, 1, 0, 2, 1, 0, 0]


def test_explicit_pad_value_other_than_zero_point_is_rejected():
    with pytest.raises(ValueError, match="PADV2"):
        export_int8(_with_explicit_pad(5), None)
