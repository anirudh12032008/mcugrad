"""Round-trip a tiny int8 conv->relu->pool->fc->softmax graph through bench/tflite_export.

Structure is always checked via flatbuffers reflection. If a TFLite interpreter
(ai-edge-litert or tflite-runtime) is importable, the model is also executed.
"""

import base64
import random
import struct

import pytest

from bench.tflite_export.export import (
    CONV_2D,
    DEPTHWISE_CONV_2D,
    FULLY_CONNECTED,
    MAX_POOL_2D,
    PAD,
    RESHAPE,
    SOFTMAX,
    export_int8,
    inspect,
)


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
            "w2": {
                "shape": [10, 64],
                "dtype": "int8",
                "quant": {"scale": [0.004], "zero_point": [0], "axis": 0},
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
            "w2": {"dtype": "int8", "shape": [10, 64], "data_b64": _b64("b", _rand_i8(640, rng))},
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
    buf = export_int8(tiny_graph(depthwise=depthwise), path)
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
