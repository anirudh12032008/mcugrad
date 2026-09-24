#!/usr/bin/env python3
"""onnx2c baseline: export the same trained int8 graphs as bench/export_tflite.py to ONNX (QDQ).

    ONNX2C=$TMPDIR/onnx2c/build/onnx2c python3 bench/export_onnx.py [--calib 512]

Same pipeline as bench/bench_codegen.py and bench/export_tflite.py (`quantized_graph`):
  load .mcg -> trace -> passes.optimize -> collect_ranges(calib) -> quantize(per_channel=True)
The int8 IR graph is then hand-encoded as an ONNX ModelProto (protobuf wire format, stdlib only;
no onnx package) and, when $ONNX2C (or --onnx2c) names an onnx2c binary, compiled to C.

Why QDQ and not QLinearConv: onnx2c's QLinearConv rejects non-scalar w_scale (per-tensor only;
src/nodes/qlinearconv.h), ConvInteger rejects group != 1 (no depthwise) and MatMulInteger rejects
non-scalar zero points. The graph is per-channel int8 with depthwise convs, so the only form onnx2c
compiles that keeps the SAME int8 weights, int32 biases, scales and zero points is QDQ:

  int8 act --DequantizeLinear--> f32 --Conv/MatMul(+Add)[+Relu] (f32 weights = DequantizeLinear
  of the int8 const, per-channel axis)--> f32 --QuantizeLinear(y_scale, y_zp)--> int8 act

Flash stores int8 weights / int32 biases exactly as mcugrad does; the arithmetic between the Q/DQ
pairs is float32 in onnx2c's C, so logits can differ from mcugrad's fixed-point requant by
rounding (results/notes/onnx2c_baseline.md). Pass-through ops (maxpool, layout transposes,
flatten) run on f32 without a requant, which is exact because maxpool is monotone.

Layout: ONNX Conv is NCHW. Every 4-D value is kept NCHW in the ONNX graph; mcugrad's layout
transposes (NCHW<->NHWC of the same logical tensor) become aliases, and a flatten of an NHWC value
gets an explicit Transpose so the flattened order is mcugrad's. The graph input keeps the exact
byte layout of firmware/generated/<model>/testset.c (a leading int8 Transpose if it is NHWC).

Writes firmware/onnx2c/models/<model>/:
  <model>.onnx      the ModelProto
  onnx2c.c          onnx2c output, verbatim (only with an onnx2c binary)
  model.h, model.c  firmware/common/model_api.h shim: MODEL_* macros + model_run() -> entry()
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import re
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mcugrad  # noqa: E402
from bench.bench_codegen import ROOT  # noqa: E402

OUT = os.path.join(ROOT, "firmware", "onnx2c", "models")
MODELS = (("mnist_cnn", "mnist", "NCHW", "mnist-sgd-s0.mcg"),
          ("cifar_mobilenet", "cifar10", "NHWC", "cifar10-sgd-s0.mcg"))
OPSET, IR_VERSION = 13, 8          # per-axis Quantize/DequantizeLinear need opset >= 13
# onnx.proto TensorProto.DataType / AttributeProto.AttributeType
FLOAT, INT8, INT32, INT64 = 1, 3, 6, 7
A_FLOAT, A_INT, A_INTS = 1, 2, 7
_PACK = {FLOAT: "f", INT8: "b", INT32: "i", INT64: "q"}
_IR_DT = {"i8": INT8, "i32": INT32, "f32": FLOAT}
TO_NHWC, TO_NCHW = (0, 2, 3, 1), (0, 3, 1, 2)


# ---- protobuf wire format (proto2; repeated scalars written unpacked) -----------------------
def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1                 # negative int64 -> two's complement, 10 bytes
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _int(field: int, v: int) -> bytes:
    return _varint(field << 3) + _varint(v)


def _len(field: int, payload: bytes | str) -> bytes:
    if isinstance(payload, str):
        payload = payload.encode()
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _f32(field: int, v: float) -> bytes:
    return _varint(field << 3 | 5) + struct.pack("<f", v)


def tensor_proto(name: str, dt: int, dims: list[int], values: list) -> bytes:
    """TensorProto: dims=1, data_type=2, name=8, raw_data=9 (little-endian)."""
    raw = struct.pack(f"<{len(values)}{_PACK[dt]}", *values)
    return b"".join(_int(1, d) for d in dims) + _int(2, dt) + _len(8, name) + _len(9, raw)


def attr(name: str, v) -> bytes:
    """AttributeProto: name=1, f=2, i=3, ints=8, type=20."""
    if isinstance(v, float):
        return _len(1, name) + _f32(2, v) + _int(20, A_FLOAT)
    if isinstance(v, int):
        return _len(1, name) + _int(3, v) + _int(20, A_INT)
    return _len(1, name) + b"".join(_int(8, i) for i in v) + _int(20, A_INTS)


def value_info(name: str, dt: int, dims: list[int]) -> bytes:
    """ValueInfoProto{name=1, type=2: TypeProto{tensor_type=1: {elem_type=1, shape=2}}}."""
    shape = b"".join(_len(1, _int(1, d)) for d in dims)
    return _len(1, name) + _len(2, _len(1, _int(1, dt) + _len(2, shape)))


# ---- mcugrad int8 IR (Graph.to_json dict) -> ONNX QDQ graph ---------------------------------
def to_onnx(g: dict, name: str = "mcugrad") -> bytes:
    """`g` = json.loads(Graph.to_json()) of a quantize()d graph. Returns ModelProto bytes."""
    vals = {v["name"]: v for v in g["values"]}
    consts = g["consts"]
    nodes: list[bytes] = []
    inits: list[bytes] = []
    fl: dict[str, str] = {}      # mcugrad value -> ONNX f32 tensor (4-D kept NCHW)
    q8: dict[str, str] = {}      # mcugrad value -> ONNX int8 tensor, where one exists
    qp: dict[str, tuple[str, str]] = {}   # mcugrad value -> (scale, zp) initializers
    names: set[str] = set()

    def fresh(base: str) -> str:
        base = re.sub(r"\W", "_", base)
        n, i = base, 0
        while n in names:
            i += 1
            n = f"{base}_{i}"
        names.add(n)
        return n

    def node(op: str, ins: list[str], out_base: str, **attrs) -> str:
        out = fresh(out_base)
        nodes.append(b"".join(_len(1, i) for i in ins) + _len(2, out) + _len(3, fresh(f"n_{out}"))
                     + _len(4, op) + b"".join(_len(5, attr(k, v)) for k, v in attrs.items()))
        return out

    def init(base: str, dt: int, dims: list[int], values: list) -> str:
        n = fresh(base)
        inits.append(tensor_proto(n, dt, dims, values))
        return n

    def unpack(cname: str) -> list:
        c = consts[cname]
        raw = base64.b64decode(c["data"])
        return list(struct.unpack(f"<{len(raw) // struct.calcsize(_PACK[_IR_DT[c['dtype']]])}"
                                  f"{_PACK[_IR_DT[c['dtype']]]}", raw))

    def qparams(v: str) -> tuple[str, str]:
        if v in qp:
            return qp[v]
        qd = vals[v]["quant"]
        if len(qd["scale"]) != 1:
            raise ValueError(f"{v}: activations must be per-tensor")
        qp[v] = (init(f"{v}_scale", FLOAT, [], [qd["scale"][0]]),
                 init(f"{v}_zp", INT8, [], [int(qd["zero_point"][0])]))
        return qp[v]

    def f32(v: str) -> str:
        if v not in fl:
            fl[v] = node("DequantizeLinear", [q8[v], *qparams(v)], f"{v}_f")
        return fl[v]

    def requant(v: str, t: str) -> None:
        q8[v] = node("QuantizeLinear", [t, *qparams(v)], f"{v}_q")

    def is4(v: str) -> bool:
        return len(vals[v]["shape"]) == 4

    def weight(cname: str, perm_axes: str, axis: int) -> str:
        """int8 const -> DequantizeLinear(per-channel) f32 tensor. perm_axes: 'oihw' or 'kn'."""
        c, qd = consts[cname], consts[cname]["quant"]
        data, shape = unpack(cname), c["shape"]
        if perm_axes == "oihw":               # mcugrad OHWI [O,KH,KW,Cg] -> ONNX OIHW
            o, kh, kw, cg = shape
            data = [data[((oo * kh + y) * kw + x) * cg + ci]
                    for oo in range(o) for ci in range(cg) for y in range(kh) for x in range(kw)]
            shape = [o, cg, kh, kw]
        w = init(cname, INT8, shape, data)
        s = init(f"{cname}_scale", FLOAT, [len(qd["scale"])], [float(x) for x in qd["scale"]])
        return node("DequantizeLinear", [w, s], f"{cname}_f", axis=axis)

    def bias(cname: str, x: str, wname: str) -> str:
        """int32 bias, scale x_scale*w_scale_c (as mcugrad's QUANT.md), float32-rounded."""
        xs = vals[x]["quant"]["scale"][0]
        ws = consts[wname]["quant"]["scale"]
        b = init(cname, INT32, [len(ws)], unpack(cname))
        s = init(f"{cname}_scale", FLOAT, [len(ws)], [xs * w for w in ws])
        return node("DequantizeLinear", [b, s], f"{cname}_f", axis=0)

    # graph input: int8, exactly the bytes testset.c holds
    (xin,) = g["inputs"]
    xv = vals[xin]
    in_name = fresh(xin)
    graph_inputs = [value_info(in_name, INT8, xv["shape"])]
    q8[xin] = node("Transpose", [in_name], f"{xin}_nchw", perm=list(TO_NCHW)) \
        if xv["layout"] == "NHWC" else in_name

    for n in g["nodes"]:
        op, a, ins, (out,) = n["op"], n["attrs"], n["inputs"], n["outputs"]
        if op == "transpose":
            lay_in, lay_out, perm = vals[ins[0]]["layout"], vals[out]["layout"], tuple(a["perm"])
            if (lay_in, lay_out, perm) not in (("NCHW", "NHWC", TO_NHWC), ("NHWC", "NCHW", TO_NCHW)):
                raise ValueError(f"{out}: only layout transposes are supported, got {perm}")
            if ins[0] in q8:                  # same logical tensor: alias in the NCHW ONNX graph
                q8[out] = q8[ins[0]]
            if ins[0] in fl:
                fl[out] = fl[ins[0]]
        elif op == "conv2d_fused":
            x, w, b = ins
            if a.get("layout") != "NHWC" or a.get("weight_layout") != "OHWI":
                raise ValueError(f"{out}: expected NHWC/OHWI conv")
            if a["act_max"] != 127 or a["act_min"] != (a["y_zp"] if a["has_relu"] else -128):
                raise ValueError(f"{out}: unexpected activation clamp {a['act_min']}..{a['act_max']}")
            kh, kw = consts[w]["shape"][1:3]
            ph, pw = a["pad"]
            t = node("Conv", [f32(x), weight(w, "oihw", 0), bias(b, x, w)], f"{out}_conv",
                     group=int(a["groups"]), kernel_shape=[kh, kw], pads=[ph, pw, ph, pw],
                     strides=list(a["stride"]), dilations=[1, 1])
            requant(out, node("Relu", [t], f"{out}_relu") if a["has_relu"] else t)
        elif op == "matmul_fused":
            x, w, b = ins
            if a["act_max"] != 127 or a["act_min"] != (a["y_zp"] if a["has_relu"] else -128):
                raise ValueError(f"{out}: unexpected activation clamp")
            t = node("MatMul", [f32(x), weight(w, "kn", 1)], f"{out}_mm")
            t = node("Add", [t, bias(b, x, w)], f"{out}_add")
            requant(out, node("Relu", [t], f"{out}_relu") if a["has_relu"] else t)
        elif op in ("maxpool2d", "avgpool2d"):
            k, s, p = list(a["kernel"]), list(a["stride"]), list(a["pad"])
            if p != [0, 0]:
                raise ValueError(f"{out}: padded pooling not supported")   # none in our graphs
            if op == "maxpool2d":             # monotone: f32 max of dequantised == dequant of max
                fl[out] = node("MaxPool", [f32(ins[0])], out, kernel_shape=k, strides=s)
            else:                             # mcugrad rounds the mean back to int8: requant
                requant(out, node("AveragePool", [f32(ins[0])], out, kernel_shape=k, strides=s))
        elif op in ("flatten", "reshape"):
            x = f32(ins[0])
            if is4(ins[0]) and vals[ins[0]]["layout"] == "NHWC":
                x = node("Transpose", [x], f"{ins[0]}_nhwc", perm=list(TO_NHWC))
            shape = init(f"{out}_shape", INT64, [len(vals[out]["shape"])], vals[out]["shape"])
            fl[out] = node("Reshape", [x, shape], out)
        else:
            raise ValueError(f"op {op!r} has no QDQ lowering here (not in mnist_cnn/cifar_mobilenet)")

    (yout,) = g["outputs"]
    if yout not in q8:
        requant(yout, fl[yout])
    ov = vals[yout]
    if len(ov["shape"]) == 4:
        raise ValueError("4-D graph output not supported")
    y_name = q8[yout]
    graph = (b"".join(_len(1, nd) for nd in nodes) + _len(2, name)
             + b"".join(_len(5, t) for t in inits)
             + b"".join(_len(11, vi) for vi in graph_inputs)
             + _len(12, value_info(y_name, INT8, ov["shape"])))
    opset = _len(1, "") + _int(2, OPSET)
    return (_int(1, IR_VERSION) + _len(2, "mcugrad/bench/export_onnx.py")
            + _len(7, graph) + _len(8, opset))


# ---- onnx2c + firmware shim ------------------------------------------------------------------
_ENTRY = re.compile(r"void\s+entry\s*\(([^)]*)\)")


def _shim(name: str, g: dict, c_src: str, arena: int) -> dict[str, str]:
    (xin,), (yout,) = g["inputs"], g["outputs"]
    vals = {v["name"]: v for v in g["values"]}
    xq, yq = vals[xin]["quant"], vals[yout]["quant"]
    m = _ENTRY.search(c_src)
    if not m:
        raise ValueError("onnx2c output has no entry()")
    # entry(const int8_t tensor_x[1][...], int8_t tensor_y[1][...]): cast our flat buffers to
    # the array-of-arrays parameter types onnx2c declared.
    params = [re.match(r"(?:const\s+)?\w+\s+\w+((?:\[\d+\])+)", p.strip()).group(1)
              for p in m.group(1).split(",")]
    cast = [f"({'const ' if i == 0 else ''}int8_t (*){p[p.index(']') + 1:]})"
            for i, p in enumerate(params)]
    h = (f"/* Generated by bench/export_onnx.py: firmware/common/model_api.h shim over onnx2c. */\n"
         f"#ifndef MODEL_H\n#define MODEL_H\n#include <stdint.h>\n"
         f'#define MODEL_NAME         "{name}"\n'
         f'#define MODEL_QUANT        "int8_qdq"\n'
         f"#define MODEL_INPUT_BYTES  {math.prod(vals[xin]['shape'])}\n"
         f"#define MODEL_OUTPUT_BYTES {math.prod(vals[yout]['shape'])}\n"
         f"/* onnx2c has no single arena: every intermediate tensor is a static union member\n"
         f" * (its 'unionize' pass). This is the sum of those unions' sizes in onnx2c.c, i.e. the\n"
         f" * .bss the intermediates take; it is already inside static_ram_bytes. */\n"
         f"#define MODEL_ARENA_BYTES  {arena}\n"
         f"#define MODEL_INPUT_ZP     ({xq['zero_point'][0]})\n"
         f"#define MODEL_INPUT_SCALE  {xq['scale'][0]!r}f\n"
         f"#define MODEL_OUTPUT_ZP    ({yq['zero_point'][0]})\n"
         f"#define MODEL_OUTPUT_SCALE {yq['scale'][0]!r}f\n"
         f"void model_run(const int8_t *input, int8_t *output);\n#endif /* MODEL_H */\n")
    c = (f"/* Generated by bench/export_onnx.py. One translation unit: onnx2c's C verbatim, then\n"
         f" * model_run() for firmware/common/bench_main.c. */\n"
         f'#include "model.h"\n#include "onnx2c.c"\n\n'
         f"void model_run(const int8_t *input, int8_t *output)\n{{\n"
         f"    entry({cast[0]}input, {cast[1]}output);\n}}\n")
    return {"model.h": h, "model.c": c}


_UNION = re.compile(r"union\s+tensor_union_\d+\s*\{(.*?)\};", re.S)
_MEMBER = re.compile(r"(float|int8_t|uint8_t|int32_t|int64_t)\s+\w+((?:\[\d+\])+)")
_SIZE = {"float": 4, "int8_t": 1, "uint8_t": 1, "int32_t": 4, "int64_t": 8}


def union_bytes(c_src: str) -> int:
    """Sum over onnx2c's tensor unions of the largest member (the unions' sizeof, no padding
    since every member is an array of a naturally aligned scalar)."""
    total = 0
    for body in _UNION.findall(c_src):
        total += max(_SIZE[t] * math.prod(map(int, re.findall(r"\d+", d)))
                     for t, d in _MEMBER.findall(body))
    return total


def build(name: str, dataset: str, layout: str, weights: str, calib: int,
          onnx2c: str | None) -> dict:
    from bench.export_tflite import quantized_graph
    g = json.loads(quantized_graph(dataset, layout, weights, calib).to_json())
    return write(name, g, onnx2c)


def write(name: str, g: dict, onnx2c: str | None) -> dict:
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    blob = to_onnx(g, name)
    path = os.path.join(d, f"{name}.onnx")
    with open(path, "wb") as fh:
        fh.write(blob)
    r = {"model": name, "onnx_bytes": len(blob)}
    if onnx2c:
        c_src = subprocess.run([onnx2c, "-l", "1", path], check=True, capture_output=True,
                               text=True).stdout
        files = {"onnx2c.c": c_src, **_shim(name, g, c_src, union_bytes(c_src))}
        for f, text in files.items():
            with open(os.path.join(d, f), "w") as fh:
                fh.write(text)
        r.update(onnx2c_c_bytes=len(c_src), union_bytes=union_bytes(c_src))
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", type=int, default=512,
                    help="calibration images; must match bench/bench_codegen.py (default: %(default)s)")
    ap.add_argument("--onnx2c", default=os.environ.get("ONNX2C"),
                    help="onnx2c binary; without it only the .onnx files are written")
    a = ap.parse_args()
    for name, ds, lay, w in MODELS:
        mcugrad.seed(0)
        random.seed(0)
        r = build(name, ds, lay, os.path.join(ROOT, "results", "weights", w), a.calib, a.onnx2c)
        print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
