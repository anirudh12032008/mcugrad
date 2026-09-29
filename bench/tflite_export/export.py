"""Write a .tflite flatbuffer from an mcugrad int8 IR JSON graph. No TensorFlow.

Tables are hand-encoded with the `flatbuffers` Builder; slot ids come from
bench/tflite_export/schema.fbs (field order == slot id; a union occupies two
slots, `<name>_type` then `<name>`).

Graph JSON (see mcugrad/ir/nodes.py):
  {"inputs":[...], "outputs":[...],
   "values": {name: {"shape", "dtype", "layout",
                     "quant": {"scale":[...], "zero_point":[...], "axis"}}},
   "nodes":  [{"op", "inputs", "outputs", "attrs"}],
   "consts": {name: {"dtype", "shape", "data_b64"}}}
Activations NHWC int8 per-tensor; conv weights OHWI int8 per-channel; bias int32.
"""

from __future__ import annotations

import base64
import struct
from pathlib import Path

import flatbuffers

# enum TensorType
_DTYPE = {"float32": 0, "int32": 2, "uint8": 3, "int64": 4, "int8": 9}
# enum BuiltinOperator
ADD, AVERAGE_POOL_2D, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED = 0, 1, 3, 4, 9
MAX_POOL_2D, RESHAPE, SOFTMAX, PAD, TRANSPOSE = 17, 22, 25, 34, 39
# union BuiltinOptions member index (1-based; 0 == NONE)
_OPT_CONV, _OPT_DWCONV, _OPT_POOL, _OPT_FC, _OPT_SOFTMAX = 1, 2, 5, 8, 9
_OPT_ADD, _OPT_RESHAPE, _OPT_PAD, _OPT_TRANSPOSE = 11, 17, 22, 26
_PADDING_VALID = 1
_ACT_NONE, _ACT_RELU = 0, 1
# Operator versions that carry int8 kernels (tensorflow/lite/tools/versioning).
_VERSION = {
    CONV_2D: 3,
    DEPTHWISE_CONV_2D: 3,
    FULLY_CONNECTED: 4,
    MAX_POOL_2D: 2,
    AVERAGE_POOL_2D: 2,
    SOFTMAX: 2,
    ADD: 2,
    RESHAPE: 1,
    PAD: 2,
    TRANSPOSE: 2,
}

# ---- generic table encoding ------------------------------------------------
# Each field: (slot, kind, value, default). Offsets ('off') must be created
# before StartObject, which is why callers build children first.
_PREPEND = {
    "i8": flatbuffers.Builder.PrependInt8Slot,
    "u8": flatbuffers.Builder.PrependUint8Slot,
    "bool": flatbuffers.Builder.PrependBoolSlot,
    "i32": flatbuffers.Builder.PrependInt32Slot,
    "u32": flatbuffers.Builder.PrependUint32Slot,
    "f32": flatbuffers.Builder.PrependFloat32Slot,
    "off": flatbuffers.Builder.PrependUOffsetTRelativeSlot,
}


def _table(b: flatbuffers.Builder, nslots: int, fields: list[tuple]) -> int:
    b.StartObject(nslots)
    for slot, kind, val, default in fields:
        _PREPEND[kind](b, slot, val, default)
    return b.EndObject()


def _vec_i32(b: flatbuffers.Builder, xs: list[int]) -> int:
    b.StartVector(4, len(xs), 4)
    for x in reversed(xs):
        b.PrependInt32(x)
    return b.EndVector()


def _vec_i64(b: flatbuffers.Builder, xs: list[int]) -> int:
    b.StartVector(8, len(xs), 8)
    for x in reversed(xs):
        b.PrependInt64(x)
    return b.EndVector()


def _vec_f32(b: flatbuffers.Builder, xs: list[float]) -> int:
    b.StartVector(4, len(xs), 4)
    for x in reversed(xs):
        b.PrependFloat32(x)
    return b.EndVector()


def _vec_off(b: flatbuffers.Builder, offs: list[int]) -> int:
    b.StartVector(4, len(offs), 4)
    for o in reversed(offs):
        b.PrependUOffsetTRelative(o)
    return b.EndVector()


def _vec_bytes16(b: flatbuffers.Builder, data: bytes) -> int:
    """Buffer.data:[ubyte] (force_align: 16)."""
    b.StartVector(1, len(data), 16)
    b.head -= len(data)
    b.Bytes[b.head : b.head + len(data)] = data
    return b.EndVector()


# ---- graph helpers ---------------------------------------------------------
def _pair(v) -> tuple[int, int]:
    return (int(v), int(v)) if isinstance(v, int) else (int(v[0]), int(v[1]))


def _raw(dtype: str, values: list[int]) -> bytes:
    return struct.pack({"int8": "<%db", "int32": "<%di"}[dtype] % len(values), *values)


def export_int8(graph: dict, path: str | Path | None) -> bytes:
    """Serialise `graph` to a TFLite flatbuffer; write it to `path` if given."""
    values, consts = graph["values"], graph.get("consts", {})

    # tensor spec: dict(name, shape, dtype, data: bytes|None, quant: dict|None)
    tensors: list[dict] = []
    index: dict[str, int] = {}
    ops: list[
        tuple[int, list[int], list[int], int, list[tuple]]
    ] = []  # (opcode, ins, outs, opt_union, opt_fields)

    def tensor(name: str) -> int:
        if name in index:
            return index[name]
        v = values.get(name, {})
        c = consts.get(name)
        spec = {
            "name": name,
            "shape": list(c["shape"] if c else v["shape"]),
            "dtype": c["dtype"] if c else v["dtype"],
            "data": base64.b64decode(c["data_b64"]) if c else None,
            "quant": v.get("quant"),
        }
        index[name] = len(tensors)
        tensors.append(spec)
        return index[name]

    def synth(
        name: str, shape: list[int], dtype: str, data: bytes | None, quant: dict | None
    ) -> int:
        while name in index:
            name += "_"
        index[name] = len(tensors)
        tensors.append({"name": name, "shape": shape, "dtype": dtype, "data": data, "quant": quant})
        return index[name]

    def nhwc(name: str) -> int:
        """Tensor index of `name`, which must already be NHWC (conv/pool operands)."""
        if values.get(name, {}).get("layout") not in (None, "NHWC"):
            raise ValueError(f"{name}: layout {values[name]['layout']} not supported, need NHWC")
        return tensor(name)

    def padded(x: str, ph: int, pw: int) -> int:
        """Explicit PAD (pads with zero_point for int8) so the real op can be VALID."""
        xi = nhwc(x)
        if (ph, pw) == (0, 0):
            return xi
        n, h, w, c = tensors[xi]["shape"]
        pads = synth(
            f"{x}_paddings", [4, 2], "int32", _raw("int32", [0, 0, ph, ph, pw, pw, 0, 0]), None
        )
        out = synth(
            f"{x}_padded",
            [n, h + 2 * ph, w + 2 * pw, c],
            tensors[xi]["dtype"],
            None,
            tensors[xi]["quant"],
        )
        ops.append((PAD, [xi, pads], [out], _OPT_PAD, []))
        return out

    def bias_index(node: dict, x: str, w: str) -> int:
        if not node["attrs"].get("has_bias", len(node["inputs"]) > 2):
            return -1
        bi = tensor(node["inputs"][2])
        if tensors[bi]["quant"] is None:  # TFLite requires bias scale == in_scale * w_scale[i]
            s_in = values[x]["quant"]["scale"][0]
            s_w = values[w]["quant"]["scale"]
            tensors[bi]["quant"] = {
                "scale": [s_in * s for s in s_w],
                "zero_point": [0] * len(s_w),
                "axis": 0,
            }
        return bi

    for node in graph["nodes"]:
        op, a, ins, outs = node["op"], node.get("attrs", {}), node["inputs"], node["outputs"]
        act = _ACT_RELU if a.get("has_relu") else _ACT_NONE
        if op == "conv2d_fused":
            x, w = ins[0], ins[1]
            sh, sw = _pair(a.get("stride", 1))
            ph, pw = _pair(a.get("pad", 0))
            groups, cin = int(a.get("groups", 1)), values[x]["shape"][3]
            xi, wi, bi = padded(x, ph, pw), tensor(w), bias_index(node, x, w)
            if groups == 1:  # weights [O,KH,KW,C], per-channel axis 0
                ops.append(
                    (
                        CONV_2D,
                        [xi, wi, bi],
                        [tensor(outs[0])],
                        _OPT_CONV,
                        [
                            (0, "i8", _PADDING_VALID, 0),
                            (1, "i32", sw, 0),
                            (2, "i32", sh, 0),
                            (3, "i8", act, 0),
                            (4, "i32", 1, 1),
                            (5, "i32", 1, 1),
                        ],
                    )
                )
            elif groups == cin:  # depthwise: weights [1,KH,KW,C], per-channel axis 3
                o, kh, kw, c = tensors[wi]["shape"]
                if c != 1 or o != cin:
                    raise ValueError(
                        f"{node}: depthwise weights must be OHWI [C,KH,KW,1], "
                        f"got {tensors[wi]['shape']}"
                    )
                # mcugrad OHWI depthwise weights are [C,KH,KW,1]; TFLite wants [1,KH,KW,C].
                # That is a transpose, not a reshape: the channel index moves from the
                # slowest-varying axis to the fastest.
                d = tensors[wi]["data"]
                if d is not None:
                    tensors[wi]["data"] = bytes(
                        d[(ch * kh + y) * kw + x] for y in range(kh) for x in range(kw)
                        for ch in range(o)
                    )
                tensors[wi]["shape"] = [1, kh, kw, o]
                if tensors[wi]["quant"] is not None:
                    tensors[wi]["quant"] = dict(tensors[wi]["quant"], axis=3)
                ops.append(
                    (
                        DEPTHWISE_CONV_2D,
                        [xi, wi, bi],
                        [tensor(outs[0])],
                        _OPT_DWCONV,
                        [
                            (0, "i8", _PADDING_VALID, 0),
                            (1, "i32", sw, 0),
                            (2, "i32", sh, 0),
                            (3, "i32", 1, 0),
                            (4, "i8", act, 0),
                            (5, "i32", 1, 1),
                            (6, "i32", 1, 1),
                        ],
                    )
                )
            else:
                raise ValueError(f"{node}: grouped conv (groups={groups}) has no TFLite builtin")
        elif op == "matmul_fused":
            x, w = ins[0], ins[1]
            xi, wi = tensor(x), tensor(w)
            # mcugrad keeps matmul weights as [K,N] with per-channel axis 1 (QUANT.md);
            # TFLite FULLY_CONNECTED wants [N,K] with axis 0.
            t = tensors[wi]
            if not t.get("fc_transposed"):
                k, n_out = t["shape"]
                if t["data"] is not None:
                    t["data"] = bytes(t["data"][i * n_out + j] for j in range(n_out) for i in range(k))
                t["shape"] = [n_out, k]
                if t["quant"] is not None:
                    t["quant"] = dict(t["quant"], axis=0)
                t["fc_transposed"] = True
            ops.append(
                (
                    FULLY_CONNECTED,
                    [xi, wi, bias_index(node, x, w)],
                    [tensor(outs[0])],
                    _OPT_FC,
                    [(0, "i8", act, 0)],
                )
            )
        elif op in ("maxpool2d", "avgpool2d"):
            kh, kw = _pair(a.get("kernel", a.get("kernel_size", 2)))
            sh, sw = _pair(a.get("stride", (kh, kw)))
            ph, pw = _pair(a.get("pad", 0))
            ops.append(
                (
                    MAX_POOL_2D if op == "maxpool2d" else AVERAGE_POOL_2D,
                    [padded(ins[0], ph, pw)],
                    [tensor(outs[0])],
                    _OPT_POOL,
                    [
                        (0, "i8", _PADDING_VALID, 0),
                        (1, "i32", sw, 0),
                        (2, "i32", sh, 0),
                        (3, "i32", kw, 0),
                        (4, "i32", kh, 0),
                        (5, "i8", act, 0),
                    ],
                )
            )
        elif op in ("reshape", "flatten"):
            new_shape = list(values[outs[0]]["shape"])
            shp = synth(
                f"{outs[0]}_shape", [len(new_shape)], "int32", _raw("int32", new_shape), None
            )
            ops.append(
                (
                    RESHAPE,
                    [tensor(ins[0]), shp],
                    [tensor(outs[0])],
                    _OPT_RESHAPE,
                    [("new_shape", new_shape)],
                )
            )
        elif op == "softmax":
            ops.append(
                (SOFTMAX, [tensor(ins[0])], [tensor(outs[0])], _OPT_SOFTMAX, [(0, "f32", 1.0, 0.0)])
            )
        elif op == "add":
            ops.append(
                (
                    ADD,
                    [tensor(ins[0]), tensor(ins[1])],
                    [tensor(outs[0])],
                    _OPT_ADD,
                    [(0, "i8", act, 0)],
                )
            )
        elif op == "pad":
            # IR pad: per-axis before/after in the value's layout (NHWC here); TFLite PAD
            # fills with the zero point, so only a pad value equal to it can be exported.
            zp = values[ins[0]]["quant"]["zero_point"][0]
            if a.get("value", zp) != zp:
                raise ValueError(f"{outs[0]}: pad value {a['value']} != zero point {zp} "
                                 "(needs PADV2, not exported)")
            xi, yi = nhwc(ins[0]), tensor(outs[0])
            pads = synth(
                f"{outs[0]}_paddings",
                [4, 2],
                "int32",
                _raw("int32", [int(v) for ba in zip(a["before"], a["after"]) for v in ba]),
                None,
            )
            ops.append((PAD, [xi, pads], [yi], _OPT_PAD, []))
        elif op == "transpose":
            perm = [int(p) for p in a["perm"]]
            pi = synth(f"{outs[0]}_perm", [len(perm)], "int32", _raw("int32", perm), None)
            ops.append((TRANSPOSE, [tensor(ins[0]), pi], [tensor(outs[0])], _OPT_TRANSPOSE, []))
        else:
            raise ValueError(f"unsupported op {op!r}")

    # ---- serialise ----
    b = flatbuffers.Builder(1 << 20)
    buffer_offs = [_table(b, 3, [])]  # buffers[0] must be the empty sentinel
    tensor_offs = []
    for t in tensors:
        buf = 0
        if t["data"] is not None:
            data = _vec_bytes16(b, t["data"])
            buf = len(buffer_offs)
            buffer_offs.append(_table(b, 3, [(0, "off", data, 0)]))
        q = 0
        if t["quant"] is not None:
            scale = _vec_f32(b, [float(s) for s in t["quant"]["scale"]])
            zp = _vec_i64(b, [int(z) for z in t["quant"]["zero_point"]])
            q = _table(
                b,
                7,
                [
                    (2, "off", scale, 0),
                    (3, "off", zp, 0),
                    (6, "i32", int(t["quant"].get("axis") or 0), 0),  # per-tensor: axis None -> dim 0
                ],
            )
        shape, name = _vec_i32(b, t["shape"]), b.CreateString(t["name"])
        tensor_offs.append(
            _table(
                b,
                11,
                [
                    (0, "off", shape, 0),
                    (1, "i8", _DTYPE[t["dtype"]], 0),
                    (2, "u32", buf, 0),
                    (3, "off", name, 0),
                    (4, "off", q, 0),
                    (8, "bool", True, False),
                ],
            )
        )

    opcodes: list[int] = []
    op_offs = []
    for code, ins, outs, union, fields in ops:
        if code not in opcodes:
            opcodes.append(code)
        if union == _OPT_RESHAPE:
            fields = [(0, "off", _vec_i32(b, fields[0][1]), 0)]
        opt = _table(b, max([f[0] for f in fields], default=-1) + 1, fields)
        vin, vout = _vec_i32(b, ins), _vec_i32(b, outs)
        op_offs.append(
            _table(
                b,
                14,
                [
                    (0, "u32", opcodes.index(code), 0),
                    (1, "off", vin, 0),
                    (2, "off", vout, 0),
                    (3, "u8", union, 0),
                    (4, "off", opt, 0),
                ],
            )
        )

    opcode_offs = [
        _table(b, 4, [(0, "i8", c, 0), (2, "i32", _VERSION[c], 1), (3, "i32", c, 0)])
        for c in opcodes
    ]

    sg_tensors, sg_ops = _vec_off(b, tensor_offs), _vec_off(b, op_offs)
    sg_in = _vec_i32(b, [index[n] for n in graph["inputs"]])
    sg_out = _vec_i32(b, [index[n] for n in graph["outputs"]])
    sg_name = b.CreateString("main")
    subgraph = _table(
        b,
        6,
        [
            (0, "off", sg_tensors, 0),
            (1, "off", sg_in, 0),
            (2, "off", sg_out, 0),
            (3, "off", sg_ops, 0),
            (4, "off", sg_name, 0),
        ],
    )
    v_codes, v_subgraphs, v_buffers = (
        _vec_off(b, opcode_offs),
        _vec_off(b, [subgraph]),
        _vec_off(b, buffer_offs),
    )
    desc = b.CreateString("mcugrad int8 export")
    model = _table(
        b,
        10,
        [
            (0, "u32", 3, 0),
            (1, "off", v_codes, 0),
            (2, "off", v_subgraphs, 0),
            (3, "off", desc, 0),
            (4, "off", v_buffers, 0),
        ],
    )
    b.Finish(model, file_identifier=b"TFL3")
    out = bytes(b.Output())
    if path is not None:
        Path(path).write_bytes(out)
    return out


def inspect(buf: bytes, with_buffers: bool = False) -> dict:
    """Read back structure via flatbuffers reflection (no interpreter needed).

    ``with_buffers`` also returns each buffer's raw bytes (only useful on small models).
    """
    from flatbuffers import number_types as N
    from flatbuffers.table import Table

    if buf[4:8] != b"TFL3":
        raise ValueError("missing TFL3 file identifier")
    root = Table(buf, N.UOffsetTFlags.py_type(struct.unpack_from("<I", buf, 0)[0]))

    def field(t: Table, slot: int):
        return t.Offset(4 + 2 * slot)

    def vec_tables(t: Table, slot: int) -> list[Table]:
        o = field(t, slot)
        if not o:
            return []
        n, start = t.VectorLen(o), t.Vector(o)
        return [Table(buf, t.Indirect(start + 4 * i)) for i in range(n)]

    def vec_i32(t: Table, slot: int) -> list[int]:
        return vec_scalar(t, slot, N.Int32Flags, 4)

    def vec_scalar(t: Table, slot: int, flags, width: int) -> list:
        o = field(t, slot)
        if not o:
            return []
        start = t.Vector(o)
        return [t.Get(flags, start + width * i) for i in range(t.VectorLen(o))]

    def scalar(t: Table, slot: int, flags, default=0):
        o = field(t, slot)
        return t.Get(flags, o + t.Pos) if o else default

    def quant(t: Table) -> dict | None:
        o = field(t, 4)
        if not o:
            return None
        q = Table(buf, t.Indirect(o + t.Pos))
        return {
            "scale": vec_scalar(q, 2, N.Float32Flags, 4),
            "zero_point": vec_scalar(q, 3, N.Int64Flags, 8),
            "axis": scalar(q, 6, N.Int32Flags),
        }

    buffers = vec_tables(root, 4)
    buffer_sizes = [b.VectorLen(field(b, 0)) if field(b, 0) else 0 for b in buffers]
    raw = []
    if with_buffers:
        for b in buffers:
            o = field(b, 0)
            start = b.Vector(o) if o else 0
            raw.append(bytes(buf[start : start + (b.VectorLen(o) if o else 0)]))

    sg = vec_tables(root, 2)[0]
    tensors = []
    for t in vec_tables(sg, 0):
        no = field(t, 3)
        tensors.append(
            {
                "name": t.String(no + t.Pos).decode() if no else "",
                "shape": vec_i32(t, 0),
                "type": scalar(t, 1, N.Int8Flags),
                "buffer": scalar(t, 2, N.Uint32Flags),
                "quant": quant(t),
            }
        )
    return {
        "version": scalar(root, 0, N.Uint32Flags),
        "opcodes": [scalar(c, 3, N.Int32Flags) for c in vec_tables(root, 1)],
        "n_buffers": len(buffers),
        "buffer_sizes": buffer_sizes,
        **({"buffers": raw} if with_buffers else {}),
        "inputs": vec_i32(sg, 1),
        "outputs": vec_i32(sg, 2),
        "tensors": tensors,
        "operators": [
            {
                "opcode_index": scalar(o, 0, N.Uint32Flags),
                "inputs": vec_i32(o, 1),
                "outputs": vec_i32(o, 2),
                "options_type": scalar(o, 3, N.Uint8Flags),
            }
            for o in vec_tables(sg, 3)
        ],
    }
