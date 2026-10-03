"""Post-training int8 quantization of an optimized fp32 IR graph. See QUANT.md for the schema."""
from __future__ import annotations

import copy
import math
import struct
from array import array

from mcugrad.ir.nodes import Graph, Node, prod

from .int8ops import INT32_MAX, INT32_MIN, quantize_multiplier, softmax_exp_lut

ADD_LEFT_SHIFT = 20
LUT_BITS = 16
PASSTHROUGH = ("maxpool2d", "avgpool2d", "pad", "transpose", "reshape", "flatten")




class PadValueOutOfRange(ValueError):
    """A pad value its input's int8 grid cannot represent (rejected rather than clamped)."""

def _round(v: float) -> int:
    return int(math.floor(v + 0.5))


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _f32(v: float) -> float:
    """Round a scale to float32, the only precision a .tflite (and MODEL_*_SCALE) can hold.

    TFLM re-derives every requant multiplier at Prepare() time from the float32 scales in the
    flatbuffer. Deriving ours from float64 scales made the emitted C a slightly different model
    (Q31 multiplier off by ~1e-7 relative, flipping results on SRDHM rounding boundaries).
    See results/notes/tflm_mismatch.md.
    """
    return struct.unpack("<f", struct.pack("<f", v))[0]


def act_qparams(lo: float, hi: float) -> tuple[float, int]:
    """Per-tensor asymmetric int8 params: scale=(max-min)/255, zp=round(-128-min/scale)."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = _f32((hi - lo) / 255) or 1.0
    return scale, _clamp(_round(-128 - lo / scale), -128, 127)


def _weight_scales(w, shape, axis: int, per_channel: bool) -> list[float]:
    """Symmetric per-channel scales along `axis`: max|w_c|/127 (0 -> 1.0)."""
    n = shape[axis]
    inner = prod(shape[axis + 1:])
    mx = [0.0] * n
    for i, v in enumerate(w):
        c = (i // inner) % n
        mx[c] = max(mx[c], abs(v))
    if not per_channel:
        mx = [max(mx)] * n
    return [_f32(m / 127) or 1.0 for m in mx]


def quant_weight(w, shape, axis: int, per_channel: bool = True) -> tuple[array, list[float]]:
    scales = _weight_scales(w, shape, axis, per_channel)
    inner, n = prod(shape[axis + 1:]), shape[axis]
    q = array("b", [_clamp(_round(v / scales[(i // inner) % n]), -127, 127) for i, v in enumerate(w)])
    return q, scales


def dequant_weight(q, shape, axis: int, scales) -> array:
    inner, n = prod(shape[axis + 1:]), shape[axis]
    return array("f", [v * scales[(i // inner) % n] for i, v in enumerate(q)])


def _split_padded_avgpool(g: Graph) -> None:
    """avgpool{pad>0} -> pad(0.0) + avgpool{pad=0}, in place.

    fp32 avgpool counts padded zeros (count_include_pad); the int8 kernel divides by the
    in-bounds count (TFLite). An explicit zero pad (0.0 -> the zp, exact) makes int8 compute the
    fp32 function while the int8 avgpool kernel keeps TFLite parity.
    """
    for n in list(g.nodes):
        ph, pw = n.attrs.get("pad", (0, 0)) if n.op == "avgpool2d" else (0, 0)
        if not (ph or pw):
            continue
        x, v = n.inputs[0], g.values[n.inputs[0]]
        hw = (1, 2) if n.attrs.get("layout", "NCHW") == "NHWC" else (2, 3)
        pads = [0] * 4
        pads[hw[0]], pads[hw[1]] = ph, pw
        shape = tuple(s + 2 * p for s, p in zip(v.shape, pads))
        xp = g.fresh(x + "_pad")
        g.add_value(xp, shape, v.dtype, v.layout)
        g.add_node(Node("pad", [x], [xp], {"before": tuple(pads), "after": tuple(pads), "value": 0.0}), before=n)
        n.inputs[0] = xp
        n.attrs["pad"] = (0, 0)


def quantize(graph: Graph, ranges: dict[str, tuple[float, float]], per_channel: bool = True) -> Graph:
    """Deep-copy `graph` (optimized, NHWC, fused) into an int8 graph. `ranges` from collect_ranges."""
    g = copy.deepcopy(graph)
    _split_padded_avgpool(g)
    g.topo_sort()
    q: dict[str, tuple[float, int]] = {}  # activation name -> (scale, zp)

    def set_act(name, scale, zp):
        q[name] = (scale, zp)
        v = g.values[name]
        v.dtype, v.quant = "i8", {"scale": [scale], "zero_point": [zp], "axis": None}

    def act_from_range(name):
        set_act(name, *act_qparams(*ranges[name]))

    def get_act(name):
        if name not in q:
            if name in g.consts:  # const operand of add/mul: quantize from its own data
                c = g.consts[name]
                s, zp = act_qparams(min(c.data), max(c.data))
                c.data = array("b", [_clamp(_round(v / s) + zp, -128, 127) for v in c.data])
                c.dtype, c.quant = "i8", {"scale": [s], "zero_point": [zp], "axis": None}
                set_act(name, s, zp)
            else:
                raise ValueError(f"{name}: no quant params (not in graph inputs / not produced yet)")
        return q[name]

    for name in g.inputs:
        act_from_range(name)

    for n in g.nodes:
        a, x, y = n.attrs, n.inputs[0], n.outputs[0]
        if n.op in ("conv2d", "conv2d_fused", "matmul", "matmul_fused"):
            # A bare `conv2d`/`matmul` (fusion off) is quantized exactly like its fused form:
            # zero int32 bias, act_min/act_max = -128/127 (no `has_relu`), same kernel.
            xs, xzp = get_act(x)
            act_from_range(y)
            ys, yzp = q[y]
            wn = n.inputs[1]
            w = g.consts[wn]
            axis = 0 if n.op.startswith("conv2d") else 1
            if n.op.startswith("conv2d") and a.get("weight_layout", "OIHW") != "OHWI":
                raise ValueError("conv weights must be OHWI (run the layout pass first)")
            w.data, wscale = quant_weight(w.data, w.shape, axis, per_channel)
            w.dtype = "i8"
            w.quant = {"scale": wscale, "zero_point": [0] * len(wscale), "axis": axis}
            g.values[wn].dtype = "i8"
            g.values[wn].quant = w.quant
            C = len(wscale)
            bscale = [xs * s for s in wscale]
            if a.get("has_bias"):
                bn = n.inputs[2]
                b = g.consts[bn]
                bdata = b.data
            else:
                bn = g.fresh(y + "_bias")
                b = g.add_const(bn, array("f", [0.0] * C), (C,))
                bdata = b.data
                n.inputs = n.inputs[:2] + [bn]
                a["has_bias"] = True
            b.data = array("i", [_clamp(_round(v / s), INT32_MIN, INT32_MAX) for v, s in zip(bdata, bscale)])
            b.dtype = "i32"
            b.quant = {"scale": bscale, "zero_point": [0] * C, "axis": 0}
            g.values[bn].dtype, g.values[bn].quant = "i32", b.quant
            ms = [quantize_multiplier(s / ys) for s in bscale]
            a.update(x_zp=xzp, y_zp=yzp, out_mult=[m for m, _ in ms], out_shift=[s for _, s in ms],
                     act_min=yzp if a.get("has_relu") else -128, act_max=127)
        elif n.op in ("bias_add", "relu"):
            # Fusion off: both become one per-channel `affine` op on the last axis
            # y = clamp(requant(x - x_zp, mult_c, shift_c) + bias_q_c + y_zp, act_min, act_max).
            xs, xzp = get_act(x)
            act_from_range(y)
            ys, yzp = q[y]
            shape = g.values[y].shape
            if n.op == "bias_add" and a.get("axis", 1) % len(shape) != len(shape) - 1:
                raise NotImplementedError(f"{y}: int8 bias_add only on the channel (last) axis")
            C = shape[-1]
            if n.op == "bias_add":
                bn = n.inputs[1]
                b = g.consts[bn]
                bq = [_clamp(_round(v / ys), INT32_MIN, INT32_MAX) for v in b.data]
                amin = -128
            else:  # relu: zero bias const (the kernel always takes one), clamp at the zero point
                bn = g.fresh(y + "_bias")
                b = g.add_const(bn, array("f", [0.0] * C), (C,))
                bq = [0] * C
                n.inputs = [x, bn]
                amin = yzp
            b.data = array("i", bq)
            b.dtype = "i32"
            b.quant = {"scale": [ys] * C, "zero_point": [0] * C, "axis": 0}
            g.values[bn].dtype, g.values[bn].quant = "i32", b.quant
            mult, shift = quantize_multiplier(xs / ys)
            n.op = "affine"
            a.update(x_zp=xzp, y_zp=yzp, out_mult=[mult] * C, out_shift=[shift] * C,
                     act_min=amin, act_max=127)
        elif n.op == "add":
            (s1, z1), (s2, z2) = get_act(x), get_act(n.inputs[1])
            act_from_range(y)
            ys, yzp = q[y]
            twice_max = 2 * max(s1, s2)
            m1, m2 = quantize_multiplier(s1 / twice_max), quantize_multiplier(s2 / twice_max)
            mo = quantize_multiplier(twice_max / ((1 << ADD_LEFT_SHIFT) * ys))
            a.update(x1_zp=z1, x2_zp=z2, y_zp=yzp, left_shift=ADD_LEFT_SHIFT,
                     x1_mult=m1[0], x1_shift=m1[1], x2_mult=m2[0], x2_shift=m2[1],
                     out_mult=mo[0], out_shift=mo[1],
                     act_min=yzp if a.get("has_relu") else -128, act_max=127)
        elif n.op == "softmax":
            xs, xzp = get_act(x)
            a.update(x_zp=xzp, exp_lut=list(softmax_exp_lut(xs, LUT_BITS)), lut_bits=LUT_BITS)
            set_act(y, 1 / 256, -128)
        elif n.op in PASSTHROUGH:
            s, zp = get_act(x)
            set_act(y, s, zp)
            if n.op == "pad":  # the fp32 pad value on the input's grid (0.0 -> zp)
                v = a.get("value", 0.0)
                qv = _round(v / s) + zp
                if not -128 <= qv <= 127:
                    raise PadValueOutOfRange(
                        f"{y}: pad value {v} is outside its input's int8 range "
                        f"[{(-128 - zp) * s:.4g}, {(127 - zp) * s:.4g}]; pad shares its input's "
                        "quantization, so the value would be clamped")
                a["value"] = qv
        else:
            raise NotImplementedError(f"int8 quantization of op {n.op!r}")
    return g


def layer_sensitivity(graph: Graph, ranges, eval_fn, per_channel: bool = True) -> dict[str, float]:
    """For each fused conv/matmul node, round ONLY its weights through int8 (w -> dequant(quant(w)))
    in an otherwise fp32 graph and return {node_output_name: eval_fn(graph_fp32)}."""
    out = {}
    for i, n in enumerate(graph.nodes):
        if n.op not in ("conv2d_fused", "matmul_fused"):
            continue
        g = copy.deepcopy(graph)
        w = g.consts[g.nodes[i].inputs[1]]
        axis = 0 if n.op == "conv2d_fused" else 1
        qw, sc = quant_weight(w.data, w.shape, axis, per_channel)
        w.data = dequant_weight(qw, w.shape, axis, sc)
        out[n.outputs[0]] = eval_fn(g)
    return out
