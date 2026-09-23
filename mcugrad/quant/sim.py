"""Bit-exact int8 graph simulator: runs an int8 IR graph with int8ops kernels (integer-only)."""
from __future__ import annotations

import math
from array import array

from mcugrad.ir.interp import transpose as _transpose_idx
from mcugrad.ir.nodes import Graph, prod

from . import int8ops


def quantize_input(x_f32, scale: float, zp: int) -> array:
    """Host-side: q = clamp(round(x/scale) + zp, -128, 127)."""
    return array("b", [max(-128, min(127, int(math.floor(v / scale + 0.5)) + zp)) for v in x_f32])


def dequantize(q, scale: float, zp: int) -> array:
    return array("f", [(v - zp) * scale for v in q])


def run_int8(graph: Graph, inputs: dict, ops=int8ops) -> dict[str, array]:
    """inputs: {name: (array('b'), shape)} -> {output_name: array('b')}.

    `ops` is int8ops (Python) or int8ops.load_c() (C kernels); both give identical bytes.
    Only integer kernels run; reshape/flatten/transpose are pure data movement.
    """
    env = {k: c.data for k, c in graph.consts.items()}
    env.update({k: v[0] for k, v in inputs.items()})
    for n in graph.nodes:
        a, x, y = n.attrs, n.inputs[0], n.outputs[0]
        xs = graph.values[x].shape
        xd = env[x]
        if n.op in ("conv2d", "conv2d_fused"):
            N, H, W, C = xs
            wn = n.inputs[1]
            O, KH, KW, _ = graph.consts[wn].shape
            env[y] = ops.conv2d_nhwc_s8(
                xd, N, H, W, C, env[wn], O, KH, KW, env[n.inputs[2]],
                *a.get("stride", (1, 1)), *a.get("pad", (0, 0)), a.get("groups", 1),
                a["x_zp"], a["y_zp"], a["out_mult"], a["out_shift"], a["act_min"], a["act_max"])
        elif n.op in ("matmul", "matmul_fused"):
            N, K = xs
            wn = n.inputs[1]
            M = graph.consts[wn].shape[1]
            w_mk, _ = _transpose_idx(env[wn], (K, M), (1, 0))  # kernel takes [M,K]
            env[y] = ops.fc_s8(xd, N, K, array("b", w_mk), M, env[n.inputs[2]],
                               a["x_zp"], a["y_zp"], a["out_mult"], a["out_shift"], a["act_min"], a["act_max"])
        elif n.op == "affine":
            env[y] = ops.affine_s8(xd, prod(xs), xs[-1], env[n.inputs[1]],
                                   a["x_zp"], a["y_zp"], a["out_mult"], a["out_shift"],
                                   a["act_min"], a["act_max"])
        elif n.op in ("maxpool2d", "avgpool2d"):
            N, H, W, C = xs
            kh, kw = a["kernel"]
            fn = ops.maxpool2d_nhwc_s8 if n.op == "maxpool2d" else ops.avgpool2d_nhwc_s8
            env[y] = fn(xd, N, H, W, C, kh, kw, *a.get("stride", (kh, kw)), *a.get("pad", (0, 0)), -128, 127)
        elif n.op == "add":
            x2 = n.inputs[1]
            if tuple(graph.values[x2].shape) != tuple(xs):
                raise NotImplementedError("int8 add requires equal shapes")
            env[y] = ops.add_s8(prod(xs), xd, a["x1_zp"], a["x1_mult"], a["x1_shift"],
                                env[x2], a["x2_zp"], a["x2_mult"], a["x2_shift"],
                                a["y_zp"], a["out_mult"], a["out_shift"], a["act_min"], a["act_max"])
        elif n.op == "softmax":
            if a.get("axis", -1) % len(xs) != len(xs) - 1:
                raise NotImplementedError("int8 softmax only on last axis")
            env[y] = ops.softmax_s8(xd, prod(xs[:-1]), xs[-1], array("i", a["exp_lut"]))
        elif n.op == "pad":
            before, after = a["before"], a["after"]
            if len(xs) != 4 or before[0] or after[0] or before[3] or after[3]:
                raise NotImplementedError("int8 pad is spatial NHWC only")
            N, H, W, C = xs
            env[y] = ops.pad_s8(xd, N, H, W, C, before[1], after[1], before[2], after[2], a["value"])
        elif n.op == "transpose":
            perm = tuple(a["perm"])
            if perm == (0, 2, 3, 1):
                env[y] = ops.transpose_nchw_to_nhwc_s8(xd, *xs)
            else:  # index shuffle only, no arithmetic on values
                env[y] = array("b", _transpose_idx(xd, xs, perm)[0])
        elif n.op in ("reshape", "flatten"):
            env[y] = xd
        else:
            raise NotImplementedError(f"int8 sim: op {n.op!r}")
    return {o: env[o] for o in graph.outputs}
