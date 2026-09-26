"""Requant multipliers at the edges of the representable range, against TFLite's double-rounding path.

TFLite (built without TFLITE_SINGLE_ROUNDING, as TFLM here is) has no `shift > 30` clamp in
QuantizeMultiplier, flushes `shift < -31` to (0, 0), and computes
    MultiplyByQuantizedMultiplier(x, m, s) =
        RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x * (1 << max(s, 0)), m), max(-s, 0))
with the int32 product wrapping mod 2^32. mg_requant's precondition is -31 <= shift <= 31 (a C
shift >= 32 on int32 is UB), so a shift > 31 (real multiplier >= 2^31) is rejected by the simulator
(int8ops.check_shift) and at emit time. Inside that range: numpy reference == Python sim == the
requant in an emitted model.c built with host cc, and a whole emitted conv layer == sim.
"""
import ctypes
import random
from array import array

import numpy as np
import pytest

from mcugrad.codegen import emit
from mcugrad.codegen.hosttest import compile_and_load, run_c
from mcugrad.ir.nodes import Graph, Node
from mcugrad.quant import int8ops

I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1

# reals whose shift used to be clamped (>= 2^30 -> shift > 30), and tiny ones around the flush
BIG = [2.0**30, 1.5 * 2**30, 2.0**31 - 1, 2.0**31, 1.3 * 2**31, 2.0**32, 3.7 * 2**35, 2.0**40, 2.0**62, 1e300]
TINY = [2.0**-30, 1.7 * 2**-31, 2.0**-31, 2.0**-32, 1.9 * 2**-33, 2.0**-40]


def mbqm_ref(acc: np.ndarray, mult: int, shift: int) -> np.ndarray:
    """numpy transcription of TFLite's double-rounding MultiplyByQuantizedMultiplier (gemmlowp)."""
    ls, rs = max(shift, 0), max(-shift, 0)
    assert ls <= 31 and rs <= 31  # 1 << left_shift in int32; RoundingDivideByPOT's precondition
    a = (acc.astype(np.int64).astype(np.uint64) << np.uint64(ls)) & np.uint64(0xFFFFFFFF)
    a = a.astype(np.uint32).view(np.int32).astype(np.int64)  # x * (1 << ls), wrapped to int32
    ab = a * np.int64(mult)
    v = ab + np.where(ab >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    hi = np.sign(v) * (np.abs(v) // np.int64(1 << 31))  # truncating division
    hi = np.where((a == I32_MIN) & (mult == I32_MIN), I32_MAX, hi)
    mask = np.int64((1 << rs) - 1)
    rem, thr = hi & mask, (mask >> 1) + (hi < 0)
    return (hi >> rs) + (rem > thr)


def test_quantize_multiplier_matches_tflite_outside_clamp_range():
    for real in BIG:  # no shift > 30 clamp (TFLite applies one only under TFLITE_SINGLE_ROUNDING)
        m, s = int8ops.quantize_multiplier(real)
        _, e = np.frexp(real)
        assert s == e and s > 30 and (1 << 30) <= m <= I32_MAX, (real, m, s)
    for real in TINY:  # shift < -31 flushes to (0, 0), so the right shift never exceeds 31
        m, s = int8ops.quantize_multiplier(real)
        _, e = np.frexp(real)
        assert (m, s) == ((0, 0) if e < -31 else (m, e)), (real, m, s)
        assert s >= -31


def _mults():
    """Every (mult, shift) from BIG + TINY that mg_requant accepts, plus edge shifts 29..31, -30, -31."""
    rng = random.Random(7)
    ms = [ms for ms in map(int8ops.quantize_multiplier, BIG + TINY) if ms[1] <= 31]
    ms += [(m, s) for s in (29, 30, 31, -30, -31) for m in (1 << 30, I32_MAX, rng.randint(1 << 30, I32_MAX))]
    assert {31, -31} <= {s for _, s in ms}
    return ms


def _conv_graph(ms):
    """x (1, 3, 3, C) NHWC int8 -> 3x3 pad-1 conv2d_fused, per-channel (mult, shift) = ms.
    (A conv, not an fc: an fc-only model.c leaves the conv helpers unused under -Werror.)"""
    rng = random.Random(11)
    H, W, C, O = 3, 3, 2, len(ms)
    g = Graph(inputs=["x"])
    for name, shape, zp in (("x", (1, H, W, C), -3), ("y", (1, H, W, O), 5)):
        v = g.add_value(name, shape, "i8", "NHWC")
        v.quant = {"scale": [0.05], "zero_point": [zp], "axis": None}
    g.add_const("w", [rng.randint(-127, 127) for _ in range(O * 9 * C)], (O, 3, 3, C), "i8")
    g.add_const("b", [rng.randint(-2000, 2000) for _ in range(O)], (O,), "i32")
    g.nodes.append(Node("conv2d_fused", ["x", "w", "b"], ["y"], {
        "stride": (1, 1), "pad": (1, 1), "groups": 1, "layout": "NHWC", "weight_layout": "OHWI",
        "has_bias": True, "has_relu": False, "x_zp": -3, "y_zp": 5, "act_min": -128, "act_max": 127,
        "out_mult": [m for m, _ in ms], "out_shift": [s for _, s in ms]}))
    g.outputs = ["y"]
    g.validate()
    return g


def test_requant_sim_equals_emitted_c_equals_numpy(tmp_path):
    files = emit(_conv_graph([(1 << 30, 0), (1 << 30, 0)]))
    files["model.c"] += ("\nint32_t t_requant(int32_t a, int32_t m, int s);\n"
                         "int32_t t_requant(int32_t a, int32_t m, int s) { return mg_requant(a, m, s); }\n")
    lib = compile_and_load(files, str(tmp_path))  # cc -std=c99 -Wall -Wextra -pedantic -Werror
    lib.t_requant.restype = ctypes.c_int32
    lib.t_requant.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int]
    rng = random.Random(3)
    accs = [I32_MIN, I32_MIN + 1, -(1 << 30), -3, -2, -1, 0, 1, 2, 3, 1 << 30, I32_MAX]
    accs += [rng.randint(I32_MIN, I32_MAX) for _ in range(300)]
    accs += [rng.randint(-5000, 5000) for _ in range(100)]
    acc_np = np.array(accs, dtype=np.int64)
    for mult, shift in _mults():
        want = mbqm_ref(acc_np, mult, shift).tolist()
        assert [int8ops.requant(a, mult, shift) for a in accs] == want, (mult, shift)
        assert [lib.t_requant(a, mult, shift) for a in accs] == want, (mult, shift)


def test_emitted_conv_with_edge_shifts_matches_sim(tmp_path):
    ms = _mults()
    g = _conv_graph(ms)
    lib = compile_and_load(emit(g), str(tmp_path))
    rng = random.Random(5)
    for _ in range(50):
        x = array("b", [rng.randint(-128, 127) for _ in range(3 * 3 * 2)])
        ref = int8ops.conv2d_nhwc_s8(x, 1, 3, 3, 2, g.consts["w"].data, len(ms), 3, 3, g.consts["b"].data,
                                     1, 1, 1, 1, 1, -3, 5, [m for m, _ in ms], [s for _, s in ms],
                                     -128, 127)
        assert run_c(lib, x) == ref


@pytest.mark.parametrize("real", [2.0**31, 2.0**40, 1e300])
def test_left_shift_over_31_is_rejected_at_emit_and_in_sim(real):
    m, s = int8ops.quantize_multiplier(real)
    assert s >= 32
    with pytest.raises(ValueError, match="out_shift"):
        emit(_conv_graph([(1 << 30, -5), (m, s)]))
    with pytest.raises(ValueError, match="outside"):
        int8ops.requant(1, m, s)
    with pytest.raises(ValueError, match="outside"):
        int8ops.requant(1, 1 << 30, -32)
