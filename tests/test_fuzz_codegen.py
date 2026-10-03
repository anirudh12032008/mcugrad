"""Differential fuzzing of the whole compiler: random small CNNs, emitted C (cc -Werror) vs the
bit-exact int8 simulator (bench/fuzz_codegen.py; results/notes/fuzz_codegen.md).

The seeded sweep is the fast `make test` slice of `make fuzz`; the regression tests are the
minimised reproducers of the bugs the fuzzer found, each run through the same differential check.
RANDOM WEIGHTS, RANDOM DATA: this tests the compiler, never accuracy.
"""
from __future__ import annotations

import importlib
import sys
from collections import Counter
from pathlib import Path

import pytest

from mcugrad import nn
from mcugrad.ir import interp
from mcugrad.ir.passes import optimize
from mcugrad.ir.trace import trace
from mcugrad.quant import collect_ranges, quantize
from mcugrad.quant.quantize import PadValueOutOfRange
from mcugrad.tensor import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
fz = importlib.import_module("fuzz_codegen")

CFG = {"batch": 1, "fuse": True, "per_channel": True, "calib": 3, "in_scale": 1.0, "in_shift": 0.0}


def _ok(row):
    if row["stage"] == "rejected":  # out-of-range pad value: refused by design, not a mismatch
        assert row["error"].startswith("PadValueOutOfRange"), row["error"]
        return
    assert row["stage"] == "ok", (row["stage"], row["error"])
    assert row["compile_ok"] == 1 and row["n_inputs"] == 8
    assert row["n_mismatched_logits"] == 0 and row["n_logits"] > 0


@pytest.mark.parametrize("seed", range(30))
def test_random_model_c_matches_sim(seed, tmp_path):
    _ok(fz.run_case(seed, workdir=str(tmp_path)))


def test_generator_is_deterministic():
    a, b = fz.generate(7), fz.generate(7)
    assert a[1:] == b[1:]
    assert [p.data for p in a[0].parameters()] == [p.data for p in b[0].parameters()]


def _case(layers, shape, layout, **cfg):
    return nn.Sequential(*layers), shape, layout, {**CFG, "layout": layout, **cfg}, Counter()


# ---------------------------------------------------------------- minimised fuzz findings
def test_regression_matmul_bias_axis_when_batch_equals_features(tmp_path):
    """trace picked bias_add axis 0 for an [N, M] matmul with N == M (fuzz seed 11): the IR added
    the bias along the batch, and quantize then rejected it as a non-channel bias_add."""
    model = nn.Sequential(nn.Linear(3, 2))
    g = trace(model, Tensor.randn((2, 3)))
    assert [n.attrs.get("axis") for n in g.nodes if n.op == "bias_add"] == [1]
    _ok(fz.run_case(0, workdir=str(tmp_path), case=_case(
        [nn.Conv2d(2, 3, 1, layout="NHWC"), nn.Flatten(), nn.Linear(3 * 3 * 3, 2)],
        (2, 3, 3, 2), "NHWC", batch=2)))


def test_regression_single_channel_conv_bias(tmp_path):
    """A 1-channel conv bias was traced as a broadcasting `add`, not `bias_add` (fuzz seeds
    21, 24): fold_bn could not fold the following BN and emit rejected the broadcast add."""
    case = _case([nn.Conv2d(3, 1, 3, padding=1), fz._bn(__import__("random").Random(0), 1),
                  nn.Flatten(), nn.Linear(16, 4)], (1, 3, 4, 4), "NCHW")
    g = optimize(trace(case[0], Tensor.randn((1, 3, 4, 4))))
    assert "batchnorm" not in [n.op for n in g.nodes] and "add" not in [n.op for n in g.nodes]
    _ok(fz.run_case(0, workdir=str(tmp_path), case=case))


def test_regression_user_transpose_to_nhwc(tmp_path):
    """An NCHW input switched to NHWC by an explicit transpose got a second NCHW->NHWC transpose
    from the layout pass (fuzz seeds 39, 86): wrong shapes, a 0-width conv, a crash in calibrate."""
    _ok(fz.run_case(0, workdir=str(tmp_path), case=_case(
        [fz.Fn(lambda x: x.transpose((0, 2, 3, 1), "NHWC")),
         fz.Fn(lambda x: x.pad([(0, 0), (1, 0), (0, 2), (0, 0)])),
         nn.Conv2d(2, 3, 3, layout="NHWC"), nn.Flatten(), nn.Linear(4 * 4 * 3, 5)],
        (1, 2, 5, 4), "NCHW")))


def test_regression_nhwc_4d_reshape(tmp_path):
    """infer_shapes dropped the layout of a 4-D reshape, so the layout pass treated an NHWC
    reshape output as NCHW and re-transposed it before the next pad (fuzz seeds 0, 30)."""
    _ok(fz.run_case(0, workdir=str(tmp_path), case=_case(
        [nn.Conv2d(2, 2, 1, layout="NHWC"),
         fz.Fn(lambda x: x.reshape(1, 6, 1, 2)),
         fz.Fn(lambda x: x.pad([(0, 0), (1, 1), (0, 2), (0, 0)])),
         nn.Conv2d(2, 3, 3, layout="NHWC"), nn.Flatten(), nn.Linear(3 * 6 * 1, 4)],
        (1, 2, 3, 2), "NHWC")))


def test_regression_no_general_conv_compiles(tmp_path):
    """A model without mg_conv2d_nhwc_s8 (here 1x1 conv + depthwise + fc) failed cc -Werror:
    clang flags the then-unused `static inline mg_sum_s8` (fuzz seeds 4, 5, 8, ...)."""
    _ok(fz.run_case(0, workdir=str(tmp_path), case=_case(
        [nn.Conv2d(2, 4, 1, layout="NHWC"), nn.ReLU(),
         nn.Conv2d(4, 4, 3, padding=1, groups=4, layout="NHWC"),
         nn.Flatten(), nn.Linear(4 * 4 * 4, 3)], (1, 4, 4, 2), "NHWC")))


def test_regression_pad_value_is_quantized():
    """quantize replaced every pad value by the zero point, i.e. padded with 0.0 whatever the
    model said (found by the fp32 check: seeds with a non-zero pad value, 7 vs 1.6 LSB median)."""
    model = nn.Sequential(fz.Fn(lambda x: x.pad([(0, 0), (1, 1), (1, 1), (0, 0)], 0.5)),
                          nn.Conv2d(2, 2, 1, layout="NHWC"))
    shape = (1, 3, 3, 2)
    g = optimize(trace(model, Tensor.randn(shape, layout="NHWC")))
    xs = [Tensor.rand(shape, -2.0, 2.0).data for _ in range(3)]
    gq = quantize(g, collect_ranges(g, [{g.inputs[0]: (x, shape)} for x in xs]))
    (pad,) = [n for n in gq.nodes if n.op == "pad"]
    q = gq.values[pad.inputs[0]].quant
    s, zp = q["scale"][0], q["zero_point"][0]
    assert abs((pad.attrs["value"] - zp) * s - 0.5) <= s / 2


def test_regression_avgpool_padding_matches_fp32():
    """int8 avgpool divided by the in-bounds count (TFLite), fp32 by kh*kw (count_include_pad):
    median 36.7 LSB on the fuzz cases with padded avgpool. quantize now lowers it to pad + avgpool."""
    model = nn.Sequential(nn.Conv2d(1, 1, 1, layout="NHWC"), nn.AvgPool2d(3, 1, 1))
    shape = (1, 4, 4, 1)
    g = optimize(trace(model, Tensor.randn(shape, layout="NHWC")))
    x = Tensor.rand(shape, 0.5, 1.0).data
    gq = quantize(g, collect_ranges(g, [{g.inputs[0]: (x, shape)}]))
    from mcugrad.quant import quantize_input, run_int8
    from mcugrad.quant.sim import dequantize
    qi, qo = gq.values[gq.inputs[0]].quant, gq.values[gq.outputs[0]].quant
    xq = quantize_input(x, qi["scale"][0], qi["zero_point"][0])
    y8 = dequantize(run_int8(gq, {gq.inputs[0]: (xq, shape)})[gq.outputs[0]], qo["scale"][0], qo["zero_point"][0])
    yf = interp.run(g, {g.inputs[0]: (dequantize(xq, qi["scale"][0], qi["zero_point"][0]), shape)})[g.outputs[0]][0]
    assert max(abs(a - b) for a, b in zip(y8, yf)) <= 2 * qo["scale"][0]  # corners are off by ~1/3


def test_regression_padded_avgpool_lowered_to_pad(tmp_path):
    """quantize rewrites avgpool{pad} as pad(0.0 -> zp) + avgpool{pad=0}; C still matches the sim
    (non-square kernel and padding, NCHW-authored, stride != kernel)."""
    case = _case([nn.Conv2d(2, 3, 1), nn.AvgPool2d((3, 2), (2, 1), (1, 1)),
                  nn.Flatten(), nn.Linear(3 * 3 * 6, 4)], (1, 2, 5, 5), "NCHW")
    g = optimize(trace(case[0], Tensor.randn((1, 2, 5, 5))))
    x = Tensor.rand((1, 2, 5, 5), -1.0, 1.0).data
    gq = quantize(g, collect_ranges(g, [{g.inputs[0]: (x, (1, 2, 5, 5))}]))
    (pool,) = [n for n in gq.nodes if n.op == "avgpool2d"]
    (pad,) = [n for n in gq.nodes if n.op == "pad"]
    assert tuple(pool.attrs["pad"]) == (0, 0) and pool.inputs == pad.outputs
    assert (pad.attrs["before"], pad.attrs["after"]) == ((0, 1, 1, 0), (0, 1, 1, 0))
    assert pad.attrs["value"] == gq.values[pad.inputs[0]].quant["zero_point"][0]
    assert all(n.op != "pad" for n in g.nodes)  # the fp32 graph is left alone
    _ok(fz.run_case(0, workdir=str(tmp_path), case=case))


def test_pad_value_outside_input_range_is_rejected():
    """A pad value the input's int8 grid cannot hold used to be clamped silently."""
    model = nn.Sequential(nn.ReLU(), fz.Fn(lambda x: x.pad([(0, 0), (1, 1), (1, 1), (0, 0)], -0.5)),
                          nn.Conv2d(2, 2, 1, layout="NHWC"))
    shape = (1, 3, 3, 2)
    g = optimize(trace(model, Tensor.randn(shape, layout="NHWC")))
    xs = [Tensor.rand(shape, -2.0, 2.0).data for _ in range(3)]
    with pytest.raises(PadValueOutOfRange, match="outside its input's int8 range"):
        quantize(g, collect_ranges(g, [{g.inputs[0]: (x, shape)} for x in xs]))
