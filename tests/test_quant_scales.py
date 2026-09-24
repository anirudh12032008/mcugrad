"""Quantization scales are float32-exact, so model.c and model.tflite are the same model.

Regression for results/notes/tflm_mismatch.md: multipliers derived from float64 scales differed
from TFLM's (re-derived from the flatbuffer's float32 scales) by ~1e-7 relative, flipping 13 of
10 000 cifar_mobilenet logits by +-1.
"""
import random
import struct
from array import array

import pytest

import mcugrad
from mcugrad import models
from mcugrad.ir.nodes import prod
from mcugrad.ir.passes import optimize
from mcugrad.ir.trace import trace
from mcugrad.quant import collect_ranges, quantize
from mcugrad.quant.int8ops import quantize_multiplier
from mcugrad.tensor import Tensor

CASES = [("mnist_cnn", "NCHW", (1, 1, 28, 28)), ("cifar_mobilenet", "NHWC", (1, 32, 32, 3))]


def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def _quantized(name: str, layout: str, shape: tuple[int, ...]):
    mcugrad.seed(0)
    rng = random.Random(0)
    m = getattr(models, name)(layout=layout)
    m.eval()
    n = prod(shape)
    g = optimize(trace(m, Tensor(array("f", [rng.uniform(-1, 1) for _ in range(n)]), shape, layout=layout)))
    batches = [{g.inputs[0]: (array("f", [rng.uniform(-2, 2) for _ in range(n)]), shape)} for _ in range(3)]
    return quantize(g, collect_ranges(g, batches, 3), per_channel=True)


@pytest.fixture(scope="module", params=CASES, ids=[c[0] for c in CASES])
def gq(request):
    return _quantized(*request.param)


def test_every_int8_scale_is_float32_exact(gq):
    """Activations and weights: what the .tflite stores. (int32 bias scales are the float64
    product x_scale*w_scale_c; TFLM never computes with the stored bias scale.)"""
    seen = 0
    for holder in (gq.values, gq.consts):
        for name, v in holder.items():
            if getattr(v, "quant", None) and v.dtype == "i8":
                for s in v.quant["scale"]:
                    assert _f32(s) == s, (name, s)
                    seen += 1
    assert seen > 0


def test_requant_multipliers_reproducible_from_float32_scales(gq):
    """What TFLM does at Prepare(): recompute (mult, shift) from the stored float32 scales."""
    checked = 0
    for n in gq.nodes:
        if n.op not in ("conv2d_fused", "matmul_fused"):
            continue
        xs = _f32(gq.values[n.inputs[0]].quant["scale"][0])
        ys = _f32(gq.values[n.outputs[0]].quant["scale"][0])
        for c, ws in enumerate(gq.consts[n.inputs[1]].quant["scale"]):
            mult, shift = quantize_multiplier(xs * _f32(ws) / ys)
            assert (mult, shift) == (n.attrs["out_mult"][c], n.attrs["out_shift"][c]), (n.outputs[0], c)
            checked += 1
    assert checked > 0


def test_scale_rounding_bench_changes_only_multipliers():
    """bench/bench_scale_rounding.py's premise: float64 vs float32 scales give the same int8
    weights/biases/zero points and differ only in requant multipliers."""
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "bench" / "bench_scale_rounding.py"
    spec = importlib.util.spec_from_file_location("bench_scale_rounding", p)
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    mcugrad.seed(0)
    rng = random.Random(0)
    m = models.mnist_cnn(layout="NCHW")
    m.eval()
    shape = (1, 1, 28, 28)
    n = prod(shape)
    g = optimize(trace(m, Tensor(array("f", [rng.uniform(-1, 1) for _ in range(n)]), shape, layout="NCHW")))
    batches = [{g.inputs[0]: (array("f", [rng.uniform(-2, 2) for _ in range(n)]), shape)} for _ in range(3)]
    g64, g32 = b.quantize_both(g, collect_ranges(g, batches, 3))
    d = b.diff_graphs(g64, g32)
    assert d["n_mults"] > 0 and d["mults_diff"] > 0
    assert d["weights_diff"] == d["bias_diff"] == d["zp_diff"] == 0
    # the patch is undone: a fresh quantize is float32-exact again
    assert b.diff_graphs(g32, quantize(g, collect_ranges(g, batches, 3), per_channel=True))["mults_diff"] == 0
