"""CUDA backend, int8 path (gpu-m3): byte-identical to quant.sim.run_int8.

Integer arithmetic is exact and fold_bias bounds every partial sum inside int32, so the order in
which threads add taps cannot change a byte: any difference is a bug, there is no tolerance.
"""
import ctypes
import math
import random
import subprocess
import sys
from array import array

import pytest

from mcugrad import models, nn, ops
from mcugrad.codegen.cuda import build, emit_cuda, run, with_batch
from mcugrad.codegen.cuda.emit import KERNELS
from mcugrad.codegen.cuda.host import HOST_FLAGS
from mcugrad.ir.nodes import prod
from mcugrad.ir.passes import PIPELINE, fuse, optimize
from mcugrad.ir.trace import trace
from mcugrad.quant import collect_ranges, quantize, run_int8
from mcugrad.quant.int8ops import INT32_MAX, INT32_MIN, requant
from mcugrad.tensor import Tensor


def int8_graph(module, shape, layout, fused=True, per_channel=True, seed=0):
    r = random.Random(seed)
    module.eval()
    xs = [array("f", [r.gauss(0, 1) for _ in range(math.prod(shape))]) for _ in range(3)]
    g = trace(module, Tensor(xs[0], shape, layout=layout))
    g = optimize(g, None if fused else [p for p in PIPELINE if p is not fuse.run])
    ranges = collect_ranges(g, [{g.inputs[0]: (x, shape)} for x in xs])
    return quantize(g, ranges, per_channel=per_channel)


def assert_identical(gq, tmp_path, n=6, seed=1):
    r = random.Random(seed)
    shape = gq.values[gq.inputs[0]].shape
    lib = build(emit_cuda(gq), str(tmp_path))
    for _ in range(n):
        x = array("b", [r.randint(-128, 127) for _ in range(prod(shape))])
        assert run(lib, x) == run_int8(gq, {gq.inputs[0]: (x, shape)})[gq.outputs[0]]
    lib.model_free()


MODELS = [(models.mnist_cnn, (1, 1, 28, 28), "NCHW"), (models.cifar_mobilenet, (1, 32, 32, 3), "NHWC"),
          (models.cifar_resnet_tiny, (1, 32, 32, 3), "NHWC")]


@pytest.mark.parametrize("make,shape,layout", MODELS, ids=["mnist", "mobilenet", "resnet"])
@pytest.mark.parametrize("fused", [True, False], ids=["fused", "unfused"])
def test_models_bit_exact(tmp_path, make, shape, layout, fused):
    """Covers conv (dense, 1x1, depthwise), fc, max/avg pool, residual add, transpose and, with
    fusion off, the affine kernel for standalone bias_add / relu."""
    gq = int8_graph(make(), shape, layout, fused=fused)
    if not fused:
        assert any(n.op == "affine" for n in gq.nodes)
    assert_identical(gq, tmp_path)


class _PadSoftmax(nn.Module):
    def __init__(self, body):
        self.body = body

    def forward(self, x):
        return ops.softmax(self.body(x.pad([(0, 0), (1, 0), (0, 1), (0, 0)], 0.0)))


def test_per_tensor_grouped_pad_softmax(tmp_path):
    layout = "NHWC"
    body = nn.Sequential(
        nn.Conv2d(4, 8, 3, stride=2, padding=1, groups=2, layout=layout),  # grouped, not depthwise
        nn.ReLU(),
        nn.Conv2d(8, 16, 3, padding=1, groups=8, layout=layout),  # depthwise, multiplier 2
        nn.AvgPool2d((3, 3), (2, 2), (1, 1)),
        nn.Flatten(),
        nn.Linear(16 * 2 * 2, 10),
    )
    gq = int8_graph(_PadSoftmax(body), (2, 7, 7, 4), layout, per_channel=False)
    assert {"pad", "softmax", "conv2d_fused"} <= {n.op for n in gq.nodes}
    assert_identical(gq, tmp_path, n=8)


def test_with_batch_int8(tmp_path):
    gq = int8_graph(models.cifar_resnet_tiny(), (1, 32, 32, 3), "NHWC")
    assert_identical(with_batch(gq, 4), tmp_path, n=2)


def test_requant_edges(tmp_path):
    """mg_requant from kernels.cuh vs int8ops.requant (the bigint reference) on the edges:
    INT32_MIN * INT32_MIN saturation, shifts -31..31 (with the wrapping acc << shift), rounding
    ties. Host build: the device function is the same source text, which the model tests
    exercise on the GPU."""
    src = tmp_path / "t.cu"
    src.write_text(f'#include "{KERNELS}"\nextern "C" int32_t t_rq(int32_t a, int32_t m, int32_t s)'
                   " { return mg_requant(a, m, s); }\n")
    lib_path = tmp_path / ("t." + ("dylib" if sys.platform == "darwin" else "so"))
    subprocess.run(["c++", *HOST_FLAGS, str(src), "-o", str(lib_path)], check=True)
    f = ctypes.CDLL(str(lib_path)).t_rq
    f.restype = ctypes.c_int32
    f.argtypes = [ctypes.c_int32] * 3
    r = random.Random(3)
    vals = [INT32_MIN, INT32_MIN + 1, -1, 0, 1, INT32_MAX, 1 << 30, -(1 << 30), 12345, -12345, 3 << 20]
    mults = [INT32_MIN, 1 << 30, INT32_MAX, 1518500250, (1 << 30) + 1]
    cases = [(a, m, s) for a in vals for m in mults for s in (-31, -20, -1, 0, 1, 5, 31)]
    cases += [(r.randint(INT32_MIN, INT32_MAX), r.randint(1 << 30, INT32_MAX), r.randint(-31, 31))
              for _ in range(3000)]
    for a, m, s in cases:
        assert f(a, m, s) == requant(a, m, s), (a, m, s)
