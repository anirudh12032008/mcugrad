"""gpu-m6 optimisations compute the same function as the baseline kernels.

int8: dp4a and cblock are exact integer arithmetic, so every variant is byte-identical.
fp32: cblock keeps each accumulator's order of additions, but the compiler may contract a
different set of multiply-adds into FMAs in the 4-accumulator loop (measured: ~1e-6 on mnist on
host clang), so fp32 variants are held to the fixed §5 bound against ir.interp, not to bits.
"graph" (CUDA Graph replay) is a no-op on the host shim; bench/gpu/bench_opts.py checks its
outputs on the GPU.
"""
import math
from array import array

import pytest
from test_cuda_fp32 import MODELS, rnd, within
from test_cuda_int8 import int8_graph

from mcugrad import nn
from mcugrad.codegen.cuda import build, emit_cuda, run
from mcugrad.codegen.cuda.emit import OPTS
from mcugrad.ir import interp
from mcugrad.ir.nodes import prod
from mcugrad.ir.passes import optimize
from mcugrad.ir.trace import trace
from mcugrad.tensor import Tensor

VARIANTS = [frozenset(), frozenset({"cblock"}), frozenset({"dp4a"}), frozenset(OPTS)]


def _outputs(g, x, tmp_path):
    outs = []
    for i, opts in enumerate(VARIANTS):
        lib = build(emit_cuda(g, opts=opts), str(tmp_path / f"v{i}"))
        outs.append(run(lib, x))
        lib.model_free()
    return outs


@pytest.mark.parametrize("make,shape,layout", MODELS, ids=["mnist", "mobilenet", "resnet"])
def test_fp32_opts_identical(tmp_path, make, shape, layout):
    m = make()
    m.eval()
    g = optimize(trace(m, Tensor(rnd(math.prod(shape)), shape, layout=layout)))
    assert "MG_LAUNCH(k_conv_f32_c4" in emit_cuda(g, opts={"cblock"})["model.cu"]
    x = rnd(math.prod(shape), seed=9)
    ref = interp.run(g, {g.inputs[0]: (x, shape)})[g.outputs[0]][0]
    outs = _outputs(g, x, tmp_path)
    assert all(within(o, ref) for o in outs)
    assert outs[2] == outs[0]  # dp4a is int8-only: the fp32 build is unchanged


@pytest.mark.parametrize("make,shape,layout", MODELS, ids=["mnist", "mobilenet", "resnet"])
def test_int8_opts_identical(tmp_path, make, shape, layout):
    gq = int8_graph(make(), shape, layout)
    x = array("b", [(i * 37) % 256 - 128 for i in range(prod(gq.values[gq.inputs[0]].shape))])
    outs = _outputs(gq, x, tmp_path)
    assert all(o == outs[0] for o in outs)


def test_dp4a_and_cblock_selection_rules():
    """dp4a needs C/G and C to be multiples of 4; cblock needs O/G to be."""
    layout = "NHWC"
    m = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, layout=layout),   # C=3: no dp4a, O=8: cblock
                      nn.Conv2d(8, 6, 1, layout=layout),              # C=8: dp4a, O=6: no cblock
                      nn.Conv2d(6, 6, 3, groups=6, padding=1, layout=layout))  # depthwise: neither
    gq = int8_graph(m, (1, 5, 5, 3), layout)
    src = emit_cuda(gq, opts=OPTS)["model.cu"]
    launched = [ln.split("(")[1].split(",")[0] for ln in src.splitlines() if ln.startswith("    MG_LAUNCH(")]
    assert launched == ["k_conv_s8_c4", "k_conv_s8_v4", "k_dwconv_s8"]
