"""gpu-m4, operator fusion (ir/passes/fuse.py) as the CUDA backend sees it.

conv + bias + relu becomes one conv2d_fused node, and the emitter turns that node into ONE kernel
launch whose epilogue adds the bias and clamps at 0 before the single store. Unfused, the same
chain is three launches and two extra round trips of the activation through device memory.
"""
import math
from array import array

from test_cuda_fp32 import rnd, within

from mcugrad import nn, ops
from mcugrad.codegen.cuda import build, emit_cuda, run
from mcugrad.ir import interp
from mcugrad.ir.passes import PIPELINE, fuse, optimize
from mcugrad.ir.trace import trace
from mcugrad.tensor import Tensor

NO_FUSE = [p for p in PIPELINE if p is not fuse.run]


class Block(nn.Module):
    """conv-bias-relu, conv-bias-relu, residual add + relu, linear + relu head."""

    def __init__(self):
        self.c1 = nn.Conv2d(4, 4, 3, padding=1, layout="NHWC")
        self.c2 = nn.Conv2d(4, 4, 3, padding=1, layout="NHWC")
        self.fc = nn.Linear(4 * 6 * 6, 5)

    def forward(self, x):
        y = ops.relu(self.c2(ops.relu(self.c1(x))))
        y = ops.relu(y + x)
        return ops.relu(self.fc(y.flatten()))


def _graphs():
    m = Block()
    m.eval()
    shape = (2, 6, 6, 4)
    x = rnd(math.prod(shape))
    t = Tensor(x, shape, layout="NHWC")
    return optimize(trace(m, t)), optimize(trace(m, t), NO_FUSE), x, shape


def launches(g):
    return emit_cuda(g)["model.cu"].count("\n    MG_LAUNCH(")  # launch statements, not the #defines


def test_fused_is_one_launch_per_chain():
    gf, gu, _, _ = _graphs()
    opsf = [n.op for n in gf.nodes]
    assert opsf.count("conv2d_fused") == 2 and opsf.count("matmul_fused") == 1
    assert [n for n in gf.nodes if n.op == "add"][0].attrs["has_relu"]
    assert "relu" not in opsf and "bias_add" not in opsf
    # one launch per executed node; fusion removes bias_add + relu for each of the 2 convs and
    # the fc (6 launches) and the relu after the residual add (1)
    assert launches(gf) == sum(n.op not in ("reshape", "flatten") for n in gf.nodes)
    assert launches(gu) - launches(gf) == 7


def test_fused_and_unfused_compute_the_same_function(tmp_path):
    gf, gu, x, shape = _graphs()
    ref = interp.run(gu, {gu.inputs[0]: (x, shape)})[gu.outputs[0]][0]
    for name, g in (("fused", gf), ("unfused", gu)):
        y = run(build(emit_cuda(g), str(tmp_path / name)), array("f", x))
        assert within(y, ref), name
