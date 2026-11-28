"""gpu-m4, static memory planning (mcugrad/planner) for the device arena.

Every intermediate activation gets a fixed offset in ONE device allocation made by model_init;
buffers whose lifetimes do not overlap share bytes. The plan is checked (no two live buffers
overlap), it reuses memory (peak < sum of buffers), and reuse changes no output bit.
"""
import math
from array import array

import pytest
from test_cuda_fp32 import MODELS, rnd

from mcugrad.codegen.cuda import build, emit_cuda, plan_device, run, with_batch
from mcugrad.ir.passes import optimize
from mcugrad.ir.trace import trace
from mcugrad.planner import check_plan
from mcugrad.tensor import Tensor


def _graph(make, shape, layout):
    m = make()
    m.eval()
    return optimize(trace(m, Tensor(rnd(math.prod(shape)), shape, layout=layout)))


@pytest.mark.parametrize("make,shape,layout", MODELS, ids=["mnist", "mobilenet", "resnet"])
def test_plan_valid_and_reuses(make, shape, layout):
    g = _graph(make, shape, layout)
    for gg in (g, with_batch(g, 32)):
        bufs, plan, _ = plan_device(gg)
        check_plan(bufs, plan)
        assert all(off % 256 == 0 for off in plan.offsets.values())
        assert plan.peak < sum(b.size for b in bufs)  # some buffers share bytes
        _, unshared, _ = plan_device(gg, "no_planner")
        assert unshared.peak >= sum(b.size for b in bufs)


@pytest.mark.parametrize("make,shape,layout", MODELS[:2], ids=["mnist", "mobilenet"])
def test_reuse_changes_no_bit(tmp_path, make, shape, layout):
    g = _graph(make, shape, layout)
    x = rnd(math.prod(shape), seed=5)
    ys = []
    for strategy in ("hill_climb", "no_planner"):
        lib = build(emit_cuda(g, plan_strategy=strategy), str(tmp_path / strategy))
        assert lib.model_arena_bytes() == plan_device(g, strategy)[1].peak
        ys.append(run(lib, array("f", x)))
        lib.model_free()
    assert ys[0] == ys[1]
