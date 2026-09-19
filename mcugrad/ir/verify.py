"""Check a traced Graph against the eager module it came from.

``verify_bit_identical`` compares raw f32 bytes (``array('f').tobytes()``); it also reports the
max ULP distance so a near-miss is diagnosable. ``verify_close`` is the tolerance fallback for
graphs after passes such as fold_bn that legitimately change rounding order.
"""
from __future__ import annotations

import array
import math

from mcugrad.tensor import Tensor

from . import interp
from .nodes import Graph


def _run_both(module, graph: Graph, x: Tensor):
    module.eval()
    eager = array.array("f", module(x).data)
    ref = interp.run(graph, {graph.inputs[0]: (x.data, x.shape)})[graph.outputs[0]][0]
    if len(eager) != len(ref):
        raise ValueError(f"output size mismatch: eager {len(eager)} vs interp {len(ref)}")
    return eager, ref


def _ulps(a: array.array) -> array.array:
    i = array.array("i")
    i.frombytes(a.tobytes())
    return i


def verify_bit_identical(module, graph: Graph, inputs: list[Tensor]) -> tuple[int, int]:
    """(max_ulp_diff, n_mismatch) over all inputs; (0, 0) means byte-for-byte equal."""
    max_ulp = n_bad = 0
    for x in inputs:
        eager, ref = _run_both(module, graph, x)
        if eager.tobytes() == ref.tobytes():
            continue
        for p, q in zip(_ulps(eager), _ulps(ref)):
            if p != q:
                n_bad += 1
                max_ulp = max(max_ulp, abs(p - q))
    return max_ulp, n_bad


def verify_close(module, graph: Graph, inputs: list[Tensor], rtol: float = 1e-4, atol: float = 1e-5) -> float:
    """Max abs error over all inputs; raises AssertionError if any element is outside rtol/atol."""
    worst = 0.0
    for x in inputs:
        eager, ref = _run_both(module, graph, x)
        for p, q in zip(eager, ref):
            err = abs(p - q)
            worst = max(worst, err)
            if not (err <= atol + rtol * abs(p)) or math.isnan(err):
                raise AssertionError(f"eager {p} vs interp {q}: |diff|={err} exceeds atol={atol} rtol={rtol}")
    return worst
