"""Calibration: per-value (min, max) activation ranges from fp32 interpretation."""
from __future__ import annotations

from mcugrad.ir import interp
from mcugrad.ir.nodes import Graph


def collect_ranges(graph: Graph, batches, n_samples: int | None = None,
                   moving_average: bool = False, momentum: float = 0.9,
                   use_c: bool = False) -> dict[str, tuple[float, float]]:
    """Run the fp32 interpreter over `batches` and record min/max of every activation.

    batches: iterable of {input_name: (array('f'), shape)}. Stops after n_samples samples
    (shape[0] of the first graph input) if given. Consts are not ranged.
    moving_average=False (baseline): global min/max. True: EMA of per-batch min/max.
    use_c=True runs the interpreter on the fp32 C kernels (see interp.run): ~40-110x
    faster, and the ranges it collects move by <1e-5 relative (float rounding order).
    """
    ranges: dict[str, tuple[float, float]] = {}
    seen = 0
    for batch in batches:
        if n_samples is not None and seen >= n_samples:
            break
        seen += tuple(batch[graph.inputs[0]][1])[0]
        env = {k: (c.data, c.shape) for k, c in graph.consts.items()}
        env.update({k: (v[0], tuple(v[1])) for k, v in batch.items()})
        for n in graph.nodes:
            for name, res in zip(n.outputs, interp.eval_node(graph, n, env, use_c)):
                env[name] = res
        for name, (data, _) in env.items():
            if name in graph.consts:
                continue
            lo, hi = min(data), max(data)
            if name not in ranges:
                ranges[name] = (lo, hi)
            elif moving_average:
                plo, phi = ranges[name]
                ranges[name] = (momentum * plo + (1 - momentum) * lo, momentum * phi + (1 - momentum) * hi)
            else:
                plo, phi = ranges[name]
                ranges[name] = (min(plo, lo), max(phi, hi))
    return ranges
