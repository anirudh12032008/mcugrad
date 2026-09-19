"""Optimization passes. Each pass is `run(graph) -> graph` (mutates in place)."""
from . import dce, fold_bn, fold_const, fuse, layout

PIPELINE = [fold_const.run, fold_bn.run, fuse.run, layout.run, dce.run]


def optimize(graph, passes=None):
    for p in passes or PIPELINE:
        graph = p(graph)
    return graph
