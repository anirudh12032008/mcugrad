"""Evaluate shape/elementwise nodes whose inputs are all consts."""
from mcugrad.ir import interp
from mcugrad.ir.nodes import Const, Graph

FOLDABLE = {"reshape", "flatten", "transpose", "add", "mul", "pad"}


def run(g: Graph) -> Graph:
    for n in list(g.nodes):
        if n.op in FOLDABLE and all(i in g.consts for i in n.inputs):
            env = {i: (g.consts[i].data, g.consts[i].shape) for i in n.inputs}
            for name, (data, shape) in zip(n.outputs, interp.eval_node(g, n, env)):
                g.consts[name] = Const(data, shape)
            g.nodes = [m for m in g.nodes if m is not n]  # keep the Value: it is now a const
    return g
