"""Remove nodes not reachable from graph outputs; drop unused consts."""
from mcugrad.ir.nodes import Graph


def run(g: Graph) -> Graph:
    live, keep = set(g.outputs), []
    for n in reversed(g.topo_sort()):
        if any(o in live for o in n.outputs):
            keep.append(n)
            live.update(n.inputs)
    for n in [m for m in g.nodes if m not in keep]:
        g.remove_node(n)
    for c in [c for c in g.consts if c not in live]:
        del g.consts[c]
        g.values.pop(c, None)
    return g
