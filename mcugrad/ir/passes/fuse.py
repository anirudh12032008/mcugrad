"""conv2d/matmul + [bias_add] + [relu] (single-user chain) -> conv2d_fused / matmul_fused.

Also folds a residual `add -> relu` into `add{has_relu}`: the int8 add kernel already clamps
to [act_min, act_max], so this saves a standalone relu kernel (which does not exist).
"""
from mcugrad.ir.nodes import Graph

FUSED = {"conv2d": "conv2d_fused", "matmul": "matmul_fused"}


def _single_user(g: Graph, name: str):
    us = g.users(name)
    return us[0] if len(us) == 1 and name not in g.outputs else None


def run(g: Graph) -> Graph:
    for n in list(g.nodes):
        if n.op not in FUSED:
            continue
        chan_axis = 3 if n.attrs.get("layout") == "NHWC" else 1
        chain, has_bias, has_relu = [], False, False
        u = _single_user(g, n.outputs[0])
        if u and u.op == "bias_add" and u.inputs[1] in g.consts and u.attrs.get("axis", 1) % 4 == chan_axis:
            chain.append(u)
            has_bias = True
            u = _single_user(g, u.outputs[0])
        if u and u.op == "relu":
            chain.append(u)
            has_relu = True
        if not chain:
            continue
        inputs = n.inputs[:2] + ([chain[0].inputs[1]] if has_bias else [])
        last = chain[-1]
        for m in [n] + chain[:-1]:
            g.remove_node(m)
        last.op = FUSED[n.op]
        last.inputs = inputs
        last.attrs = {**n.attrs, "has_bias": has_bias, "has_relu": has_relu}
    for n in [m for m in g.nodes if m.op == "add"]:
        u = _single_user(g, n.outputs[0])
        if u is None or u.op != "relu":
            continue
        u.op, u.inputs, u.attrs = "add", list(n.inputs), {**n.attrs, "has_relu": True}
        g.remove_node(n)
    return g
