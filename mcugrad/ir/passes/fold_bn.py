"""Fold batchnorm into the preceding conv2d/matmul weights (+ bias).

  w' = w * gamma / sqrt(var + eps)        (per output channel)
  b' = beta + (b - mean) * gamma / sqrt(var + eps)   (b = 0 if no bias_add)

Handles conv -> bn and conv -> bias_add -> bn (single-user chains), both weight layouts.
Changes float rounding, so results match the unfolded graph only to ~1e-6 relative.
"""
import math

from mcugrad.ir.nodes import Graph


def _single_user(g: Graph, name: str):
    us = g.users(name)
    return us[0] if len(us) == 1 and name not in g.outputs else None


def run(g: Graph) -> Graph:
    for bn in [n for n in g.nodes if n.op == "batchnorm"]:
        if not all(i in g.consts for i in bn.inputs[1:]):
            continue
        x = bn.inputs[0]
        prod = g.producer(x)
        bias_node = None
        if prod is not None and prod.op == "bias_add" and prod.inputs[1] in g.consts and _single_user(g, x) is bn:
            bias_node, prod = prod, g.producer(prod.inputs[0])
        if prod is None or prod.op not in ("conv2d", "matmul") or _single_user(g, prod.outputs[0]) is None:
            continue
        w_name = prod.inputs[1]
        if w_name not in g.consts:
            continue
        gamma, beta, mean, var = (list(g.consts[i].data) for i in bn.inputs[1:])
        scale = [gm / math.sqrt(v + bn.attrs.get("eps", 1e-5)) for gm, v in zip(gamma, var)]
        C = len(scale)
        w = g.consts[w_name]
        if prod.op == "conv2d":  # O is the outer dim for both OIHW and OHWI
            per = len(w.data) // C
            new_w = [v * scale[i // per] for i, v in enumerate(w.data)]
        else:  # w[K, M]: channel is the inner dim
            new_w = [v * scale[i % C] for i, v in enumerate(w.data)]
        old_b = list(g.consts[bias_node.inputs[1]].data) if bias_node else [0.0] * C
        new_b = [bt + (ob - m) * s for bt, ob, m, s in zip(beta, old_b, mean, scale)]

        nw = g.fresh(w_name + "_bn")
        g.add_const(nw, new_w, w.shape)
        prod.inputs[1] = nw
        nb = g.fresh(bn.outputs[0] + "_bias")
        g.add_const(nb, new_b, (C,))
        if bias_node:
            bias_node.inputs[1] = nb
            g.replace_uses(bn.outputs[0], bias_node.outputs[0])
            g.remove_node(bn)
        else:  # turn the bn node itself into the bias_add (keeps the output name)
            axis = 3 if g.values[x].layout == "NHWC" else 1
            bn.op, bn.inputs, bn.attrs = "bias_add", [x, nb], {"axis": axis}
    return g
