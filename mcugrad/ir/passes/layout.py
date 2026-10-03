"""Normalize all 4-D activations to NHWC.

- conv/pool attrs get layout=NHWC; OIHW weights are transposed to OHWI consts.
- Axis-carrying attrs (bias_add/softmax axis, pad before/after, add/mul 4-D const operands)
  are remapped for values that were NCHW.
- A `transpose` NCHW->NHWC is inserted on NCHW graph inputs (and any other NCHW/unknown-
  layout 4-D value feeding a conv/pool), and a transpose back NHWC->NCHW is inserted before
  flatten/reshape/transpose (their element order assumed NCHW) and before 4-D graph outputs,
  so graph semantics are unchanged.
"""
from mcugrad.ir import interp
from mcugrad.ir.nodes import Graph, Node, Value, infer_shapes

NCHW2NHWC, NHWC2NCHW = (0, 2, 3, 1), (0, 3, 1, 2)


def run(g: Graph) -> Graph:
    infer_shapes(g)
    orig = {k: v.layout for k, v in g.values.items()}
    state = {k: v.layout for k, v in g.values.items() if k in g.inputs}
    new_nodes, cache = [], {}

    def converted(name):  # now NHWC, but its consumers' attrs/element order assumed NCHW
        return state.get(name) == "NHWC" and orig.get(name) != "NHWC"

    def to_layout(name, target):
        if state.get(name) == target:
            return name
        if (name, target) not in cache:
            perm = NCHW2NHWC if target == "NHWC" else NHWC2NCHW
            out = g.fresh(f"{name}_{target.lower()}")
            v = g.values[name]
            g.values[out] = Value(out, tuple(v.shape[p] for p in perm), v.dtype, target)
            new_nodes.append(Node("transpose", [name], [out], {"perm": perm}))
            state[out] = target
            cache[(name, target)] = out
        return cache[(name, target)]

    def transpose_const(name, perm):
        if (name, perm) not in cache:
            c = g.consts[name]
            data, shape = interp.transpose(c.data, c.shape, perm)
            out = g.fresh(name + "_t")
            g.add_const(out, data, shape, c.dtype)
            cache[(name, perm)] = out
        return cache[(name, perm)]

    ELEMENTWISE = ("bias_add", "batchnorm", "relu", "relu6", "softmax", "pad", "add", "mul")
    for n in g.nodes:
        a, x = n.attrs, n.inputs[0]
        out_state = state.get(x)
        # attrs of ops consuming this value were written against NCHW element order?
        remap = len(g.values[x].shape) == 4 and orig.get(x) != "NHWC"
        if n.op in ("conv2d", "conv2d_fused", "maxpool2d", "avgpool2d"):
            if a.get("layout", "NCHW") == "NCHW":
                n.inputs[0] = to_layout(x, "NHWC")
                a["layout"] = "NHWC"
                if n.op.startswith("conv") and a.get("weight_layout", "OIHW") == "OIHW":
                    n.inputs[1] = transpose_const(n.inputs[1], NCHW2NHWC)  # OIHW -> OHWI
                    a["weight_layout"] = "OHWI"
            out_state = "NHWC"
        elif n.op in ELEMENTWISE and any(len(g.values[i].shape) == 4 for i in n.inputs):
            for k, i in enumerate(n.inputs):
                if len(g.values[i].shape) != 4 or state.get(i) == "NHWC":
                    continue
                n.inputs[k] = transpose_const(i, NCHW2NHWC) if i in g.consts else to_layout(i, "NHWC")
            if remap and "axis" in a:
                a["axis"] = NCHW2NHWC.index(a["axis"] % 4)
            if remap and n.op == "pad":
                a["before"] = tuple(a["before"][p] for p in NCHW2NHWC)
                a["after"] = tuple(a["after"][p] for p in NCHW2NHWC)
            out_state = "NHWC"
        elif n.op in ("flatten", "reshape", "transpose"):
            n.inputs = [to_layout(i, "NCHW") if converted(i) else i for i in n.inputs]
            # Their inputs now have the authored element order, so the output does too. It was
            # None ("unknown"), and an NHWC-authored user transpose then got a second NCHW->NHWC
            # transpose from the next elementwise op (results/notes/fuzz_codegen.md).
            out_state = orig.get(n.outputs[0])
        elif n.op in ("matmul", "matmul_fused"):
            out_state = None
        new_nodes.append(n)
        for o in n.outputs:
            state[o] = out_state

    for out in list(g.outputs):  # keep 4-D graph outputs in their original layout
        if converted(out):
            p = g.producer(out)
            inner = g.fresh(out + "_nhwc")
            p.outputs = [inner if o == out else o for o in p.outputs]
            g.replace_uses(out, inner)
            g.outputs = [out if o == inner else o for o in g.outputs]
            g.values[inner] = Value(inner, g.values[out].shape, g.values[out].dtype, "NHWC")
            state[inner], state[out] = "NHWC", "NCHW"
            new_nodes.append(Node("transpose", [inner], [out], {"perm": NHWC2NCHW}))

    g.nodes = new_nodes
    for name, st in state.items():
        if name in g.values:
            g.values[name].layout = st if len(g.values[name].shape) == 4 else None
    return infer_shapes(g)
