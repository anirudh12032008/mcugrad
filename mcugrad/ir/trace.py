"""Trace an eager ``nn.Module`` forward into a static IR ``Graph``.

Recording happens in ``tensor.result`` (the single place every op builds its output): when
``tensor.TRACE`` is a list it appends ``(backward_fn, parents, out, op_locals)`` where
``op_locals`` is a snapshot of the calling op function's locals. The op name comes from
``backward.__qualname__``; attrs (``dims``, ``perm``, ``pad``, ``eps``...) come from the locals.
Ops whose inputs are all consts (parameter reshapes, Linear's weight transpose) are folded into
consts at trace time; everything else becomes one IR node per OPS.md.
"""
from __future__ import annotations

from mcugrad import tensor as T
from mcugrad.nn import Module
from mcugrad.ops import elementwise
from mcugrad.tensor import Tensor

from .nodes import Graph, Node, infer_shapes, prod


def _named_tensors(module: Module, prefix: str = ""):
    """Every Tensor attribute (params + running stats) as (dotted path, tensor)."""
    for k, v in vars(module).items():
        if isinstance(v, Tensor):
            yield prefix + k, v
        elif isinstance(v, Module):
            yield from _named_tensors(v, f"{prefix}{k}.")
        elif isinstance(v, (list, tuple)):
            for i, m in enumerate(v):
                if isinstance(m, Module):
                    yield from _named_tensors(m, f"{prefix}{k}.{i}.")


def _op_name(backward, loc) -> str:
    name = backward.__qualname__.split(".")[0]
    if name in ("_binary", "_unary"):  # add/sub/mul/div or relu/exp/log/neg: find whose lambda it is
        code = loc["bwd"].__code__
        for cand in ("add", "sub", "mul", "div", "relu", "exp", "log", "neg"):
            if code in getattr(elementwise, cand).__code__.co_consts:
                return cand
        raise ValueError(f"unrecognised {name} op")
    return name


def _layout(t: Tensor):
    return t.layout if t.ndim == 4 else None


def trace(module: Module, example_input: Tensor, input_name: str = "x") -> Graph:
    module.eval()
    g = Graph(inputs=[input_name])
    g.add_value(input_name, example_input.shape, layout=_layout(example_input))
    names: dict[int, str] = {id(example_input): input_name}  # id(tensor) -> value name
    for path, t in _named_tensors(module):
        if id(t) not in names:
            g.add_const(path, t.data, t.shape)
            names[id(t)] = path

    flat_src: dict[int, str] = {}  # id(reshaped const) -> name of its 1-D source const
    rec: list = []
    T.TRACE = rec
    try:
        out = module(example_input)
    finally:
        T.TRACE = None

    def const_name(t: Tensor, base: str) -> str:
        if id(t) not in names:
            names[id(t)] = n = g.fresh(base)
            g.add_const(n, t.data, t.shape)
        return names[id(t)]

    for backward, parents, y, loc in rec:
        if id(y) in names or any(id(p) not in names for p in parents):
            continue  # not reachable from the input / consts (e.g. a leftover from a prior trace)
        op = _op_name(backward, loc)
        ins = [names[id(p)] for p in parents]
        if all(i in g.consts for i in ins):  # const-only op: fold at trace time (data is computed)
            if op == "reshape" and g.consts[ins[0]].shape == (y.numel(),):
                flat_src[id(y)] = ins[0]  # e.g. Conv2d bias (C,) -> (1,C,1,1): bias_add wants the (C,)
            const_name(y, ins[0] + (".T" if op == "transpose" else f".{op}"))
            continue
        attrs: dict = {}
        if op == "conv2d":
            N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups, layout = loc["dims"]
            attrs = {"stride": (SH, SW), "pad": (PH, PW), "groups": groups, "layout": layout,
                     "weight_layout": "OIHW" if layout == "NCHW" else "OHWI"}
        elif op in ("maxpool2d", "avgpool2d"):
            N, C, H, W, KH, KW, SH, SW, PH, PW, layout = loc["dims"]
            attrs = {"kernel": (KH, KW), "stride": (SH, SW), "pad": (PH, PW), "layout": layout}
        elif op == "batchnorm2d":
            if loc["training"]:
                raise ValueError("trace: BatchNorm2d ran in training mode")
            op = "batchnorm"
            ins += [names[id(loc["running_mean"])], names[id(loc["running_var"])]]
            attrs = {"eps": loc["eps"]}
        elif op == "add":
            x, b = parents
            # bias_add = a const that broadcasts along exactly the channel axis (4-D: from the
            # layout; 2-D: the feature axis). Decided from b's broadcast shape, never by
            # searching x.shape for b.numel(): that picked the batch axis of an [N, M] matmul
            # when N == M, and missed 1-channel biases (fuzz_codegen.md).
            if ins[1] in g.consts and x.ndim in (2, 4) and b.ndim <= x.ndim:
                axis = 1 if x.ndim == 2 else (3 if x.layout == "NHWC" else 1)
                bs = (1,) * (x.ndim - b.ndim) + tuple(b.shape)  # right-aligned, as broadcasting
                if bs[axis] == x.shape[axis] and prod(bs) == bs[axis]:
                    op, attrs = "bias_add", {"axis": axis}
                    if b.ndim != 1:  # reshaped param: use the flat [C] source const
                        ins[1] = flat_src.get(id(b)) or const_name(Tensor(b.data, (b.numel(),)), ins[1] + ".flat")
        elif op == "reshape":
            if y.ndim == 2 and y.shape[0] == parents[0].shape[0]:
                op = "flatten"
            else:
                attrs = {"shape": y.shape}
        elif op == "transpose":
            attrs = {"perm": tuple(loc["perm"])}
        elif op == "pad":
            attrs = {"before": tuple(b for b, _ in loc["pad"]), "after": tuple(a for _, a in loc["pad"]),
                     "value": float(loc["value"])}
        elif op == "softmax":
            attrs = {"axis": -1}
        elif op in ("matmul", "relu", "mul"):
            pass
        else:
            raise ValueError(f"trace: op {op!r} has no IR equivalent")
        names[id(y)] = oname = g.fresh(op)
        g.add_value(oname, y.shape, layout=_layout(y))
        g.nodes.append(Node(op, ins, [oname], attrs))

    if id(out) not in names:
        raise ValueError("trace: module output is not produced by a traced op")
    g.outputs = [names[id(out)]]
    g.validate()
    shapes = {n: v.shape for n, v in g.values.items()}
    infer_shapes(g)
    bad = {n: (s, g.values[n].shape) for n, s in shapes.items() if g.values[n].shape != s}
    if bad:
        raise ValueError(f"trace: infer_shapes disagrees with eager shapes: {bad}")
    return g
