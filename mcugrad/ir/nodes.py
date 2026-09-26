"""Static graph IR: SSA values, nodes, graph helpers, shape inference.

See OPS.md for the op set and attribute conventions.
"""
from __future__ import annotations

import array
import base64
import json
import math
from dataclasses import dataclass, field

LAYOUTS = ("NCHW", "NHWC", None)
TYPECODES = {"f32": "f", "i8": "b", "i32": "i"}


@dataclass
class Value:
    name: str
    shape: tuple[int, ...]
    dtype: str = "f32"
    layout: str | None = None
    quant: dict | None = None  # int8: {"scale": [...], "zero_point": [...], "axis": int|None}


@dataclass
class Const:
    data: array.array
    shape: tuple[int, ...]
    dtype: str = "f32"
    quant: dict | None = None  # int8/int32 consts: {"scale": [...], "zero_point": [...], "axis": int}


@dataclass(eq=False)
class Node:
    op: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict = field(default_factory=dict)


@dataclass
class Graph:
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    values: dict[str, Value] = field(default_factory=dict)
    nodes: list[Node] = field(default_factory=list)  # kept topological
    consts: dict[str, Const] = field(default_factory=dict)  # every const also has a Value

    # ---- construction -------------------------------------------------
    def fresh(self, base: str) -> str:
        name, k = base, 1
        while name in self.values:
            name, k = f"{base}_{k}", k + 1
        return name

    def add_value(self, name: str, shape, dtype: str = "f32", layout: str | None = None) -> Value:
        v = Value(name, tuple(shape), dtype, layout)
        self.values[name] = v
        return v

    def add_const(self, name: str, data, shape, dtype: str = "f32") -> Const:
        if not isinstance(data, array.array):
            data = array.array(TYPECODES[dtype], data)
        c = Const(data, tuple(shape), dtype)
        self.consts[name] = c
        self.add_value(name, shape, dtype)
        return c

    def add_node(self, node: Node, before: Node | None = None) -> Node:
        if before is None:
            self.nodes.append(node)
        else:
            self.nodes.insert(self._index(before), node)
        return node

    def remove_node(self, node: Node) -> None:
        self.nodes = [n for n in self.nodes if n is not node]
        for o in node.outputs:
            self.values.pop(o, None)

    # ---- queries ------------------------------------------------------
    def _index(self, node: Node) -> int:
        for i, n in enumerate(self.nodes):
            if n is node:
                return i
        raise ValueError("node not in graph")

    def producer(self, name: str) -> Node | None:
        for n in self.nodes:
            if name in n.outputs:
                return n
        return None

    def users(self, name: str) -> list[Node]:
        return [n for n in self.nodes if name in n.inputs]

    def replace_uses(self, old: str, new: str) -> None:
        for n in self.nodes:
            n.inputs = [new if i == old else i for i in n.inputs]
        self.outputs = [new if o == old else o for o in self.outputs]

    def topo_sort(self) -> list[Node]:
        """Stable Kahn sort; reorders self.nodes in place and returns it."""
        ready = set(self.inputs) | set(self.consts)
        pending, out = list(self.nodes), []
        while pending:
            step = [n for n in pending if all(i in ready for i in n.inputs)]
            if not step:
                raise ValueError(f"cycle or dangling input in nodes: {[n.op for n in pending]}")
            for n in step:
                out.append(n)
                ready.update(n.outputs)
            pending = [n for n in pending if n not in step]
        self.nodes = out
        return out

    def validate(self) -> None:
        defined = set(self.inputs) | set(self.consts)
        for name in defined:
            if name not in self.values:
                raise ValueError(f"missing Value for {name}")
        for n in self.nodes:
            for i in n.inputs:
                if i not in defined:
                    raise ValueError(f"{n.op}: input {i!r} used before definition")
            for o in n.outputs:
                if o in defined:
                    raise ValueError(f"{n.op}: value {o!r} defined twice (SSA)")
                if o not in self.values:
                    raise ValueError(f"{n.op}: no Value/shape for output {o!r}")
                defined.add(o)
        for o in self.outputs:
            if o not in defined:
                raise ValueError(f"graph output {o!r} is dangling")
        for v in self.values.values():
            if v.layout not in LAYOUTS:
                raise ValueError(f"{v.name}: bad layout {v.layout!r}")
            if v.name not in defined:
                raise ValueError(f"Value {v.name!r} has no producer")

    # ---- serialization ------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(
            {
                "inputs": self.inputs,
                "outputs": self.outputs,
                "values": [
                    {"name": v.name, "shape": list(v.shape), "dtype": v.dtype, "layout": v.layout, "quant": v.quant}
                    for v in self.values.values()
                ],
                "nodes": [
                    {"op": n.op, "inputs": n.inputs, "outputs": n.outputs, "attrs": n.attrs} for n in self.nodes
                ],
                "consts": {
                    k: {
                        "dtype": c.dtype,
                        "shape": list(c.shape),
                        "data": base64.b64encode(c.data.tobytes()).decode(),  # native byte order
                        "quant": c.quant,
                    }
                    for k, c in self.consts.items()
                },
            }
        )

    @classmethod
    def from_json(cls, s: str) -> Graph:
        d = json.loads(s)
        g = cls(inputs=d["inputs"], outputs=d["outputs"])
        for v in d["values"]:
            g.add_value(v["name"], v["shape"], v["dtype"], v["layout"]).quant = v.get("quant")
        for n in d["nodes"]:
            attrs = {k: tuple(a) if isinstance(a, list) else a for k, a in n["attrs"].items()}
            g.nodes.append(Node(n["op"], n["inputs"], n["outputs"], attrs))
        for k, c in d["consts"].items():
            data = array.array(TYPECODES[c["dtype"]])
            data.frombytes(base64.b64decode(c["data"]))
            g.consts[k] = Const(data, tuple(c["shape"]), c["dtype"], c.get("quant"))
        return g

    def __str__(self) -> str:
        def sig(name):
            v = self.values.get(name)
            if v is None:
                return f"{name}: ?"
            return f"{name}: {v.dtype}[{','.join(map(str, v.shape))}]" + (f" {v.layout}" if v.layout else "")

        lines = [f"graph({', '.join(sig(i) for i in self.inputs)}) -> ({', '.join(self.outputs)})"]
        for c in self.consts:
            lines.append(f"  const {sig(c)}")
        for n in self.nodes:
            attrs = ", ".join(f"{k}={v}" for k, v in n.attrs.items())
            lines.append(
                f"  {', '.join(n.outputs)} = {n.op}({', '.join(n.inputs)})"
                + (f" {{{attrs}}}" if attrs else "")
                + f"  -> {', '.join(sig(o).split(': ')[1] for o in n.outputs)}"
            )
        return "\n".join(lines)


# ---- shape helpers (shared with interp / passes) ---------------------------
def prod(shape) -> int:
    return math.prod(shape) if shape else 1


def nchw_dims(shape, layout) -> tuple[int, int, int, int]:
    n, a, b, c = shape
    return (n, c, a, b) if layout == "NHWC" else (n, a, b, c)


def from_nchw(dims, layout) -> tuple[int, ...]:
    n, c, h, w = dims
    return (n, h, w, c) if layout == "NHWC" else (n, c, h, w)


def conv_out_hw(h, w, kh, kw, stride, pad) -> tuple[int, int]:
    return (h + 2 * pad[0] - kh) // stride[0] + 1, (w + 2 * pad[1] - kw) // stride[1] + 1


def broadcast_shape(a, b) -> tuple[int, ...]:
    n = max(len(a), len(b))
    a, b = (1,) * (n - len(a)) + tuple(a), (1,) * (n - len(b)) + tuple(b)
    out = []
    for x, y in zip(a, b):
        if x != y and 1 not in (x, y):
            raise ValueError(f"cannot broadcast {a} with {b}")
        out.append(max(x, y))
    return tuple(out)


def weight_dims(wshape, weight_layout) -> tuple[int, int, int, int]:
    """-> (O, Cin_per_group, kh, kw)."""
    if weight_layout == "OHWI":
        o, kh, kw, i = wshape
    else:
        o, i, kh, kw = wshape
    return o, i, kh, kw


def infer_shapes(g: Graph) -> Graph:
    """Compute every node-output Value shape (and layout where determinable) from attrs."""
    g.topo_sort()
    for n in g.nodes:
        x = n.inputs[0]
        xs, xl = g.values[x].shape, g.values[x].layout
        a, op = n.attrs, n.op
        layout = xl
        if op in ("conv2d", "conv2d_fused"):
            layout = a.get("layout", "NCHW")
            N, _, H, W = nchw_dims(xs, layout)
            O, _, kh, kw = weight_dims(g.values[n.inputs[1]].shape, a.get("weight_layout", "OIHW"))
            oh, ow = conv_out_hw(H, W, kh, kw, a.get("stride", (1, 1)), a.get("pad", (0, 0)))
            out = from_nchw((N, O, oh, ow), layout)
        elif op in ("maxpool2d", "avgpool2d"):
            layout = a.get("layout", "NCHW")
            N, C, H, W = nchw_dims(xs, layout)
            kh, kw = a["kernel"]
            oh, ow = conv_out_hw(H, W, kh, kw, a.get("stride", a["kernel"]), a.get("pad", (0, 0)))
            out = from_nchw((N, C, oh, ow), layout)
        elif op in ("matmul", "matmul_fused"):
            out = (xs[0], g.values[n.inputs[1]].shape[1])
        elif op in ("add", "mul"):
            out = broadcast_shape(xs, g.values[n.inputs[1]].shape)
            layout = next((g.values[i].layout for i in n.inputs if g.values[i].layout), None)
        elif op in ("bias_add", "batchnorm", "relu", "relu6", "softmax"):
            out = xs
        elif op == "reshape":
            out = list(a["shape"])
            if -1 in out:
                out[out.index(-1)] = prod(xs) // -prod(out)
            # like transpose: a 4-D result keeps the layout its Value was authored with (trace
            # records the eager tensor's); None only when nobody set one
            out = tuple(out)
            layout = g.values[n.outputs[0]].layout if n.outputs[0] in g.values else None
        elif op == "flatten":
            out, layout = (xs[0], prod(xs[1:])), None
        elif op == "transpose":
            out = tuple(xs[p] for p in a["perm"])
            layout = g.values[n.outputs[0]].layout if n.outputs[0] in g.values else None
        elif op == "pad":
            out = tuple(s + b + c for s, b, c in zip(xs, a["before"], a["after"]))
        else:
            raise ValueError(f"unknown op {op!r}")
        o = n.outputs[0]
        if o in g.values:
            g.values[o].shape = tuple(out)
            g.values[o].layout = layout if len(out) == 4 else None
        else:
            g.add_value(o, out, g.values[x].dtype, layout if len(out) == 4 else None)
    return g
