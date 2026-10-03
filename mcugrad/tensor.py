"""Tensor + reverse-mode autograd tape.

Data is a flat row-major ``array.array`` (typecode ``DTYPE``: 'f' normally, 'd' during grad
checks). ``_ctx`` is ``(parents, backward_fn)``; ``backward_fn(grad_out_array)`` returns one
flat gradient array (or None) per parent.
"""
from __future__ import annotations

import array
import math
import random
import sys

DTYPE = "f"  # set to 'd' by mcugrad.gradcheck for float64 finite-difference checks
TRACE: list | None = None  # ir.trace sets a list; result() appends (backward_fn, parents, out, op_locals)


def new(n: int, fill: float = 0.0) -> array.array:
    """Flat array of ``n`` elements in the current DTYPE."""
    return array.array(DTYPE, [fill]) * n


def prod(shape) -> int:
    return math.prod(shape)


def strides(shape) -> tuple:
    out, s = [], 1
    for d in reversed(shape):
        out.append(s)
        s *= d
    return tuple(reversed(out))


def _flatten(obj):
    """Nested list -> (flat list, shape)."""
    if not isinstance(obj, (list, tuple)):
        return [float(obj)], ()
    if not obj:
        return [], (0,)
    flat, inner = [], None
    for item in obj:
        f, s = _flatten(item)
        inner = s if inner is None else inner
        flat.extend(f)
    return flat, (len(obj),) + inner


class Tensor:
    __slots__ = ("data", "shape", "requires_grad", "grad", "_ctx", "layout")

    def __init__(self, data, shape=None, requires_grad: bool = False, layout: str = "NCHW"):
        if isinstance(data, Tensor):
            shape = data.shape if shape is None else shape
            data = data.data
        if isinstance(data, array.array):
            if data.typecode != DTYPE:
                data = array.array(DTYPE, data)
            if shape is None:
                shape = (len(data),)
        elif isinstance(data, (int, float)):
            data = array.array(DTYPE, [float(data)])
            shape = () if shape is None else shape
        else:
            flat, inferred = _flatten(data)
            data = array.array(DTYPE, flat)
            shape = inferred if shape is None else shape
        self.shape = tuple(shape)
        if len(data) != prod(self.shape):
            raise ValueError(f"data has {len(data)} elements, shape {self.shape} needs {prod(self.shape)}")
        self.data = data
        self.requires_grad = requires_grad
        self.grad: Tensor | None = None
        self._ctx = None
        self.layout = layout

    # ---- constructors -------------------------------------------------------
    @staticmethod
    def zeros(shape, **kw) -> Tensor:
        return Tensor(new(prod(shape)), shape, **kw)

    @staticmethod
    def ones(shape, **kw) -> Tensor:
        return Tensor(new(prod(shape), 1.0), shape, **kw)

    @staticmethod
    def full(shape, value, **kw) -> Tensor:
        return Tensor(new(prod(shape), float(value)), shape, **kw)

    @staticmethod
    def rand(shape, lo=-1.0, hi=1.0, **kw) -> Tensor:
        return Tensor(array.array(DTYPE, [random.uniform(lo, hi) for _ in range(prod(shape))]), shape, **kw)

    @staticmethod
    def randn(shape, **kw) -> Tensor:
        return Tensor(array.array(DTYPE, [random.gauss(0.0, 1.0) for _ in range(prod(shape))]), shape, **kw)

    # ---- basics -------------------------------------------------------------
    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return len(self.data)

    def item(self) -> float:
        if len(self.data) != 1:
            raise ValueError("item() needs a 1-element tensor")
        return self.data[0]

    def tolist(self):
        def build(offset, shape):
            if not shape:
                return self.data[offset]
            step = prod(shape[1:])
            return [build(offset + i * step, shape[1:]) for i in range(shape[0])]
        return build(0, self.shape)

    def __repr__(self) -> str:
        head = list(self.data[:8])
        tail = ", ..." if len(self.data) > 8 else ""
        return f"Tensor(shape={self.shape}, data=[{', '.join(f'{v:.4g}' for v in head)}{tail}])"

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 1

    # ---- autograd -----------------------------------------------------------
    def _accum(self, g: array.array) -> None:
        if self.grad is None:
            self.grad = Tensor(array.array(DTYPE, g), self.shape, layout=self.layout)
        else:
            d = self.grad.data
            if _ops.conv.use_c(_ops.elementwise.USE_C) and isinstance(g, array.array) \
                    and g.typecode == "f" and len(g) == len(d):
                _kernels.add(d, g, d, len(d))  # f32 add == f64 add rounded: same bits
                return
            for i in range(len(d)):
                d[i] += g[i]

    def backward(self, grad=None) -> None:
        if grad is None:
            if len(self.data) != 1:
                raise ValueError("backward() on non-scalar needs an explicit grad")
            grad = new(1, 1.0)
        elif isinstance(grad, Tensor):
            grad = grad.data
        topo, seen = [], set()
        stack = [(self, False)]
        while stack:  # iterative DFS post-order
            t, done = stack.pop()
            if done:
                topo.append(t)
                continue
            if id(t) in seen:
                continue
            seen.add(id(t))
            stack.append((t, True))
            if t._ctx is not None:
                for p in t._ctx[0]:
                    if p.requires_grad and id(p) not in seen:
                        stack.append((p, False))
        for t in topo:  # non-leaf grads are per-pass: a second backward must not re-propagate stale ones
            if t._ctx is not None:
                t.grad = None
        self._accum(grad)
        for t in reversed(topo):
            if t._ctx is None:
                continue
            parents, fn = t._ctx
            for p, g in zip(parents, fn(t.grad.data)):
                if g is not None and p.requires_grad:
                    p._accum(g)

    # ---- operators (implemented in mcugrad.ops) ----------------------------
    def __add__(self, o): return _ops.add(self, o)
    def __radd__(self, o): return _ops.add(o, self)
    def __sub__(self, o): return _ops.sub(self, o)
    def __rsub__(self, o): return _ops.sub(o, self)
    def __mul__(self, o): return _ops.mul(self, o)
    def __rmul__(self, o): return _ops.mul(o, self)
    def __truediv__(self, o): return _ops.div(self, o)
    def __rtruediv__(self, o): return _ops.div(o, self)
    def __neg__(self): return _ops.neg(self)
    def __matmul__(self, o): return _ops.matmul(self, o)

    def exp(self): return _ops.exp(self)
    def log(self): return _ops.log(self)
    def relu(self): return _ops.relu(self)
    def sum(self, axis=None, keepdims=False): return _ops.sum(self, axis, keepdims)
    def mean(self, axis=None, keepdims=False): return _ops.mean(self, axis, keepdims)
    def max(self, axis=None, keepdims=False): return _ops.max(self, axis, keepdims)
    def reshape(self, *shape): return _ops.reshape(self, *shape)
    def flatten(self, start_dim=1): return _ops.flatten(self, start_dim)
    def transpose(self, perm, layout=None): return _ops.transpose(self, perm, layout)
    def pad(self, pad, value=0.0): return _ops.pad(self, pad, value)
    def matmul(self, o): return _ops.matmul(self, o)


def result(data: array.array, shape, parents, backward, layout: str = "NCHW") -> Tensor:
    """Build an op output; attaches the tape entry when any parent needs grad."""
    out = Tensor(data, shape, layout=layout)
    if TRACE is not None:
        TRACE.append((backward, tuple(parents), out, dict(sys._getframe(1).f_locals)))
    if any(p.requires_grad for p in parents):
        out.requires_grad = True
        out._ctx = (tuple(parents), backward)
    return out


def as_tensor(x) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor(x)


from mcugrad import _kernels  # noqa: E402
from mcugrad import ops as _ops  # noqa: E402  (circular: ops needs Tensor defined first)
