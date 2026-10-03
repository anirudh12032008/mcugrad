"""Elementwise ops (with numpy-style broadcasting) and reductions."""
from __future__ import annotations

import builtins
import itertools
import math

from mcugrad import _kernels as K
from mcugrad import tensor as T
from mcugrad.ops.conv import use_c

USE_C = True  # f32 C add/relu round exactly like the f64 Python loops: bit-identical


# ---- index-map helpers (shared by shape.py) ---------------------------------
def index_map(shape, strides) -> list:
    """For every row-major position in ``shape``, the flat offset ``sum(i_d * strides[d])``."""
    if not shape:
        return [0]
    return [builtins.sum(i * s for i, s in zip(idx, strides))
            for idx in itertools.product(*[range(d) for d in shape])]


def broadcast(sa, sb):
    """Return (out_shape, map_a, map_b); a map is None when no broadcasting is needed."""
    nd = builtins.max(len(sa), len(sb))
    pa, pb = (1,) * (nd - len(sa)) + tuple(sa), (1,) * (nd - len(sb)) + tuple(sb)
    out = []
    for x, y in zip(pa, pb):
        if x != y and x != 1 and y != 1:
            raise ValueError(f"cannot broadcast {sa} with {sb}")
        out.append(builtins.max(x, y))
    out = tuple(out)

    def imap(p):
        if p == out:
            return None
        st = [s if d != 1 else 0 for s, d in zip(T.strides(p), p)]
        return index_map(out, st)
    return out, imap(pa), imap(pb)


def gather(data, imap):
    return data if imap is None else [data[i] for i in imap]


def scatter_add(g, imap, n):
    """Sum broadcast gradient ``g`` back into an ``n``-element array."""
    if imap is None:
        return g
    out = T.new(n)
    for i, v in zip(imap, g):
        out[i] += v
    return out


def _binary(a, b, fwd, bwd):
    a, b = T.as_tensor(a), T.as_tensor(b)
    out_shape, ia, ib = broadcast(a.shape, b.shape)
    ad, bd = gather(a.data, ia), gather(b.data, ib)
    y = fwd(ad, bd)
    layout = a.layout if a.ndim == 4 else b.layout

    def backward(g):
        ga, gb = bwd(g, ad, bd, y)
        return scatter_add(ga, ia, a.numel()), scatter_add(gb, ib, b.numel())
    return T.result(y, out_shape, (a, b), backward, layout)


def _arr(vals):
    return T.array.array(T.DTYPE, vals)


def add(a, b):
    a, b = T.as_tensor(a), T.as_tensor(b)
    if a.shape == b.shape and use_c(USE_C):  # no broadcast: one C pass, same bits
        n = a.numel()
        y = T.new(n)
        K.add(a.data, b.data, y, n)

        def backward(g):
            return g, g
        return T.result(y, a.shape, (a, b), backward, a.layout if a.ndim == 4 else b.layout)
    return _binary(a, b, lambda x, y: _arr([p + q for p, q in zip(x, y)]),
                   lambda g, x, y, o: (g, g))


def sub(a, b):
    return _binary(a, b, lambda x, y: _arr([p - q for p, q in zip(x, y)]),
                   lambda g, x, y, o: (g, _arr([-v for v in g])))


def mul(a, b):
    return _binary(a, b, lambda x, y: _arr([p * q for p, q in zip(x, y)]),
                   lambda g, x, y, o: (_arr([v * q for v, q in zip(g, y)]),
                                       _arr([v * p for v, p in zip(g, x)])))


def div(a, b):
    return _binary(a, b, lambda x, y: _arr([p / q for p, q in zip(x, y)]),
                   lambda g, x, y, o: (_arr([v / q for v, q in zip(g, y)]),
                                       _arr([-v * p / (q * q) for v, p, q in zip(g, x, y)])))


def _unary(a, fwd, bwd):
    y = _arr([fwd(v) for v in a.data])

    def backward(g):
        return (_arr([gv * bwd(x, o) for gv, x, o in zip(g, a.data, y)]),)
    return T.result(y, a.shape, (a,), backward, a.layout)


def neg(a):
    return _unary(a, lambda x: -x, lambda x, o: -1.0)


def exp(a):
    return _unary(a, math.exp, lambda x, o: o)


def log(a):
    return _unary(a, math.log, lambda x, o: 1.0 / x)


def relu(a):
    if use_c(USE_C):
        n = a.numel()
        y = T.new(n)
        K.relu(a.data, y, n)

        def backward(g):
            dx = T.new(n)
            K.relu_bwd(g, a.data, dx, n)
            return (dx,)
        return T.result(y, a.shape, (a,), backward, a.layout)
    return _unary(a, lambda x: x if x > 0 else 0.0, lambda x, o: 1.0 if x > 0 else 0.0)


# ---- reductions -------------------------------------------------------------
def _reduce_setup(shape, axis, keepdims):
    """Return (out_shape, in->out flat index map, elements per output)."""
    if axis is None:
        axes = set(range(len(shape)))
    else:
        axes = {a % len(shape) for a in ((axis,) if isinstance(axis, int) else axis)}
    keep = tuple(1 if i in axes else d for i, d in enumerate(shape))
    out_shape = keep if keepdims else tuple(d for i, d in enumerate(shape) if i not in axes)
    st = [s if d != 1 else 0 for s, d in zip(T.strides(keep), keep)]
    imap = index_map(shape, st)
    count = T.prod([shape[i] for i in axes]) if axes else 1
    return out_shape, imap, count


def sum(a, axis=None, keepdims=False):
    a = T.as_tensor(a)
    out_shape, imap, _ = _reduce_setup(a.shape, axis, keepdims)
    y = T.new(T.prod(out_shape))
    for i, v in zip(imap, a.data):
        y[i] += v

    def backward(g):
        return (_arr([g[i] for i in imap]),)
    return T.result(y, out_shape, (a,), backward)


def mean(a, axis=None, keepdims=False):
    a = T.as_tensor(a)
    out_shape, imap, count = _reduce_setup(a.shape, axis, keepdims)
    y = T.new(T.prod(out_shape))
    for i, v in zip(imap, a.data):
        y[i] += v / count

    def backward(g):
        return (_arr([g[i] / count for i in imap]),)
    return T.result(y, out_shape, (a,), backward)


def max(a, axis=None, keepdims=False):
    a = T.as_tensor(a)
    out_shape, imap, _ = _reduce_setup(a.shape, axis, keepdims)
    n = T.prod(out_shape)
    y, arg = T.new(n, -math.inf), [-1] * n
    for j, (i, v) in enumerate(zip(imap, a.data)):
        if v > y[i]:
            y[i], arg[i] = v, j

    def backward(g):
        dx = T.new(a.numel())
        for i, j in enumerate(arg):
            dx[j] += g[i]
        return (dx,)
    return T.result(y, out_shape, (a,), backward)
