"""Shape ops: reshape, flatten, transpose, pad. All produce contiguous copies."""
from __future__ import annotations

from mcugrad import tensor as T
from mcugrad.ops.elementwise import index_map


def reshape(a, *shape, layout=None):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    n = a.numel()
    if -1 in shape:
        known = -T.prod(shape)
        shape = tuple(n // known if d == -1 else d for d in shape)
    if T.prod(shape) != n:
        raise ValueError(f"cannot reshape {a.shape} to {shape}")
    def backward(g):
        return (g,)
    return T.result(T.array.array(T.DTYPE, a.data), shape, (a,), backward,
                    layout or (a.layout if len(shape) == 4 else "NCHW"))


def flatten(a, start_dim=1):
    return reshape(a, a.shape[:start_dim] + (T.prod(a.shape[start_dim:]),))


def transpose(a, perm, layout=None):
    perm = tuple(perm)
    if sorted(perm) != list(range(a.ndim)):
        raise ValueError(f"bad perm {perm} for ndim {a.ndim}")
    out_shape = tuple(a.shape[p] for p in perm)
    if perm == (1, 0):  # 2-D: copy whole columns with strided slices instead of per element
        R, C = a.shape
        y = T.new(R * C)
        for j in range(C):
            y[j * R:(j + 1) * R] = a.data[j::C]

        def backward2(g):
            dx = T.new(R * C)
            for j in range(C):
                dx[j::C] = g[j * R:(j + 1) * R]
            return (dx,)
        return T.result(y, out_shape, (a,), backward2, layout or "NCHW")
    in_st = T.strides(a.shape)
    imap = index_map(out_shape, [in_st[p] for p in perm])
    y = T.array.array(T.DTYPE, [a.data[i] for i in imap])

    def backward(g):
        dx = T.new(a.numel())
        for oi, ii in enumerate(imap):
            dx[ii] = g[oi]
        return (dx,)
    return T.result(y, out_shape, (a,), backward, layout or "NCHW")


def pad(a, pad, value=0.0):
    """``pad`` = [(before, after), ...] one pair per dim (constant padding)."""
    if len(pad) != a.ndim:
        raise ValueError("pad needs one (before, after) pair per dim")
    out_shape = tuple(d + b + e for d, (b, e) in zip(a.shape, pad))
    ost = T.strides(out_shape)
    off = sum(b * s for (b, _), s in zip(pad, ost))
    imap = [i + off for i in index_map(a.shape, ost)]
    y = T.new(T.prod(out_shape), float(value))
    for oi, v in zip(imap, a.data):
        y[oi] = v

    def backward(g):
        return (T.array.array(T.DTYPE, [g[oi] for oi in imap]),)
    return T.result(y, out_shape, (a,), backward, a.layout)
