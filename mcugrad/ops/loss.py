"""softmax / log_softmax over the last axis; fused, numerically stable cross_entropy."""
from __future__ import annotations

import math

from mcugrad import tensor as T


def _rows(x):
    C = x.shape[-1] if x.shape else 1
    return x.numel() // C, C


# ---- kernels ------------------------------------------------------------------
def log_softmax_forward(x, R, C):
    y = T.new(R * C)
    for r in range(R):
        o = r * C
        mx = max(x[o:o + C])
        lse = mx + math.log(sum(math.exp(v - mx) for v in x[o:o + C]))
        for j in range(C):
            y[o + j] = x[o + j] - lse
    return y


def cross_entropy_forward(x, labels, R, C):
    """Returns (mean loss, softmax probs) for int labels."""
    logp = log_softmax_forward(x, R, C)
    loss = -sum(logp[r * C + labels[r]] for r in range(R)) / R
    probs = T.array.array(T.DTYPE, [math.exp(v) for v in logp])
    return loss, probs


# ---- ops ----------------------------------------------------------------------
def log_softmax(x):
    R, C = _rows(x)
    y = log_softmax_forward(x.data, R, C)

    def backward(g):
        dx = T.new(R * C)
        for r in range(R):
            o = r * C
            sg = sum(g[o:o + C])
            for j in range(C):
                dx[o + j] = g[o + j] - math.exp(y[o + j]) * sg
        return (dx,)
    return T.result(y, x.shape, (x,), backward)


def softmax(x):
    R, C = _rows(x)
    y = T.array.array(T.DTYPE, [math.exp(v) for v in log_softmax_forward(x.data, R, C)])

    def backward(g):
        dx = T.new(R * C)
        for r in range(R):
            o = r * C
            dot = sum(g[o + j] * y[o + j] for j in range(C))
            for j in range(C):
                dx[o + j] = y[o + j] * (g[o + j] - dot)
        return (dx,)
    return T.result(y, x.shape, (x,), backward)


def cross_entropy(logits, labels):
    """logits (N, C); labels: ints (list / array / Tensor). Returns scalar mean loss."""
    if logits.ndim != 2:
        raise ValueError("cross_entropy needs 2-D logits")
    R, C = logits.shape
    labels = [int(v) for v in (labels.data if isinstance(labels, T.Tensor) else labels)]
    if len(labels) != R or any(not 0 <= v < C for v in labels):
        raise ValueError("bad labels")
    loss, probs = cross_entropy_forward(logits.data, labels, R, C)

    def backward(g):
        s = g[0] / R
        dx = T.array.array(T.DTYPE, [p * s for p in probs])
        for r, lab in enumerate(labels):
            dx[r * C + lab] -= s
        return (dx,)
    return T.result(T.array.array(T.DTYPE, [loss]), (), (logits,), backward)
