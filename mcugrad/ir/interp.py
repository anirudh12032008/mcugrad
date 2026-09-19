"""Pure-Python fp32 reference interpreter for the IR (plain loops, both layouts).

run(graph, {name: (array.array('f'), shape)}) -> {output_name: (array.array('f'), shape)}
Accumulation is in Python float (f64) except matmul, which accumulates in f32 to match eager bit-for-bit.
"""
from __future__ import annotations

import array
import math

from .nodes import Graph, Node, broadcast_shape, conv_out_hw, nchw_dims, prod, weight_dims


def run(graph: Graph, inputs: dict) -> dict:
    env = {k: (c.data, c.shape) for k, c in graph.consts.items()}
    env.update({k: (v[0], tuple(v[1])) for k, v in inputs.items()})
    for n in graph.nodes:
        for name, res in zip(n.outputs, eval_node(graph, n, env)):
            env[name] = res
    return {o: env[o] for o in graph.outputs}


def eval_node(graph: Graph, node: Node, env: dict) -> list[tuple[array.array, tuple[int, ...]]]:
    args = [env[i] for i in node.inputs]
    v = graph.values.get(node.inputs[0])
    data, shape = _OPS[node.op](args, node.attrs, v.layout if v else None)
    return [(array.array("f", data), tuple(shape))]


# ---- indexing helpers -------------------------------------------------------
def _strides(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return s


def _unravel(i, shape):
    idx = []
    for d in reversed(shape):
        idx.append(i % d)
        i //= d
    return idx[::-1]


def _act_index(layout, C, H, W):
    if layout == "NHWC":
        return lambda n, c, h, w: ((n * H + h) * W + w) * C + c
    return lambda n, c, h, w: ((n * C + c) * H + h) * W + w


def _channel_axis(shape, layout):
    return 3 if (layout == "NHWC" and len(shape) == 4) else 1


def _per_channel(x, xs, axis, f):
    """out[i] = f(x[i], channel_of(i))."""
    axis %= len(xs)
    inner, C = prod(xs[axis + 1 :]), xs[axis]
    return [f(v, (i // inner) % C) for i, v in enumerate(x)]


# ---- ops --------------------------------------------------------------------
def _conv2d(args, a, _):
    (x, xs), (w, ws) = args[0], args[1]
    b = args[2][0] if len(args) > 2 else None
    layout, wl = a.get("layout", "NCHW"), a.get("weight_layout", "OIHW")
    sh, sw = a.get("stride", (1, 1))
    ph, pw = a.get("pad", (0, 0))
    G = a.get("groups", 1)
    relu = a.get("has_relu", False)
    N, C, H, W = nchw_dims(xs, layout)
    O, cin_g, kh, kw = weight_dims(ws, wl)
    cout_g = O // G
    OH, OW = conv_out_hw(H, W, kh, kw, (sh, sw), (ph, pw))
    xi, oi = _act_index(layout, C, H, W), _act_index(layout, O, OH, OW)
    if wl == "OHWI":
        wi = lambda o, ci, ky, kx: ((o * kh + ky) * kw + kx) * cin_g + ci  # noqa: E731
    else:
        wi = lambda o, ci, ky, kx: ((o * cin_g + ci) * kh + ky) * kw + kx  # noqa: E731
    out = [0.0] * (N * O * OH * OW)
    for n in range(N):
        for o in range(O):
            g = o // cout_g
            for oy in range(OH):
                for ox in range(OW):
                    acc = b[o] if b is not None else 0.0
                    for ci in range(cin_g):
                        c = g * cin_g + ci
                        for ky in range(kh):
                            iy = oy * sh - ph + ky
                            if not 0 <= iy < H:
                                continue
                            for kx in range(kw):
                                ix = ox * sw - pw + kx
                                if 0 <= ix < W:
                                    acc += x[xi(n, c, iy, ix)] * w[wi(o, ci, ky, kx)]
                    out[oi(n, o, oy, ox)] = max(acc, 0.0) if relu else acc
    return out, tuple(int(d) for d in _out_shape4(N, O, OH, OW, layout))


def _out_shape4(N, C, H, W, layout):
    return (N, H, W, C) if layout == "NHWC" else (N, C, H, W)


def _pool(is_max):
    def f(args, a, _):
        (x, xs), = args
        layout = a.get("layout", "NCHW")
        kh, kw = a["kernel"]
        sh, sw = a.get("stride", a["kernel"])
        ph, pw = a.get("pad", (0, 0))
        N, C, H, W = nchw_dims(xs, layout)
        OH, OW = conv_out_hw(H, W, kh, kw, (sh, sw), (ph, pw))
        xi, oi = _act_index(layout, C, H, W), _act_index(layout, C, OH, OW)
        out = [0.0] * (N * C * OH * OW)
        for n in range(N):
            for c in range(C):
                for oy in range(OH):
                    for ox in range(OW):
                        acc = -math.inf if is_max else 0.0
                        for ky in range(kh):
                            for kx in range(kw):
                                iy, ix = oy * sh - ph + ky, ox * sw - pw + kx
                                if 0 <= iy < H and 0 <= ix < W:
                                    v = x[xi(n, c, iy, ix)]
                                    acc = max(acc, v) if is_max else acc + v
                        out[oi(n, c, oy, ox)] = acc if is_max else acc / (kh * kw)  # count_include_pad
        return out, _out_shape4(N, C, OH, OW, layout)

    return f


def _matmul(args, a, _):
    (x, xs), (w, ws) = args[0], args[1]
    b = args[2][0] if len(args) > 2 else None
    N, K = xs
    M = ws[1]
    out = [0.0] * (N * M)
    for n in range(N):
        # f32 accumulator, k-outer / m-inner, bias added after: mirrors ops/matmul.py
        # bit-for-bit so IR interp == eager execution.
        acc = array.array("f", bytes(4 * M))
        for k in range(K):
            xk = x[n * K + k]
            ko = k * M
            for m in range(M):
                acc[m] += xk * w[ko + m]
        for m in range(M):
            v = acc[m] + b[m] if b is not None else acc[m]
            out[n * M + m] = max(v, 0.0) if a.get("has_relu") else v
    return out, (N, M)


def _binary(f):
    def g(args, a, _):
        (x, xs), (y, ys) = args
        os_ = broadcast_shape(xs, ys)
        if tuple(xs) == tuple(ys):
            return [f(p, q) for p, q in zip(x, y)], os_

        def bstrides(sh):
            sh = (1,) * (len(os_) - len(sh)) + tuple(sh)
            return [0 if d == 1 else s for d, s in zip(sh, _strides(sh))]

        sx, sy = bstrides(xs), bstrides(ys)
        out = []
        for i in range(prod(os_)):
            idx = _unravel(i, os_)
            out.append(f(x[sum(k * s for k, s in zip(idx, sx))], y[sum(k * s for k, s in zip(idx, sy))]))
        return out, os_

    return g


def _bias_add(args, a, _):
    (x, xs), (b, _bs) = args
    return _per_channel(x, xs, a.get("axis", 1), lambda v, c: v + b[c]), xs


def _batchnorm(args, a, layout):
    (x, xs), (gm, _), (bt, _), (mu, _), (var, _) = args
    eps = a.get("eps", 1e-5)
    s = [g / math.sqrt(v + eps) for g, v in zip(gm, var)]
    return _per_channel(x, xs, _channel_axis(xs, layout), lambda v, c: (v - mu[c]) * s[c] + bt[c]), xs


def _relu(args, a, _):
    (x, xs), = args
    return [max(v, 0.0) for v in x], xs


def _relu6(args, a, _):
    (x, xs), = args
    return [min(max(v, 0.0), 6.0) for v in x], xs


def _reshape(args, a, _):
    (x, xs), = args
    out = list(a["shape"])
    if -1 in out:
        out[out.index(-1)] = len(x) // -prod(out)
    return list(x), tuple(out)


def _flatten(args, a, _):
    (x, xs), = args
    return list(x), (xs[0], prod(xs[1:]))


def transpose(x, xs, perm):
    os_ = tuple(xs[p] for p in perm)
    st = _strides(xs)
    out = []
    for i in range(prod(os_)):
        idx = _unravel(i, os_)
        out.append(x[sum(idx[k] * st[perm[k]] for k in range(len(perm)))])
    return out, os_


def _transpose(args, a, _):
    (x, xs), = args
    return transpose(x, xs, a["perm"])


def _pad(args, a, _):
    (x, xs), = args
    before, after = a["before"], a["after"]
    os_ = tuple(s + b + c for s, b, c in zip(xs, before, after))
    out = [float(a.get("value", 0.0))] * prod(os_)
    ost = _strides(os_)
    for i in range(prod(xs)):
        idx = _unravel(i, xs)
        out[sum((k + b) * s for k, b, s in zip(idx, before, ost))] = x[i]
    return out, os_


def _softmax(args, a, _):
    (x, xs), = args
    axis = a.get("axis", -1) % len(xs)
    outer, n, inner = prod(xs[:axis]), xs[axis], prod(xs[axis + 1 :])
    out = [0.0] * len(x)
    for o in range(outer):
        for i in range(inner):
            idx = [o * n * inner + k * inner + i for k in range(n)]
            m = max(x[j] for j in idx)
            e = [math.exp(x[j] - m) for j in idx]
            z = sum(e)
            for j, v in zip(idx, e):
                out[j] = v / z
    return out, xs


_OPS = {
    "conv2d": _conv2d,
    "conv2d_fused": _conv2d,
    "bias_add": _bias_add,
    "batchnorm": _batchnorm,
    "relu": _relu,
    "relu6": _relu6,
    "maxpool2d": _pool(True),
    "avgpool2d": _pool(False),
    "matmul": _matmul,
    "matmul_fused": _matmul,
    "add": _binary(lambda p, q: p + q),
    "mul": _binary(lambda p, q: p * q),
    "reshape": _reshape,
    "flatten": _flatten,
    "transpose": _transpose,
    "pad": _pad,
    "softmax": _softmax,
}
