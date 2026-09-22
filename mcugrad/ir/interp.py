"""fp32 reference interpreter for the IR (plain loops, both layouts).

run(graph, {name: (array.array('f'), shape)}) -> {output_name: (array.array('f'), shape)}

Two execution paths, picked per call by ``use_c``:

* ``use_c=False`` (the default, and what every existing caller gets): pure Python, the
  reference semantics of OPS.md. Accumulation is in Python float (f64) except matmul,
  which accumulates in f32 to match eager bit-for-bit.
* ``use_c=True``: conv2d/conv2d_fused, matmul/matmul_fused and both pools go to the fp32
  C kernels in ``mcugrad._kernels`` -- the same ones the eager ops use; everything else
  (elementwise, transpose, pad, softmax, batchnorm) stays in Python. The C kernels
  accumulate in f32, so results differ from the Python path by float rounding order only.

  Per-image wall time of the optimized graphs, single process, trained weights
  (results/weights/*.mcg), this host (Apple silicon, clang -O2)::

      graph              batch   use_c=False   use_c=True   speedup
      mnist_cnn              1      321.7 ms      8.55 ms      38x
      mnist_cnn             50      312.3 ms      7.69 ms      41x
      cifar_mobilenet        1     2104.5 ms     14.98 ms     140x
      cifar_mobilenet       50     1933.8 ms     12.64 ms     153x

  Deviation between the two paths on the same graphs and real test images::

      mnist_cnn        1000 images   max |c - py| = 7.6e-06   argmax agree 1000/1000
      cifar_mobilenet   200 images   max |c - py| = 4.8e-06   argmax agree  200/200

  (logits reach 30.6 and 15.5 respectively, so that is ~2e-7 of full scale; the worst
  *elementwise* relative error, 1.3e-3, is on a logit that is itself near zero.)
  Because no argmax moves, any accuracy/argmax-based benchmark may opt in; anything
  claiming bit-identity against eager fp32 must not.

  Falls back to the Python op when the C library does not load, or when a conv mixes
  layouts (e.g. NCHW activations with OHWI weights), so ``use_c=True`` is always safe.
"""
from __future__ import annotations

import array
import math

from mcugrad import _kernels as K

from .nodes import Graph, Node, broadcast_shape, conv_out_hw, nchw_dims, prod, weight_dims

_c_ok: bool | None = None  # cached _kernels.available(); None = not yet probed


def c_available() -> bool:
    global _c_ok
    if _c_ok is None:
        _c_ok = K.available()
    return _c_ok


def run(graph: Graph, inputs: dict, use_c: bool = False) -> dict:
    env = {k: (c.data, c.shape) for k, c in graph.consts.items()}
    env.update({k: (v[0], tuple(v[1])) for k, v in inputs.items()})
    for n in graph.nodes:
        for name, res in zip(n.outputs, eval_node(graph, n, env, use_c)):
            env[name] = res
    return {o: env[o] for o in graph.outputs}


def eval_node(graph: Graph, node: Node, env: dict,
              use_c: bool = False) -> list[tuple[array.array, tuple[int, ...]]]:
    args = [env[i] for i in node.inputs]
    v = graph.values.get(node.inputs[0])
    layout = v.layout if v else None
    res = None
    if use_c and node.op in _C_OPS and c_available():
        res = _C_OPS[node.op](args, node.attrs, layout)  # None = unsupported, use Python
    if res is None:
        res = _OPS[node.op](args, node.attrs, layout)
    data, shape = res
    if not (isinstance(data, array.array) and data.typecode == "f"):
        data = array.array("f", data)
    return [(data, tuple(shape))]


# ---- C dispatch -------------------------------------------------------------
def _fbuf(data) -> array.array:
    return data if isinstance(data, array.array) and data.typecode == "f" else array.array("f", data)


def _empty(n: int) -> array.array:
    return array.array("f", bytes(4 * n))


def _c_dims(N, C, H, W, layout):
    """Dims in the order the C ABI expects: NCHW -> N,C,H,W; NHWC -> N,H,W,C."""
    return (N, C, H, W) if layout == "NCHW" else (N, H, W, C)


def _c_conv2d(args, a, _):
    (x, xs), (w, ws) = args[0], args[1]
    layout, wl = a.get("layout", "NCHW"), a.get("weight_layout", "OIHW")
    if (layout, wl) not in (("NCHW", "OIHW"), ("NHWC", "OHWI")):
        return None  # the C conv reads weights in the activation layout's companion order
    sh, sw = a.get("stride", (1, 1))
    ph, pw = a.get("pad", (0, 0))
    N, C, H, W = nchw_dims(xs, layout)
    O, _cin_g, kh, kw = weight_dims(ws, wl)
    OH, OW = conv_out_hw(H, W, kh, kw, (sh, sw), (ph, pw))
    b = _fbuf(args[2][0]) if len(args) > 2 else _empty(O)  # zero bias == no bias, exactly
    y = _empty(N * O * OH * OW)
    getattr(K, f"conv2d_{layout.lower()}_fused")(
        _fbuf(x), _fbuf(w), b, y, *_c_dims(N, C, H, W, layout), O, kh, kw,
        sh, sw, ph, pw, a.get("groups", 1), int(bool(a.get("has_relu"))))
    return y, _out_shape4(N, O, OH, OW, layout)


def _c_matmul(args, a, _):
    (x, xs), (w, ws) = args[0], args[1]
    b = args[2][0] if len(args) > 2 else None
    rows, k = xs
    m = ws[1]
    y = _empty(rows * m)
    K.matmul(_fbuf(x), _fbuf(w), y, rows, k, m, 0, 0, 0)
    relu = a.get("has_relu")
    if b is not None or relu:  # rows*m is tiny (a classifier head); no kernel of its own
        for i in range(rows * m):
            v = y[i] + b[i % m] if b is not None else y[i]
            y[i] = max(v, 0.0) if relu else v
    return y, (rows, m)


def _c_pool(is_max):
    def f(args, a, _):
        (x, xs), = args
        layout = a.get("layout", "NCHW")
        kh, kw = a["kernel"]
        sh, sw = a.get("stride", a["kernel"])
        ph, pw = a.get("pad", (0, 0))
        N, C, H, W = nchw_dims(xs, layout)
        OH, OW = conv_out_hw(H, W, kh, kw, (sh, sw), (ph, pw))
        n = N * C * OH * OW
        y = _empty(n)
        dims = (*_c_dims(N, C, H, W, layout), kh, kw, sh, sw, ph, pw)
        if is_max:
            getattr(K, f"maxpool2d_{layout.lower()}")(_fbuf(x), y, array.array("i", [0]) * n, *dims)
        else:  # count_include_pad like the Python path, but summed in f32
            getattr(K, f"avgpool2d_{layout.lower()}")(_fbuf(x), y, *dims)
        return y, _out_shape4(N, C, OH, OW, layout)

    return f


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
        relu = (lambda v: max(v, 0.0)) if a.get("has_relu") else (lambda v: v)
        os_ = broadcast_shape(xs, ys)
        if tuple(xs) == tuple(ys):
            return [relu(f(p, q)) for p, q in zip(x, y)], os_

        def bstrides(sh):
            sh = (1,) * (len(os_) - len(sh)) + tuple(sh)
            return [0 if d == 1 else s for d, s in zip(sh, _strides(sh))]

        sx, sy = bstrides(xs), bstrides(ys)
        out = []
        for i in range(prod(os_)):
            idx = _unravel(i, os_)
            out.append(relu(f(x[sum(k * s for k, s in zip(idx, sx))], y[sum(k * s for k, s in zip(idx, sy))])))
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


_C_OPS = {
    "conv2d": _c_conv2d,
    "conv2d_fused": _c_conv2d,
    "matmul": _c_matmul,
    "matmul_fused": _c_matmul,
    "maxpool2d": _c_pool(True),
    "avgpool2d": _c_pool(False),
}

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
