"""CUDA backend, fp32 path (gpu-m2): every kernel vs ir.interp under the fixed §5 bound.

Runs on the host shim here (model.cu compiled as C++) and on the GPU wherever nvcc exists
(target "auto"). docs/gpu-backend.md §5: |y - r| <= 1e-4*|r| + 1e-4*max|r|.
"""
import math
import random
import re
from array import array

import pytest

from mcugrad import models
from mcugrad.codegen.cuda import build, emit_cuda, run, with_batch
from mcugrad.ir import interp
from mcugrad.ir.nodes import Graph, Node, infer_shapes, prod
from mcugrad.ir.passes import optimize
from mcugrad.ir.trace import trace
from mcugrad.tensor import Tensor


def within(y, r):
    scale = max(abs(v) for v in r)
    return len(y) == len(r) and all(abs(p - q) <= 1e-4 * abs(q) + 1e-4 * scale for p, q in zip(y, r))


def rnd(n, s=1.0, seed=0):
    r = random.Random(seed * 7919 + n)
    return array("f", [r.gauss(0, s) for _ in range(n)])


def check(g: Graph, tmp_path, seed=0):
    x = rnd(prod(g.values[g.inputs[0]].shape), seed=seed)
    lib = build(emit_cuda(g), str(tmp_path))
    y = run(lib, x)
    lib.model_free()
    r = interp.run(g, {g.inputs[0]: (x, g.values[g.inputs[0]].shape)})[g.outputs[0]][0]
    assert within(y, r), max(abs(p - q) for p, q in zip(y, r))
    return y


def one_op(op, xshape, attrs=None, consts=(), layout="NHWC"):
    """graph: y = op(x, *consts); a const given as (shape, None) gets random data."""
    g = Graph(inputs=["x"], outputs=["y"])
    g.add_value("x", xshape, layout=layout if len(xshape) == 4 else None)
    ins = ["x"]
    for i, (shape, data) in enumerate(consts):
        g.add_const(f"c{i}", data if data is not None else rnd(prod(shape), seed=i + 1), shape)
        ins.append(f"c{i}")
    g.nodes.append(Node(op, ins, ["y"], attrs or {}))
    return infer_shapes(g)


CONV = dict(layout="NHWC", weight_layout="OHWI")


@pytest.mark.parametrize("groups,O,k,stride,pad", [
    (1, 5, 3, 1, 1), (1, 4, 1, 1, 0), (1, 3, 3, 2, 0), (2, 4, 3, 1, 1),   # dense, 1x1, strided, grouped
    (4, 4, 3, 1, 1), (4, 8, 3, 2, 1),                                       # depthwise, multiplier 2
])
def test_conv(tmp_path, groups, O, k, stride, pad):
    C = 4
    g = one_op("conv2d", (2, 7, 6, C), {**CONV, "groups": groups, "stride": (stride, stride), "pad": (pad, pad)},
               [((O, k, k, C // groups), None)])
    check(g, tmp_path)


def test_conv_fused_bias_relu(tmp_path):
    g = one_op("conv2d_fused", (1, 6, 6, 3), {**CONV, "pad": (1, 1), "has_bias": True, "has_relu": True},
               [((4, 3, 3, 3), None), ((4,), None)])
    y = check(g, tmp_path)
    assert min(y) == 0.0


@pytest.mark.parametrize("op", ["matmul", "matmul_fused"])
def test_fc(tmp_path, op):
    attrs = {"has_bias": True, "has_relu": True} if op == "matmul_fused" else {}
    consts = [((37, 11), None)] + ([((11,), None)] if attrs else [])
    check(one_op(op, (3, 37), attrs, consts), tmp_path)


@pytest.mark.parametrize("op", ["maxpool2d", "avgpool2d"])
@pytest.mark.parametrize("k,s,p", [((2, 2), None, (0, 0)), ((3, 3), (2, 2), (1, 1)), ((3, 2), (1, 2), (1, 0))])
def test_pool(tmp_path, op, k, s, p):
    attrs = {"layout": "NHWC", "kernel": k, "pad": p, **({"stride": s} if s else {})}
    check(one_op(op, (2, 7, 5, 3), attrs), tmp_path)


def test_elementwise(tmp_path):
    check(one_op("relu", (2, 4, 4, 3)), tmp_path / "a")
    check(one_op("relu6", (2, 4, 4, 3)), tmp_path / "b")
    check(one_op("bias_add", (2, 4, 4, 3), {"axis": 3}, [((3,), None)]), tmp_path / "c")
    check(one_op("bias_add", (5, 7), {"axis": 1}, [((7,), None)]), tmp_path / "d")


def test_batchnorm_unfolded(tmp_path):
    var = array("f", [0.5, 1.5, 2.0])
    g = one_op("batchnorm", (2, 4, 4, 3), {"eps": 1e-5},
               [((3,), None), ((3,), None), ((3,), None), ((3,), var)])
    check(g, tmp_path)


@pytest.mark.parametrize("op", ["add", "mul"])
@pytest.mark.parametrize("bshape", [(2, 4, 5, 3), (3,), (1, 4, 1, 3), (2, 1, 1, 1)])
def test_binary_broadcast(tmp_path, op, bshape):
    g = one_op(op, (2, 4, 5, 3), {"has_relu": op == "add"}, [(bshape, None)])
    check(g, tmp_path)


def test_pad_transpose_softmax(tmp_path):
    check(one_op("pad", (1, 3, 4, 2), {"before": (0, 1, 2, 0), "after": (0, 2, 0, 1), "value": 0.5}), tmp_path / "a")
    check(one_op("transpose", (2, 3, 4, 5), {"perm": (0, 3, 1, 2)}), tmp_path / "b")
    check(one_op("transpose", (2, 3, 4, 5), {"perm": (2, 0, 3, 1)}), tmp_path / "c")
    check(one_op("softmax", (4, 10), {"axis": -1}), tmp_path / "d")
    check(one_op("softmax", (2, 3, 4, 5), {"axis": 1}), tmp_path / "e")  # non-last axis: strided rows


MODELS = [(models.mnist_cnn, (1, 1, 28, 28), "NCHW"), (models.cifar_mobilenet, (1, 32, 32, 3), "NHWC"),
          (models.cifar_resnet_tiny, (1, 32, 32, 3), "NHWC")]


@pytest.mark.parametrize("make,shape,layout", MODELS, ids=["mnist", "mobilenet", "resnet"])
def test_models(tmp_path, make, shape, layout):
    m = make()
    m.eval()
    g = optimize(trace(m, Tensor(rnd(math.prod(shape)), shape, layout=layout)))
    check(g, tmp_path)


def test_with_batch_is_per_sample(tmp_path):
    """A batch-3 build gives exactly the three batch-1 outputs: every sample is computed by its
    own threads in the same order, so the bits are identical, not merely close."""
    m = models.mnist_cnn()
    m.eval()
    shape = (1, 1, 28, 28)
    g1 = optimize(trace(m, Tensor(rnd(784), shape)))
    g3 = with_batch(g1, 3)
    lib1 = build(emit_cuda(g1), str(tmp_path / "b1"))
    lib3 = build(emit_cuda(g3), str(tmp_path / "b3"))
    xs = [rnd(784, seed=s) for s in range(3)]
    y3 = run(lib3, array("f", [v for x in xs for v in x]))
    assert list(y3) == [v for x in xs for v in run(lib1, x)]


@pytest.mark.parametrize("make,shape,layout", MODELS, ids=["mnist", "mobilenet", "resnet"])
def test_warning_free(tmp_path, make, shape, layout):
    """Decision D3: model.cu builds with zero warnings -- nvcc -Werror all-warnings on a GPU host,
    c++ -Wall -Wextra -Werror on the host shim -- for the fp32 build with every optimisation on."""
    from mcugrad.codegen.cuda.emit import OPTS
    m = make()
    m.eval()
    g = optimize(trace(m, Tensor(rnd(math.prod(shape)), shape, layout=layout)))
    build(emit_cuda(g, opts=OPTS), str(tmp_path), werror=True).model_free()


def test_no_allocation_in_inference_path():
    m = models.mnist_cnn()
    m.eval()
    g = optimize(trace(m, Tensor(rnd(784), (1, 1, 28, 28))))
    src = emit_cuda(g)["model.cu"]
    body = re.search(r"static int mg_enqueue_kernels\(void\)\n\{(.*?)\n\}", src, re.S).group(1)
    assert not re.search(r"malloc|calloc|\bnew\b|cudaMalloc|cudaFree", body)
    assert body.count("MG_LAUNCH(") == sum(n.op not in ("reshape", "flatten") for n in g.nodes)
