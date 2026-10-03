"""The fast fp32 training paths must not change a single bit.

* conv2d C kernels (loops reordered for speed) vs digests of the previous single-loop kernel
  (commit 20af5bf): same per-element fmaf chain order => same bytes.
* BatchNorm / relu / add / grad accumulation / SGD / avgpool-forward C paths vs the pure-Python
  code they replace (USE_C=False): same f64 expressions => same bytes, so committed training
  logs stay reproducible.
"""
from __future__ import annotations

import array
import hashlib
import random
import sys

import pytest

import mcugrad
from mcugrad import _kernels, models, ops, optim
from mcugrad.ops import conv, elementwise, norm, pool
from mcugrad.tensor import Tensor

pytestmark = pytest.mark.skipif(not _kernels.available(), reason="C kernels not built")

# (layout, N, C, H, W, O, K, stride, pad, groups) -> sha256[:16] of y|dx|dw bytes, produced by
# the pre-optimisation kernels.c (20af5bf) with the inputs from _conv_inputs().
CONV_CASES = [
    ("NCHW", 2, 3, 9, 7, 4, 3, 1, 1, 1),
    ("NCHW", 2, 4, 8, 8, 6, 3, 2, 1, 2),
    ("NCHW", 1, 4, 7, 9, 4, 3, 2, 0, 4),
    ("NCHW", 2, 5, 6, 6, 3, 1, 1, 0, 1),
    ("NHWC", 2, 3, 9, 7, 4, 3, 1, 1, 1),
    ("NHWC", 2, 4, 8, 8, 6, 3, 2, 1, 2),
    ("NHWC", 1, 4, 7, 9, 4, 3, 2, 1, 4),
    ("NHWC", 2, 5, 6, 6, 8, 1, 2, 0, 1),
    ("NHWC", 1, 6, 5, 5, 6, 5, 1, 2, 3),
]
CONV_DIGESTS: dict = {}  # filled below


def _conv_inputs(case):
    layout, N, C, H, W, O, K, S, P, G = case
    rng = random.Random(str(case))
    OH, OW = conv.out_hw(H, W, K, K, S, S, P, P)
    f = lambda n: array.array("f", [rng.uniform(-1, 1) for _ in range(n)])  # noqa: E731
    return f(N * C * H * W), f(O * (C // G) * K * K), f(N * O * OH * OW)


def conv_digest(case) -> str:
    layout, N, C, H, W, O, K, S, P, G = case
    x, w, dy = _conv_inputs(case)
    dims = (N, C, H, W, O, K, K, S, S, P, P, G, layout)
    h = hashlib.sha256()
    for out in (conv.conv2d_forward(x, w, *dims), conv.conv2d_backward_x(dy, w, *dims),
                conv.conv2d_backward_w(dy, x, *dims)):
        h.update(out.tobytes())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("case", CONV_CASES)
def test_conv_kernels_match_previous_kernel_bits(case):
    assert conv.use_c(True)
    assert conv_digest(case) == CONV_DIGESTS[case]


def _train_bytes(build, layout, shape, use_c: bool, steps=2, opt="sgd") -> bytes:
    mods = (norm, elementwise, optim)
    for m in mods:
        m.USE_C = use_c
    try:
        mcugrad.seed(0)
        model = build(layout=layout)
        opt = (optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4) if opt == "adam"
               else optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4))
        rng = random.Random(1)
        out = bytearray()
        for _ in range(steps):
            x = Tensor(array.array("f", [rng.gauss(0, 1) for _ in range(_prod(shape))]), shape,
                       layout=layout)
            labels = [rng.randrange(10) for _ in range(shape[0])]
            loss = ops.cross_entropy(model(x), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            out += loss.data.tobytes()
        model.eval()
        out += model(x).data.tobytes()
        for p in model.parameters():
            out += p.data.tobytes()
        for _, b in models.State(model).named_buffers():
            out += b.data.tobytes()
        return bytes(out)
    finally:
        for m in mods:
            m.USE_C = True


def _prod(s):
    n = 1
    for d in s:
        n *= d
    return n


@pytest.mark.skipif(sys.version_info < (3, 12), reason="C BN mirrors 3.12+ compensated sum()")
@pytest.mark.parametrize("name,layout,shape", [
    ("mnist", "NCHW", (4, 1, 28, 28)),
    ("cifar10", "NHWC", (3, 32, 32, 3)),
    ("cifar10_resnet", "NHWC", (2, 32, 32, 3)),
    ("cifar10_resnet", "NCHW", (2, 3, 32, 32)),
])
def test_training_steps_bit_identical_to_python_paths(name, layout, shape):
    build = models.MODELS[name][1]
    assert _train_bytes(build, layout, shape, True) == _train_bytes(build, layout, shape, False)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="C BN mirrors 3.12+ compensated sum()")
@pytest.mark.parametrize("name,layout,shape", [
    ("mnist", "NCHW", (4, 1, 28, 28)),
    ("cifar10", "NHWC", (2, 32, 32, 3)),
])
def test_adam_training_steps_bit_identical_to_python_paths(name, layout, shape):
    build = models.MODELS[name][1]
    c = _train_bytes(build, layout, shape, True, steps=3, opt="adam")
    assert c == _train_bytes(build, layout, shape, False, steps=3, opt="adam")


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_bn_stats_c_matches_python_where_pow_differs_from_mul(layout):
    """var uses Python's (x-mu)**2 = libm pow(d, 2.0), not d*d; this input has d values where
    the two differ, so a d*d kernel would fail here."""
    rng = random.Random(7)
    N, C, H, W = 4, 3, 32, 32  # ~0.1% of d have pow(d, 2) != d*d on macOS libm
    x = array.array("f", [rng.gauss(0.3, 2.0) for _ in range(N * C * H * W)])
    c = norm.batchnorm2d_stats(x, N, C, H, W, layout)
    norm.USE_C = False
    try:
        py = norm.batchnorm2d_stats(x, N, C, H, W, layout)
    finally:
        norm.USE_C = True
    assert [a.tobytes() for a in c] == [a.tobytes() for a in py]
    mu = [sum(x[i] for i in pos) / (N * H * W) for pos in norm._positions(N, C, H, W, layout)]
    sq = [(x[i] - mu[k]) for k, pos in enumerate(norm._positions(N, C, H, W, layout)) for i in pos]
    if not any(d ** 2 != d * d for d in sq):
        pytest.skip("libm pow(d, 2) == d*d for every d here: nothing to distinguish")


def test_transpose2d_fast_path_matches_index_map():
    random.seed(5)
    a = Tensor.rand((7, 5), requires_grad=True)
    y = ops.transpose(a, (1, 0))
    assert list(y.data) == [a.data[i * 5 + j] for j in range(5) for i in range(7)]
    g = array.array("f", [random.uniform(-1, 1) for _ in range(35)])
    y.backward(g)
    assert list(a.grad.data) == [g[j * 7 + i] for i in range(7) for j in range(5)]


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_avgpool_forward_c_matches_python(layout):
    random.seed(3)
    x = Tensor.rand((2, 5, 7, 6) if layout == "NCHW" else (2, 7, 6, 5), layout=layout)
    dims = pool._dims(x, 3, 2, 1)[0]
    c = pool.avgpool2d_forward(x.data, *dims)
    pool.USE_C = False
    try:
        py = pool.avgpool2d_forward(x.data, *dims)
    finally:
        pool.USE_C = True
    assert c.tobytes() == py.tobytes()


CONV_DIGESTS.update({
    ('NCHW', 2, 3, 9, 7, 4, 3, 1, 1, 1): '8e956723c7be4e7a',
    ('NCHW', 2, 4, 8, 8, 6, 3, 2, 1, 2): '91464cd82eaeb974',
    ('NCHW', 1, 4, 7, 9, 4, 3, 2, 0, 4): 'bedadb8e209f3aa5',
    ('NCHW', 2, 5, 6, 6, 3, 1, 1, 0, 1): '2ec7dc6eaae03e71',
    ('NHWC', 2, 3, 9, 7, 4, 3, 1, 1, 1): '6cbfca9c49297a1c',
    ('NHWC', 2, 4, 8, 8, 6, 3, 2, 1, 2): '0fa964a0adea3baa',
    ('NHWC', 1, 4, 7, 9, 4, 3, 2, 1, 4): '48f3e21d4ce2c748',
    ('NHWC', 2, 5, 6, 6, 8, 1, 2, 0, 1): '6052584485adbe84',
    ('NHWC', 1, 6, 5, 5, 6, 5, 1, 2, 3): 'd83b6509dd20a044',
})


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_bn_c_sums_like_python_sum(layout):
    """dbeta = sum(dy): [1e20, 1, -1e20] is 1.0 under 3.12+ compensated sum(), 0.0 summed plainly."""
    dy = array.array("f", [1e20, 1.0, -1e20, 3.0, 2.5e-8, -7.0])
    x = array.array("f", [0.5, -1.0, 2.0, 0.25, 1e-3, 4.0])
    stats = [norm.batchnorm2d_stats(x, 1, 1, 2, 3, layout)]
    out = [norm.batchnorm2d_backward(dy, x, array.array("f", [1.5]), *stats[0], 1e-5,
                                     1, 1, 2, 3, layout, True)]
    norm.USE_C = False
    try:
        stats.append(norm.batchnorm2d_stats(x, 1, 1, 2, 3, layout))
        out.append(norm.batchnorm2d_backward(dy, x, array.array("f", [1.5]), *stats[1], 1e-5,
                                             1, 1, 2, 3, layout, True))
    finally:
        norm.USE_C = True
    assert [a.tobytes() for a in stats[0]] == [a.tobytes() for a in stats[1]]
    assert [a.tobytes() for a in out[0]] == [a.tobytes() for a in out[1]]
