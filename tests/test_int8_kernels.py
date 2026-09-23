"""Byte-for-byte equivalence of the C int8 kernels (via ctypes) and the Python simulator."""
import random
from array import array
from fractions import Fraction

import pytest

from mcugrad.quant import int8ops as py

C = py.load_c()
ZPS = [-128, -127, -1, 0, 1, 127]


def rs8(rng, n):
    return array("b", [rng.randint(-128, 127) for _ in range(n)])


def rmult(rng, n):
    return array("i", [rng.randint(1 << 30, (1 << 31) - 1) for _ in range(n)])


def rshift(rng, n):
    return array("i", [rng.randint(-14, 3) for _ in range(n)])


def act_range(rng, y_zp):
    return (y_zp, 127) if rng.random() < 0.5 else (-128, 127)  # fused relu or none


def round_half_away(fr: Fraction) -> int:
    q = abs(fr)
    r = int(q) + (1 if q - int(q) >= Fraction(1, 2) else 0)
    return r if fr >= 0 else -r


def requant_exact(acc, mult, shift):
    ls, rs = max(shift, 0), max(-shift, 0)
    a = py._wrap32(acc << ls)
    if a == py.INT32_MIN and mult == py.INT32_MIN:
        hi = py.INT32_MAX
    else:
        hi = (a * mult + (1 << 30)) >> 31  # floor((a*b + 2^30) / 2^31): round half up
    return round_half_away(Fraction(hi, 1 << rs))


def test_requant_matches_exact_bigint_reference_and_c():
    rng = random.Random(1)
    cases = [(a, m, s) for a in (py.INT32_MIN, py.INT32_MAX, -1, 0, 1, 1 << 30, -(1 << 30))
             for m in (py.INT32_MIN, py.INT32_MAX, 1 << 30, 1) for s in (-31, -3, 0, 2)]
    cases += [(rng.randint(py.INT32_MIN, py.INT32_MAX), rng.randint(py.INT32_MIN, py.INT32_MAX),
               rng.randint(-31, 5)) for _ in range(20000)]
    # half-way ties for both rounding stages
    cases += [(k * (1 << 24), 1 << 30, -8) for k in range(-40, 40)]
    cases += [(k, 1 << 30, 0) for k in range(-40, 40)]
    for acc, mult, shift in cases:
        want = requant_exact(acc, mult, shift)
        assert py.requant(acc, mult, shift) == want, (acc, mult, shift)
        assert C.requant(acc, mult, shift) == want, (acc, mult, shift)


def test_quantize_multiplier():
    assert py.quantize_multiplier(0.0) == (0, 0)
    assert py.quantize_multiplier(0.5) == (1 << 30, 0)
    assert py.quantize_multiplier(1.0) == (1 << 30, 1)
    assert py.quantize_multiplier(0.25) == (1 << 30, -1)
    # TFLite double-rounding path: no shift>30 clamp (only TFLITE_SINGLE_ROUNDING has one)
    assert py.quantize_multiplier(2.0**35) == (1 << 30, 36)
    assert py.quantize_multiplier(1e-12) == (0, 0)
    for real in (0.0031, 0.7, 1.9, 123.4, 1e-6):
        m, s = py.quantize_multiplier(real)
        assert (1 << 30) <= m <= (1 << 31) - 1
        assert abs(m * 2.0 ** (s - 31) - real) / real < 1e-8


@pytest.mark.parametrize("seed", range(8))
def test_conv2d(seed):
    rng = random.Random(100 + seed)
    N, H, W = 1, rng.randint(3, 6), rng.randint(3, 6)
    depthwise = seed % 2 == 1
    C_ = rng.choice([2, 3, 4])
    O = C_ if depthwise else rng.choice([1, 3, 5])
    groups = C_ if depthwise else 1
    KH, KW = rng.choice([1, 3]), rng.choice([1, 3])
    S = rng.choice([1, 2])
    P = rng.choice([0, 1])
    if H + 2 * P < KH or W + 2 * P < KW:
        KH = KW = 1
    x_zp, y_zp = rng.choice(ZPS), rng.choice(ZPS)
    amin, amax = act_range(rng, y_zp)
    x, w = rs8(rng, N * H * W * C_), rs8(rng, O * KH * KW * (C_ // groups))
    bias = array("i", [rng.randint(-5000, 5000) for _ in range(O)])
    mult, shift = rmult(rng, O), rshift(rng, O)
    args = (x, N, H, W, C_, w, O, KH, KW, bias, S, S, P, P, groups, x_zp, y_zp, mult, shift, amin, amax)
    a, b = py.conv2d_nhwc_s8(*args), C.conv2d_nhwc_s8(*args)
    assert bytes(a) == bytes(b)


@pytest.mark.parametrize("seed", range(6))
def test_fc(seed):
    rng = random.Random(200 + seed)
    N, K, M = rng.randint(1, 3), rng.randint(1, 40), rng.randint(1, 10)
    x_zp, y_zp = rng.choice(ZPS), rng.choice(ZPS)
    amin, amax = act_range(rng, y_zp)
    args = (rs8(rng, N * K), N, K, rs8(rng, M * K), M, array("i", [rng.randint(-9000, 9000) for _ in range(M)]),
            x_zp, y_zp, rmult(rng, M), rshift(rng, M), amin, amax)
    assert bytes(py.fc_s8(*args)) == bytes(C.fc_s8(*args))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("kind", ["maxpool2d_nhwc_s8", "avgpool2d_nhwc_s8"])
def test_pool(kind, seed):
    rng = random.Random(300 + seed)
    N, H, W, C_ = 1, rng.randint(3, 7), rng.randint(3, 7), rng.randint(1, 4)
    K, S, P = rng.choice([2, 3]), rng.choice([1, 2]), rng.choice([0, 1])
    amin, amax = rng.choice([(-128, 127), (rng.choice(ZPS), 127), (-20, 20)])
    args = (rs8(rng, N * H * W * C_), N, H, W, C_, K, K, S, S, P, P, amin, amax)
    assert bytes(getattr(py, kind)(*args)) == bytes(getattr(C, kind)(*args))


def test_avgpool_rounding_is_half_away_from_zero():
    # window [-1, -2] -> -1.5 -> -2 ; [1, 2] -> 1.5 -> 2
    for vals, want in (([-1, -2], -2), ([1, 2], 2), ([-1, 0], -1), ([1, 0], 1)):
        x = array("b", vals)
        for impl in (py, C):
            assert impl.avgpool2d_nhwc_s8(x, 1, 1, 2, 1, 1, 2, 1, 1, 0, 0, -128, 127)[0] == want


@pytest.mark.parametrize("seed", range(6))
def test_add(seed):
    rng = random.Random(400 + seed)
    n = rng.randint(1, 200)
    zps = [rng.choice(ZPS) for _ in range(3)]
    amin, amax = act_range(rng, zps[2])
    args = (n, rs8(rng, n), zps[0], rmult(rng, 1)[0], rng.randint(-3, 0),
            rs8(rng, n), zps[1], rmult(rng, 1)[0], rng.randint(-3, 0),
            zps[2], rmult(rng, 1)[0], rng.randint(-22, -16), amin, amax)
    assert bytes(py.add_s8(*args)) == bytes(C.add_s8(*args))


@pytest.mark.parametrize("seed", range(6))
def test_softmax(seed):
    rng = random.Random(500 + seed)
    N, C_ = rng.randint(1, 3), rng.randint(1, 20)
    lut = py.softmax_exp_lut(rng.choice([0.01, 0.05, 0.2, 1.0]), bits=rng.choice([10, 16, 23]))
    x = rs8(rng, N * C_)
    a, b = py.softmax_s8(x, N, C_, lut), C.softmax_s8(x, N, C_, lut)
    assert bytes(a) == bytes(b)
    for n in range(N):  # probabilities sum to ~1 in 1/256 units
        assert abs(sum(v + 128 for v in a[n * C_:(n + 1) * C_]) - 256) <= C_


@pytest.mark.parametrize("seed", range(4))
def test_pad_and_transpose(seed):
    rng = random.Random(600 + seed)
    N, H, W, C_ = rng.randint(1, 2), rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 4)
    x = rs8(rng, N * H * W * C_)
    pads = [rng.randint(0, 2) for _ in range(4)]
    zp = rng.choice(ZPS)
    assert bytes(py.pad_s8(x, N, H, W, C_, *pads, zp)) == bytes(C.pad_s8(x, N, H, W, C_, *pads, zp))
    assert bytes(py.transpose_nchw_to_nhwc_s8(x, N, C_, H, W)) == bytes(C.transpose_nchw_to_nhwc_s8(x, N, C_, H, W))
    # transpose is a real permutation: NCHW element (n,c,h,w) lands at NHWC (n,h,w,c)
    t = py.transpose_nchw_to_nhwc_s8(x, N, C_, H, W)
    assert t[((0 * H + 0) * W + 0) * C_ + (C_ - 1)] == x[((0 * C_ + C_ - 1) * H + 0) * W + 0]


@pytest.mark.parametrize("seed", range(6))
def test_affine(seed):
    """Unfused bias_add / relu kernel: per-channel requant of a flat tensor."""
    rng = random.Random(700 + seed)
    C_ = rng.choice([1, 3, 8, 16])
    n = C_ * rng.randint(1, 60)
    x_zp, y_zp = rng.choice(ZPS), rng.choice(ZPS)
    # relu is act_min == y_zp; bias_add is act_min == -128 with a non-zero bias
    relu = seed % 2 == 0
    amin = y_zp if relu else -128
    bias = array("i", [0] * C_ if relu else [rng.randint(-400, 400) for _ in range(C_)])
    args = (rs8(rng, n), n, C_, bias, x_zp, y_zp, rmult(rng, C_), rshift(rng, C_), amin, 127)
    assert bytes(py.affine_s8(*args)) == bytes(C.affine_s8(*args))


def test_affine_edge_cases():
    """Saturation at both ends, extreme shifts, act_min == y_zp, and the i % C channel walk."""
    x = array("b", [-128, -1, 0, 1, 127] * 3)
    cases = [
        # (C, bias, mult, shift, x_zp, y_zp, act_min, act_max)
        (5, [0] * 5, [1 << 30] * 5, [1] * 5, 0, 0, -128, 127),            # scale 1.0, saturates
        (5, [1 << 20] * 5, [1 << 30] * 5, [0] * 5, -128, 127, -128, 127),  # bias saturates high
        (5, [-(1 << 20)] * 5, [py.INT32_MAX] * 5, [-31] * 5, 127, -128, -128, 127),
        (3, [7, -7, 0], [1 << 30, 1 << 30, 1], [-14, 3, 0], 1, -5, -5, 127),  # act_min=y_zp
        (1, [0], [0], [0], 0, 0, -128, 127),                               # mult 0 -> all y_zp
    ]
    for C_, bias, mult, shift, x_zp, y_zp, amin, amax in cases:
        args = (x[:C_ * 3], C_ * 3, C_, array("i", bias), x_zp, y_zp,
                array("i", mult), array("i", shift), amin, amax)
        a, b = py.affine_s8(*args), C.affine_s8(*args)
        assert bytes(a) == bytes(b), (C_, bias, mult, shift)
        assert all(amin <= v <= amax for v in a)
