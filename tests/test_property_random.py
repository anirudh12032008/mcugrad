"""Seeded random property tests (stdlib random only): IR passes, planner, requant, .mcg round trip.
Random graphs come from bench/fuzz_codegen.generate. Failures found here are minimised into the
named regression tests at the bottom."""
from __future__ import annotations

import importlib
import math
import random
import sys
from array import array
from fractions import Fraction
from pathlib import Path

import pytest

from mcugrad import io as mio
from mcugrad.ir import interp
from mcugrad.ir.nodes import Graph
from mcugrad.ir.passes import PIPELINE
from mcugrad.ir.trace import trace
from mcugrad.planner import STRATEGIES, Buffer, Plan, check_plan, intervals_from_uses, plan
from mcugrad.quant import int8ops
from mcugrad.tensor import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
fz = importlib.import_module("fuzz_codegen")


# ---------------------------------------------------------------- (a) IR passes
def _close(a, b, rtol=1e-3):
    assert len(a) == len(b)
    s = 1e-6 + max(abs(v) for v in a)
    assert max(abs(p - q) for p, q in zip(a, b)) / s <= rtol


@pytest.mark.parametrize("seed", range(100, 160))
def test_each_pass_preserves_interp_and_validates(seed):
    model, shape, layout, _, _ = fz.generate(seed)
    r = random.Random(seed)
    x = array("f", [r.gauss(0, 1) for _ in range(math.prod(shape))])
    model.eval()
    g = trace(model, Tensor(x, shape, layout=layout))
    ref = interp.run(g, {g.inputs[0]: (x, shape)})[g.outputs[0]]
    for p in PIPELINE:
        g = p(g)
        g.validate()
        out = interp.run(g, {g.inputs[0]: (x, shape)})[g.outputs[0]]
        _close(ref[0], out[0])
        Graph.from_json(g.to_json()).validate()


# ---------------------------------------------------------------- (b) planner
def _random_buffers(r: random.Random) -> list[Buffer]:
    out = []
    for i in range(r.randint(1, 25)):
        f = r.randint(0, 15)
        out.append(Buffer(f"b{i}", r.randint(1, 500), f, f + r.randint(0, 8)))
    return out


@pytest.mark.parametrize("seed", range(60))
def test_planner_sound_all_strategies(seed):
    r = random.Random(seed)
    bufs = _random_buffers(r)
    al = r.choice([1, 4, 16, 32])
    for s in STRATEGIES:
        p = plan(bufs, s, al)  # plan() runs check_plan
        assert p.peak >= max(p.offsets[b.name] + b.size for b in bufs)
        for i, x in enumerate(bufs):  # independent brute-force overlap check
            for y in bufs[i + 1:]:
                if x.first_use <= y.last_use and y.first_use <= x.last_use:
                    xo, yo = p.offsets[x.name], p.offsets[y.name]
                    assert xo + x.size <= yo or yo + y.size <= xo, (s, x, y, p)


@pytest.mark.parametrize("seed", range(60))
def test_check_plan_agrees_with_bruteforce(seed):
    r = random.Random(seed)
    bufs = _random_buffers(r)
    offs = {b.name: r.randrange(0, 600, 4) for b in bufs}
    peak = max(offs[b.name] + b.size for b in bufs) + r.choice([0, 0, -1, 5])
    bad = peak < max(offs[b.name] + b.size for b in bufs) or any(
        x.first_use <= y.last_use and y.first_use <= x.last_use
        and offs[x.name] < offs[y.name] + y.size and offs[y.name] < offs[x.name] + x.size
        for i, x in enumerate(bufs) for y in bufs[i + 1:])
    try:
        check_plan(bufs, Plan(offs, peak, 4))
        ok = True
    except ValueError:
        ok = False
    assert ok == (not bad)


@pytest.mark.parametrize("seed", range(40))
def test_liveness_multi_consumer(seed):
    r = random.Random(seed)
    n = r.randint(2, 12)
    prod_ = {f"v{i}": i for i in range(n)}
    cons = {f"v{i}": sorted(r.sample(range(i, n + 3), r.randint(0, min(4, n + 3 - i)))) for i in range(n)}
    bufs = {b.name: b for b in intervals_from_uses(prod_, cons, {k: 8 for k in prod_})}
    for k, uses in cons.items():
        assert bufs[k].first_use == prod_[k]
        assert bufs[k].last_use == max(uses, default=prod_[k])


# ---------------------------------------------------------------- (c) requant vs exact reference
def _round_half_away(q: Fraction) -> int:
    return int(math.floor(abs(q) + Fraction(1, 2))) * (1 if q >= 0 else -1)


def _ref_requant(acc: int, mult: int, shift: int) -> int:
    """TFLite double rounding with exact rationals: srdhm rounds half up (gemmlowp nudge), rdbpot half away."""
    a = (acc << max(shift, 0))
    a = (a + 2**31) % 2**32 - 2**31  # int32 wrap of the left shift
    if a == -2**31 and mult == -2**31:
        h = 2**31 - 1
    else:
        h = math.floor(Fraction(a * mult, 2**31) + Fraction(1, 2))
    return _round_half_away(Fraction(h, 2 ** max(-shift, 0)))


def _edge(r):
    return r.choice([0, 1, -1, 2**31 - 1, -2**31, 2**30, -2**30, r.randint(-2**31, 2**31 - 1),
                     r.randint(-2**20, 2**20)])


@pytest.mark.parametrize("seed", range(20))
def test_requant_matches_exact_reference(seed):
    r = random.Random(seed)
    c = int8ops.load_c()
    for _ in range(1500):
        acc, mult = _edge(r), r.choice([_edge(r), r.randint(2**30, 2**31 - 1)])
        shift = r.randint(-31, 31) if r.random() < .7 else r.choice([-31, -30, 0, 1, 30, 31])
        want = _ref_requant(acc, mult, shift)
        assert int8ops.requant(acc, mult, shift) == want, (acc, mult, shift)
        assert c.requant(acc, mult, shift) == want, (acc, mult, shift)


@pytest.mark.parametrize("seed", range(10))
def test_quantize_multiplier_roundtrip(seed):
    r = random.Random(seed)
    for _ in range(500):
        real = 10 ** r.uniform(-9, 9)
        m, s = int8ops.quantize_multiplier(real)
        if m == 0:
            assert real < 2.0 ** -31
            continue
        assert 2**30 <= m < 2**31
        assert abs(m * 2.0 ** (s - 31) - real) <= real * 2.0 ** -30


# ---------------------------------------------------------------- (d) .mcg round trip
@pytest.mark.parametrize("seed", range(40))
def test_mcg_roundtrip(seed, tmp_path):
    r = random.Random(seed)
    tensors = {}
    for i in range(r.randint(0, 6)):
        shape = tuple(r.randint(0, 5) for _ in range(r.randint(0, 4)))
        n = math.prod(shape)
        tc = r.choice("fbi")
        if tc == "f":
            data = array("f", [r.choice([0.0, -0.0, 1e-38, 3e38, r.gauss(0, 1)]) for _ in range(n)])
        elif tc == "b":
            data = array("b", [r.randint(-128, 127) for _ in range(n)])
        else:
            data = array("i", [r.choice([-2**31, 2**31 - 1, r.randint(-9, 9)]) for _ in range(n)])
        tensors[f"t{i}.{r.choice(['w', 'b', 'ünï'])}"] = (data, shape)
    meta = {"seed": seed, "s": "aé", "n": [1, 2, {"k": None}]}
    p = str(tmp_path / "m.mcg")
    mio.save(p, tensors, meta)
    got, gmeta = mio.load(p)
    assert gmeta == meta and list(got) == list(tensors)
    for k, (d, s) in tensors.items():
        assert got[k][1] == s and got[k][0].typecode == d.typecode
        assert got[k][0].tobytes() == d.tobytes()
