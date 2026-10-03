import random
import re
import xml.etree.ElementTree as ET

import pytest

from mcugrad.planner import (
    STRATEGIES,
    Buffer,
    Plan,
    check_plan,
    compare,
    intervals_from_uses,
    lower_bound,
    plan,
    render_ascii,
    render_svg,
)
from mcugrad.planner.liveness import align_up

ALIGN = 16


def random_buffers(seed: int, n: int = 40) -> list[Buffer]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        first = rng.randint(0, 50)
        out.append(Buffer(f"b{i}", rng.randint(1, 8000), first, first + rng.randint(0, 12)))
    return out


def cnn_chain() -> list[Buffer]:
    # op i consumes act_{i-1}, produces act_i; adjacent activations overlap, nothing else does.
    sizes = [3072, 16384, 8192, 4096, 2048, 512, 40]
    return [Buffer(f"act{i}", s, i, i + 1) for i, s in enumerate(sizes)]


CNN_OPTIMAL = 16384 + 8192  # largest adjacent pair (all sizes already 16-aligned)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_random_plans_valid(seed, strategy):
    bufs = random_buffers(seed)
    p = plan(bufs, strategy, ALIGN)
    check_plan(bufs, p)
    assert p.peak >= lower_bound(bufs, ALIGN)
    assert p.peak % ALIGN == 0
    assert all(off % ALIGN == 0 for off in p.offsets.values())


@pytest.mark.parametrize("seed", range(8))
def test_hill_climb_never_worse_than_greedy(seed):
    bufs = random_buffers(seed)
    assert plan(bufs, "hill_climb").peak <= plan(bufs, "greedy").peak


def test_cnn_chain_known_optimum():
    bufs = cnn_chain()
    peaks = compare(bufs)
    assert peaks["lower_bound"] == CNN_OPTIMAL
    assert peaks["hill_climb"] == CNN_OPTIMAL
    assert peaks["greedy"] >= CNN_OPTIMAL
    assert peaks["hill_climb"] <= peaks["greedy"]


@pytest.mark.parametrize("seed", range(4))
def test_no_planner_is_the_unshared_baseline(seed):
    """The ablation baseline: one slot per tensor, so peak = sum of aligned sizes and it is
    never better than a real strategy."""
    bufs = random_buffers(seed)
    p = plan(bufs, "no_planner", ALIGN)
    assert p.peak == sum(align_up(b.size, ALIGN) for b in bufs)
    assert p.peak >= plan(bufs, "hill_climb", ALIGN).peak
    assert len(set(p.offsets.values())) == len(bufs)  # nothing shares an offset


def test_alignment_rounds_up():
    bufs = [Buffer("a", 1, 0, 0), Buffer("b", 1, 0, 0), Buffer("c", 17, 0, 0)]
    p = plan(bufs, "greedy", 32)
    assert p.peak == 96
    assert sorted(p.offsets.values()) == [0, 32, 64]
    assert lower_bound(bufs, 32) == 96


def test_check_plan_detects_overlap():
    bufs = [Buffer("a", 64, 0, 3), Buffer("b", 64, 2, 5)]
    good = plan(bufs)
    bad = type(good)(offsets={"a": 0, "b": 0}, peak=64, alignment=16)
    with pytest.raises(ValueError, match="overlap"):
        check_plan(bufs, bad)
    bad2 = type(good)(offsets={"a": 8, "b": 64}, peak=128, alignment=16)
    with pytest.raises(ValueError, match="aligned"):
        check_plan(bufs, bad2)


def test_intervals_from_uses():
    bufs = intervals_from_uses(
        producers={"x": 0, "y": 1, "z": 3},
        consumers={"x": [1, 2], "y": [3]},
        sizes={"x": 10, "y": 20, "z": 30},
    )
    assert {b.name: (b.first_use, b.last_use) for b in bufs} == {"x": (0, 2), "y": (1, 3), "z": (3, 3)}
    with pytest.raises(ValueError):
        intervals_from_uses({"x": 5}, {"x": [2]}, {"x": 1})


def test_unknown_strategy():
    with pytest.raises(ValueError):
        plan(cnn_chain(), "magic")


def test_render_diagrams():
    bufs = cnn_chain()
    p = plan(bufs, "hill_climb")
    txt = render_ascii(bufs, p, width=80)
    assert "act1" in txt and all(len(line) <= 80 for line in txt.splitlines())
    svg = render_svg(bufs, p)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert len(root.findall("{http://www.w3.org/2000/svg}rect")) == len(bufs) + 1
    render_ascii([], p)  # empty input must not crash


# The two straight-line target networks (and cifar_resnet_tiny, see results/planner.csv) all
# let every strategy hit the liveness lower bound, so these hand-built sets are the ones that
# actually separate greedy / best_fit / hill_climb.
def separating_buffers() -> list[Buffer]:
    """Found by search over small random lifetime sets; the three strategies give three peaks."""
    return [Buffer(n, s, f, l) for n, s, f, l in (
        ("b0", 640, 7, 8), ("b1", 208, 8, 12), ("b2", 320, 4, 5), ("b3", 608, 2, 7),
        ("b4", 320, 8, 12), ("b5", 384, 1, 4), ("b6", 176, 4, 7), ("b7", 608, 1, 1),
        ("b8", 464, 1, 2))]


def residual_buffers() -> list[Buffer]:
    """Skip-connection shape: each block's skip stays live across its two convs (3 blocks)."""
    out = []
    for k, (skip, a, b) in enumerate(((384, 192, 416), (368, 432, 384), (336, 480, 272))):
        t = 3 * k
        out += [Buffer(f"skip{k}", skip, t, t + 3), Buffer(f"a{k}", a, t + 1, t + 2),
                Buffer(f"b{k}", b, t + 2, t + 3)]
    return out


def test_strategies_can_differ():
    peaks = compare(separating_buffers())
    assert (peaks["greedy"], peaks["best_fit"], peaks["hill_climb"]) == (2096, 2272, 1488)
    assert peaks["lower_bound"] == 1488  # hill_climb reaches the bound, the other two do not

    res = compare(residual_buffers())
    assert res["greedy"] == res["best_fit"] == 1520
    assert res["hill_climb"] == res["lower_bound"] == 1184


def pairwise_violations(bufs: list[Buffer], p: Plan) -> set[tuple[str, str]]:
    """Brute-force oracle: every (earlier, later) pair live at a common op index whose
    byte ranges [off, off + size) intersect."""
    out = set()
    for i, x in enumerate(bufs):
        for y in bufs[i + 1 :]:
            xo, yo = p.offsets[x.name], p.offsets[y.name]
            if (
                x.first_use <= y.last_use
                and y.first_use <= x.last_use
                and xo < yo + y.size
                and yo < xo + x.size
            ):
                out.add((x.name, y.name))
    return out


@pytest.mark.parametrize("seed", range(300))
def test_check_plan_matches_pairwise_oracle(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 30)
    bufs = []
    for i in range(n):
        first = rng.randint(0, 10)  # tight op range: shared lifetime endpoints are common
        size = rng.choice([0, 1, 16, 32, 48, rng.randint(1, 100)])
        bufs.append(Buffer(f"b{i}", size, first, first + rng.randint(0, 4)))
    kind = seed % 3
    if kind == 0:  # a real plan (valid), sometimes broken by moving one buffer onto another
        p = plan(bufs, rng.choice(sorted(STRATEGIES)), ALIGN)
        if rng.random() < 0.5 and n > 1:
            a, b = rng.sample(bufs, 2)
            p.offsets[a.name] = p.offsets[b.name]
    else:  # random aligned offsets in a small arena: many edge-touching byte ranges
        slots = rng.randint(1, max(1, n // kind))
        p = Plan(offsets={b.name: ALIGN * rng.randrange(slots) for b in bufs}, alignment=ALIGN)
    p.peak = align_up(max(p.offsets[b.name] + b.size for b in bufs), ALIGN)

    want = pairwise_violations(bufs, p)
    if not want:
        check_plan(bufs, p)
        return
    with pytest.raises(ValueError, match="overlap") as e:
        check_plan(bufs, p)
    assert tuple(re.findall(r"(b\d+) \[", str(e.value))) in want


def test_check_plan_endpoint_semantics():
    # lifetimes are closed: [0, 2] and [2, 4] share op 2
    shared = [Buffer("a", 16, 0, 2), Buffer("b", 16, 2, 4)]
    with pytest.raises(ValueError, match="overlap: a .* vs b"):
        check_plan(shared, Plan(offsets={"a": 0, "b": 0}, peak=16))
    check_plan([Buffer("a", 16, 0, 1), Buffer("b", 16, 2, 4)], Plan({"a": 0, "b": 0}, 16))
    # byte ranges are half-open: [0, 16) and [16, 32) touch but do not overlap
    check_plan(shared, Plan(offsets={"a": 0, "b": 16}, peak=32))
    # a zero-size buffer conflicts only when strictly inside another's range
    z = [Buffer("a", 32, 0, 4), Buffer("z", 0, 1, 1)]
    check_plan(z, Plan(offsets={"a": 0, "z": 0}, peak=32))
    check_plan(z, Plan(offsets={"a": 0, "z": 32}, peak=32))
    with pytest.raises(ValueError, match="overlap"):
        check_plan(z, Plan(offsets={"a": 0, "z": 16}, peak=32))
