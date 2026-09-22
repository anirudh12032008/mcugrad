"""Better-than-greedy heuristics and the theoretical lower bound."""

from __future__ import annotations

import random

from .greedy import place, size_desc
from .liveness import Buffer, Plan, align_up


def lower_bound(buffers: list[Buffer], alignment: int = 16) -> int:
    """Max over op indices of the sum of (aligned) live sizes. Peak occurs at some first_use."""
    return max(
        (
            sum(align_up(b.size, alignment) for b in buffers if b.first_use <= t <= b.last_use)
            for t in {b.first_use for b in buffers}
        ),
        default=0,
    )


def no_planner(buffers: list[Buffer], alignment: int = 16) -> Plan:
    """Ablation baseline: one dedicated slot per tensor, nothing reused. Peak = sum of sizes."""
    p = Plan(alignment=alignment)
    for b in buffers:
        p.offsets[b.name] = p.peak
        p.peak += align_up(b.size, alignment)
    return p


def best_fit_by_lifetime(buffers: list[Buffer], alignment: int = 16) -> Plan:
    return place(size_desc(buffers), alignment, best_fit=True)


def hill_climb(buffers: list[Buffer], alignment: int = 16, iters: int = 2000, seed: int = 0) -> Plan:
    """Start from greedy order; random swaps in processing order, keep if peak does not get worse."""
    rng = random.Random(seed)
    order = size_desc(buffers)
    best = place(order, alignment)
    bound = lower_bound(buffers, alignment)
    n = len(order)
    for _ in range(iters):
        if n < 2 or best.peak <= bound:
            break
        i, j = rng.sample(range(n), 2)
        order[i], order[j] = order[j], order[i]
        cand = place(order, alignment)
        if cand.peak <= best.peak:  # accept ties: lets the walk cross plateaus
            best = cand
        else:
            order[i], order[j] = order[j], order[i]
    return best
