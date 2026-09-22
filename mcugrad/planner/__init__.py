"""Static memory planner for a single fixed arena. Works on abstract Buffer lifetimes."""

from __future__ import annotations

from .greedy import greedy_by_size
from .heuristic import best_fit_by_lifetime, hill_climb, lower_bound, no_planner
from .liveness import Buffer, Plan, check_plan, intervals_from_uses
from .memmap import render_ascii, render_svg

STRATEGIES = {
    "greedy": greedy_by_size,
    "best_fit": best_fit_by_lifetime,
    "hill_climb": hill_climb,
    "no_planner": no_planner,
}


def plan(buffers: list[Buffer], strategy: str = "greedy", alignment: int = 16) -> Plan:
    try:
        fn = STRATEGIES[strategy]
    except KeyError:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}") from None
    p = fn(buffers, alignment)
    check_plan(buffers, p)
    return p


def compare(buffers: list[Buffer], alignment: int = 16) -> dict[str, int]:
    out = {s: plan(buffers, s, alignment).peak for s in STRATEGIES}
    out["lower_bound"] = lower_bound(buffers, alignment)
    return out


__all__ = [
    "Buffer",
    "Plan",
    "best_fit_by_lifetime",
    "check_plan",
    "compare",
    "greedy_by_size",
    "hill_climb",
    "intervals_from_uses",
    "lower_bound",
    "no_planner",
    "plan",
    "render_ascii",
    "render_svg",
]
