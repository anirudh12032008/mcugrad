"""Abstract buffer/lifetime description and plan validation (IR-independent)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Buffer:
    name: str
    size: int  # bytes
    first_use: int  # inclusive op index
    last_use: int  # inclusive op index


@dataclass
class Plan:
    offsets: dict[str, int] = field(default_factory=dict)
    peak: int = 0
    alignment: int = 16


def align_up(n: int, alignment: int) -> int:
    return -(-n // alignment) * alignment


def lifetimes_overlap(a: Buffer, b: Buffer) -> bool:
    return a.first_use <= b.last_use and b.first_use <= a.last_use


def intervals_from_uses(
    producers: dict[str, int],
    consumers: dict[str, list[int]],
    sizes: dict[str, int],
) -> list[Buffer]:
    """Buffer live range = [producer op, last consumer op] (or producer op if unused)."""
    out = []
    for name, first in producers.items():
        uses = consumers.get(name, [])
        last = max(uses, default=first)
        if last < first:
            raise ValueError(f"{name}: consumed at {last} before produced at {first}")
        out.append(Buffer(name, sizes[name], first, last))
    return out


def check_plan(buffers: list[Buffer], plan: Plan) -> None:
    """Raise ValueError if the plan is invalid; return None if it is sound.

    Two buffers conflict when their lifetimes overlap (closed op-index intervals) and their
    byte ranges [off, off + size) intersect (xo < yo + y.size and yo < xo + x.size).
    """
    a = plan.alignment
    for b in buffers:
        if b.name not in plan.offsets:
            raise ValueError(f"{b.name}: no offset in plan")
        off = plan.offsets[b.name]
        if off % a:
            raise ValueError(f"{b.name}: offset {off} not {a}-aligned")
        if off + b.size > plan.peak:
            raise ValueError(f"{b.name}: [{off}, {off + b.size}) exceeds peak {plan.peak}")
    # Sweep in first-use order; each buffer is checked only against buffers still live,
    # so the cost is O(n log n + n * max_live) instead of all pairs.
    live: list[tuple[int, int]] = []  # heap of (last_use, index)
    for i in sorted(range(len(buffers)), key=lambda i: buffers[i].first_use):
        while live and live[0][0] < buffers[i].first_use:
            heapq.heappop(live)
        for _, j in live:
            x, y = buffers[min(i, j)], buffers[max(i, j)]
            xo, yo = plan.offsets[x.name], plan.offsets[y.name]
            if xo < yo + y.size and yo < xo + x.size:
                raise ValueError(
                    f"overlap: {x.name} [{xo}, {xo + x.size}) live [{x.first_use}, {x.last_use}] "
                    f"vs {y.name} [{yo}, {yo + y.size}) live [{y.first_use}, {y.last_use}]"
                )
        heapq.heappush(live, (buffers[i].last_use, i))
