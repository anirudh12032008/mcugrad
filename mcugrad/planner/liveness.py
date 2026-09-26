"""Abstract buffer/lifetime description and plan validation (IR-independent)."""

from __future__ import annotations

import bisect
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
    # O(n log n) sweep over time. The live set is conflict-free (we stop at the first
    # conflict), so ordered by (start, end) its ends are non-decreasing too, and a new range
    # [o, e) conflicts with some live buffer iff it conflicts with the live buffer of largest
    # rank among those starting before e. Ranks index all buffers sorted by address; a
    # bottom-up max segment tree over ranks answers "largest live rank below k".
    n = len(buffers)
    spans = [(plan.offsets[b.name], plan.offsets[b.name] + b.size) for b in buffers]
    order = sorted(range(n), key=lambda i: (spans[i], i))
    rank = [0] * n
    for r, i in enumerate(order):
        rank[i] = r
    starts = [spans[i][0] for i in order]
    tree = [-1] * (2 * n)

    def set_rank(r: int, v: int) -> None:
        r += n
        tree[r] = v
        while r > 1:
            r //= 2
            tree[r] = max(tree[2 * r], tree[2 * r + 1])

    def max_live_below(hi: int) -> int:
        best, lo, hi = -1, n, hi + n
        while lo < hi:
            if lo & 1:
                best = max(best, tree[lo])
                lo += 1
            if hi & 1:
                hi -= 1
                best = max(best, tree[hi])
            lo //= 2
            hi //= 2
        return best

    live: list[tuple[int, int]] = []  # heap of (last_use, rank)
    for i in sorted(range(n), key=lambda i: buffers[i].first_use):
        while live and live[0][0] < buffers[i].first_use:
            set_rank(heapq.heappop(live)[1], -1)
        o, e = spans[i]
        r = max_live_below(bisect.bisect_left(starts, e))
        if r >= 0 and spans[order[r]][1] > o:
            x, y = (buffers[k] for k in sorted((i, order[r])))
            xo, yo = plan.offsets[x.name], plan.offsets[y.name]
            raise ValueError(
                f"overlap: {x.name} [{xo}, {xo + x.size}) live [{x.first_use}, {x.last_use}] "
                f"vs {y.name} [{yo}, {yo + y.size}) live [{y.first_use}, {y.last_use}]"
            )
        set_rank(rank[i], rank[i])
        heapq.heappush(live, (buffers[i].last_use, rank[i]))
