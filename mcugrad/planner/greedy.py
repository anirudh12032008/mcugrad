"""TFLite Micro GreedyMemoryPlanner strategy: size-desc order, first fit."""

from __future__ import annotations

from .liveness import Buffer, Plan, align_up, lifetimes_overlap


def size_desc(buffers: list[Buffer]) -> list[Buffer]:
    return sorted(buffers, key=lambda b: (-b.size, b.first_use, b.name))


def place(order: list[Buffer], alignment: int, best_fit: bool = False) -> Plan:
    """Place buffers in the given order. first fit = lowest offset; best fit = least waste."""
    placed: list[tuple[int, int, Buffer]] = []  # (offset, end, buffer)
    offsets: dict[str, int] = {}
    peak = 0
    for b in order:
        need = align_up(b.size, alignment)
        live = sorted((o, e) for o, e, p in placed if lifetimes_overlap(b, p))
        gaps: list[tuple[int, int]] = []  # (waste, offset)
        cursor = 0
        for o, e in live:
            if o - cursor >= need:
                gaps.append((o - cursor - need, cursor))
                if not best_fit:
                    break
            cursor = max(cursor, e)
        if gaps:
            off = min(gaps)[1]
        else:
            off = cursor
        offsets[b.name] = off
        placed.append((off, off + need, b))
        peak = max(peak, off + need)
    return Plan(offsets, peak, alignment)


def greedy_by_size(buffers: list[Buffer], alignment: int = 16) -> Plan:
    return place(size_desc(buffers), alignment)
