"""Memory-planner comparison on two target networks. Run: python3 bench/bench_planner.py

Buffer lifetimes below are HAND-DERIVED from the two networks' layer shapes (NHWC int8
activations, batch 1) — there is no graph builder yet. Each op is modeled as consuming
its single input buffer and producing one output buffer (dw and pw are separate ops;
`flatten`/global-avgpool-to-fc reshape is a pure alias, so it adds no buffer). This is a
stand-in: once `mcugrad/ir/trace.py` + codegen build real `Buffer`s from a traced graph,
this hand-built list is replaced by that IR-driven planner input and this file goes away
or becomes a thin wrapper around it.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcugrad.planner import (  # noqa: E402
    STRATEGIES,
    Buffer,
    compare,
    plan,
    render_ascii,
    render_svg,
)

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "planner.csv"
FIG_DIR = ROOT / "results" / "figures"


def _chain(sizes: list[int]) -> list[Buffer]:
    """op i consumes buf_{i-1}, produces buf_i; each buffer lives [i, i+1]."""
    return [Buffer(f"buf{i}", s, i, i + 1) for i, s in enumerate(sizes)]


def mnist_cnn() -> list[Buffer]:
    """input 28x28x1 -> conv 28x28x8 -> pool 14x14x8 -> conv 14x14x16 -> pool 7x7x16
    -> flatten (alias, no buffer) -> fc 10."""
    sizes = [
        28 * 28 * 1,  # input
        28 * 28 * 8,  # conv1
        14 * 14 * 8,  # pool1
        14 * 14 * 16,  # conv2
        7 * 7 * 16,  # pool2 (== flatten input, aliased)
        10,  # fc
    ]
    return _chain(sizes)


def cifar_mobilenet() -> list[Buffer]:
    """input 32x32x3 -> conv 32x32x16 -> 6x [dw, pw] blocks
    (16->32 s2:16x16, 32->32, 32->64 s2:8x8, 64->64, 64->128 s2:4x4, 128->128)
    -> avgpool 1x1x128 -> fc 10."""
    sizes = [
        32 * 32 * 3,  # input
        32 * 32 * 16,  # conv
        16 * 16 * 16,  # dw1 (stride 2)
        16 * 16 * 32,  # pw1 (16->32)
        16 * 16 * 32,  # dw2
        16 * 16 * 32,  # pw2 (32->32)
        8 * 8 * 32,  # dw3 (stride 2)
        8 * 8 * 64,  # pw3 (32->64)
        8 * 8 * 64,  # dw4
        8 * 8 * 64,  # pw4 (64->64)
        4 * 4 * 64,  # dw5 (stride 2)
        4 * 4 * 128,  # pw5 (64->128)
        4 * 4 * 128,  # dw6
        4 * 4 * 128,  # pw6 (128->128)
        1 * 1 * 128,  # avgpool
        10,  # fc
    ]
    return _chain(sizes)


MODELS = {"mnist_cnn": mnist_cnn, "cifar_mobilenet": cifar_mobilenet}


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for model, make in MODELS.items():
        bufs = make()
        peaks = compare(bufs)
        lb = peaks["lower_bound"]
        print(f"\n== {model} ({len(bufs)} buffers) ==")
        print(f"{'strategy':<12}{'peak bytes':>12}{'% over LB':>12}")
        for strategy in sorted(STRATEGIES):
            peak = peaks[strategy]
            over = (peak / lb - 1) * 100 if lb else 0.0
            print(f"{strategy:<12}{peak:>12}{over:>11.1f}%")
            rows.append({"model": model, "strategy": strategy, "peak_bytes": peak, "lower_bound_bytes": lb})
        print(f"{'lower_bound':<12}{lb:>12}{0.0:>11.1f}%")

        for strategy in ("hill_climb", "greedy"):
            p = plan(bufs, strategy)
            svg_path = FIG_DIR / f"memmap_{model}_{strategy}.svg"
            svg_path.write_text(render_svg(bufs, p))
            print(f"\n-- {model} / {strategy} memory map --")
            print(render_ascii(bufs, p))

    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "strategy", "peak_bytes", "lower_bound_bytes"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {CSV_PATH}")


if __name__ == "__main__":
    main()
