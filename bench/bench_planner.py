"""Memory-planner comparison on the two trained target networks plus the randinit cifar_resnet_tiny. Run: python3 bench/bench_planner.py

Buffer lifetimes come from the real IR: each trained checkpoint is traced, optimized
(`ir.passes.optimize`) and handed to `codegen.build_buffers`, which is the same buffer list the
emitted C arena is planned from. Sizes are int8 activation bytes (one byte per element); graph
input and output live outside the arena, as in the generated `model_run`.

Writes results/planner.csv (schema: results/schema.md#plannercsv) and the memory-map figures.
"""

from __future__ import annotations

import csv
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mcugrad  # noqa: E402
from mcugrad import io, models  # noqa: E402
from mcugrad.codegen import build_buffers  # noqa: E402
from mcugrad.ir.nodes import prod  # noqa: E402
from mcugrad.ir.passes import optimize  # noqa: E402
from mcugrad.ir.trace import trace  # noqa: E402
from mcugrad.planner import (  # noqa: E402
    STRATEGIES,
    Buffer,
    compare,
    plan,
    render_ascii,
    render_svg,
)
from mcugrad.tensor import Tensor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "planner.csv"
FIG_DIR = ROOT / "results" / "figures"

MODELS = {
    "mnist_cnn": (models.mnist_cnn, "NCHW", (1, 1, 28, 28), "mnist-sgd-s0.mcg"),
    "cifar_mobilenet": (models.cifar_mobilenet, "NHWC", (1, 32, 32, 3), "cifar10-sgd-s0.mcg"),
    # randinit: no checkpoint; only shapes and lifetimes matter for the planner
    "cifar_resnet_tiny": (models.cifar_resnet_tiny, "NHWC", (1, 32, 32, 3), None),
}


def buffers_for(name: str) -> list[Buffer]:
    build, layout, shape, weights = MODELS[name]
    mcugrad.seed(0)
    m = build(layout=layout)
    if weights is not None:
        io.load_module(str(ROOT / "results" / "weights" / weights), models.State(m))
    m.eval()
    g = optimize(trace(m, Tensor(array("f", [0.0] * prod(shape)), shape, layout=layout)))
    bufs, _ = build_buffers(g)
    return bufs


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in MODELS:
        bufs = buffers_for(model)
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
