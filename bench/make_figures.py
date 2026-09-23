#!/usr/bin/env python3
"""Generate results/figures/*.{png,pdf} from results/*.csv (matplotlib; csv stdlib).

Skips any figure whose CSV is missing and prints a note.
Usage: python bench/make_figures.py [results_dir] [figures_dir]
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
FIGS = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS / "figures"

# Okabe-Ito, colorblind-safe.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({
    "axes.prop_cycle": plt.cycler(color=PALETTE),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def read(name: str) -> list[dict[str, str]] | None:
    p = RESULTS / name
    if not p.exists():
        print(f"note: {p} missing -> skipping figures that need it")
        return None
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def fnum(s: str) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None  # PENDING DEVICE etc.


def save(fig: plt.Figure, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {FIGS / name}.{{png,pdf}}")


def grouped_bars(ax: plt.Axes, groups: list[str], series: dict[str, list[float | None]], ylabel: str) -> None:
    """groups on x, one bar per series within each group; None values are drawn as missing."""
    w = 0.8 / max(len(series), 1)
    for i, (label, vals) in enumerate(series.items()):
        xs = [g + i * w - 0.4 + w / 2 for g in range(len(groups))]
        ax.bar(xs, [v if v is not None else 0 for v in vals], w, label=label)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)


def default_rows(dev: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in dev if r["fusion"] == "on" and r["planner"] == "on"]


def fig_latency(dev: list[dict[str, str]]) -> None:
    rows = default_rows(dev)
    groups = sorted({f"{r['board']}\n{r['model']}" for r in rows})
    series: dict[str, list[float | None]] = {}
    for rt in sorted({r["runtime"] for r in rows}):
        by = {f"{r['board']}\n{r['model']}": fnum(r["us_median"]) for r in rows if r["runtime"] == rt}
        series[rt] = [None if by.get(g) is None else by[g] / 1000 for g in groups]
    if not any(v is not None for vals in series.values() for v in vals):
        print("note: device.csv has no measured latency -> skipping latency (all PENDING)")
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    grouped_bars(ax, groups, series, "Latency per inference (ms)")
    save(fig, "latency")


def fig_memory(dev: list[dict[str, str]]) -> None:
    rows = default_rows(dev)
    groups = sorted({f"{r['board']}\n{r['model']}\n{r['runtime']}" for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4))
    for ax, (title, cols) in zip(axes, [("RAM", ["arena_bytes", "static_ram_bytes", "stack_bytes"]),
                                        ("Flash", ["flash_bytes"])]):
        series = {}
        for c in cols:
            by = {f"{r['board']}\n{r['model']}\n{r['runtime']}": fnum(r[c]) for r in rows}
            series[c.replace("_bytes", "")] = [None if by.get(g) is None else by[g] / 1024 for g in groups]
        grouped_bars(ax, groups, series, f"{title} (KB)")
        ax.tick_params(axis="x", labelsize=7)
    save(fig, "memory")


def fig_quant_layers(q: list[dict[str, str]]) -> None:
    rows = [r for r in q if r["layer"] != "all"]
    if not rows:
        print("note: quant.csv has no per-layer rows -> skipping quant_layers")
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for i, (model, scheme) in enumerate(sorted({(r["model"], r["scheme"]) for r in rows})):
        sub = [r for r in rows if r["model"] == model and r["scheme"] == scheme]
        ax.plot([r["layer"] for r in sub], [100 * (fnum(r["per_layer_acc_drop"]) or 0) for r in sub],
                marker="o", label=f"{model} / {scheme}")
    ax.set_xlabel("Layer quantized (others fp32)")
    ax.set_ylabel("Accuracy drop (pp)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=6)
    ax.legend(frameon=False, fontsize=6)
    save(fig, "quant_layers")


def fig_planner(p: list[dict[str, str]]) -> None:
    models = sorted({r["model"] for r in p})
    strategies = sorted({r["strategy"] for r in p})
    series = {}
    for s in strategies:
        by = {r["model"]: fnum(r["peak_bytes"]) for r in p if r["strategy"] == s}
        series[s] = [None if by.get(m) is None else by[m] / 1024 for m in models]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    grouped_bars(ax, models, series, "Arena peak (KB)")
    lb = {r["model"]: fnum(r["lower_bound_bytes"]) for r in p}
    for i, m in enumerate(models):
        if lb.get(m) is not None:
            ax.hlines(lb[m] / 1024, i - 0.4, i + 0.4, colors="black", linestyles="--",
                      label="lower bound" if i == 0 else None)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "planner")


def fig_train_curves(t: list[dict[str, str]]) -> None:
    runs: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in t:
        runs[r["run"]].append(r)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4))
    for run, rows in sorted(runs.items()):
        rows.sort(key=lambda r: int(r["epoch"]))
        ep = [int(r["epoch"]) for r in rows]
        axes[0].plot(ep, [fnum(r["train_loss"]) for r in rows], label=run)
        axes[1].plot(ep, [100 * (fnum(r["val_acc"]) or 0) for r in rows], label=run)
    axes[0].set_ylabel("Training loss")
    axes[1].set_ylabel("Validation accuracy (%)")
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "train_curves")


def main() -> None:
    dev = read("device.csv")
    if dev:
        fig_latency(dev)
        fig_memory(dev)
    q = read("quant.csv")
    if q:
        fig_quant_layers(q)
    p = read("planner.csv")
    if p:
        fig_planner(p)
    t = read("train_curves.csv")
    if t:
        fig_train_curves(t)


if __name__ == "__main__":
    main()
