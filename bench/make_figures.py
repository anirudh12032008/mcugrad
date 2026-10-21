#!/usr/bin/env python3
"""Generate results/figures/*.{png,pdf} from results/*.csv (matplotlib; csv stdlib).

Skips any figure whose CSV is missing and prints a note.
Usage: python bench/make_figures.py [results_dir] [figures_dir]
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker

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
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "font.family": "sans-serif",
    "pdf.fonttype": 42,  # embed TrueType, no Type 3
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "figure.constrained_layout.use": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
W1, W2 = 3.4, 7.0  # IEEE column / page width, inches
# One colour per runtime, used by every figure that splits by runtime.
RT_COLOR = {"mcugrad": "#0072B2", "tflm": "#E69F00", "tflm_ref": "#56B4E9", "onnx2c": "#D55E00"}
RT_LABEL = {"mcugrad": "mcugrad", "tflm": "TFLM (opt.)", "tflm_ref": "TFLM (ref.)", "onnx2c": "onnx2c"}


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
    ax.legend()


def default_rows(dev: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in dev if r["fusion"] == "on" and r["planner"] == "on"]


def fig_latency(dev: list[dict[str, str]]) -> None:
    """Speedup of mcugrad over each other runtime (their latency / ours), log scale, one panel per board."""
    lat = {(r["board"], r["model"], r["runtime"]): fnum(r["us_median"]) for r in default_rows(dev)}
    boards = [b for b in ("rp2040", "esp32", "esp32s3") if lat.get((b, "mnist_cnn", "mcugrad"))]
    if not boards:
        print("note: device.csv has no measured latency -> skipping latency (all PENDING)")
        return
    title = {"rp2040": "RP2040 (M0+)", "esp32": "ESP32 (LX6)", "esp32s3": "ESP32-S3 (LX7)"}
    models, others = ("mnist_cnn", "cifar_mobilenet"), ("tflm", "tflm_ref", "onnx2c")
    fig, axes = plt.subplots(1, len(boards), figsize=(W2, 2.2), sharey=True)
    w = 0.26
    for ax, b in zip(axes, boards):
        for i, rt in enumerate(others):
            for j, m in enumerate(models):
                theirs, ours = lat.get((b, m, rt)), lat.get((b, m, "mcugrad"))
                x = j + (i - 1) * w
                if theirs and ours:
                    s = theirs / ours
                    ax.bar(x, s, w, color=RT_COLOR[rt], label=RT_LABEL[rt] if j == 0 else None)
                    ax.text(x, s * 1.08 if s >= 1 else s / 1.08, f"{s:.1f}", ha="center",
                            va="bottom" if s >= 1 else "top", fontsize=6)
                else:
                    ax.text(x, 1.15, "n/a", ha="center", va="bottom", fontsize=6, color="0.4")
        ax.axhline(1, color="0.3", lw=0.6, ls="--")
        ax.set_yscale("log")
        ax.set_xticks(range(len(models)), ["MNIST", "CIFAR-10"])
        ax.set_title(title[b])
    axes[0].set_ylabel("Speedup of mcugrad (×)\n(other latency / ours)")
    axes[0].set_ylim(0.15, 40)
    axes[0].set_yticks([0.25, 0.5, 1, 2, 4, 10, 20], ["0.25", "0.5", "1", "2", "4", "10", "20"])
    axes[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, "latency")


def fig_memory(dev: list[dict[str, str]]) -> None:
    """RAM (arena, static) and flash per board x runtime x model; trained models, default config only."""
    rows = [r for r in default_rows(dev) if not r["model"].endswith("randinit")]
    short = {"mnist_cnn": "MNIST", "cifar_mobilenet": "CIFAR"}
    keys = sorted({(r["board"], r["model"], r["runtime"]) for r in rows},
                  key=lambda k: (k[0], k[1] != "mnist_cnn", k[2] != "mcugrad", k[2]))
    labels = [f"{b} {short.get(m, m)} {RT_LABEL[rt]}" for b, m, rt in keys]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.9), sharey=True)
    for ax, title, cols in ((axes[0], "RAM (KiB)", [("arena_bytes", "arena", PALETTE[0]),
                                                    ("static_ram_bytes", "static RAM (incl. arena)", PALETTE[1])]),
                            (axes[1], "Flash image (KiB)", [("flash_bytes", "flash", PALETTE[2])])):
        cols = [c for c in cols if any(fnum(r[c[0]]) is not None for r in rows)]  # drop all-PENDING series
        h = 0.8 / len(cols)
        for n, (c, lab, color) in enumerate(cols):
            vals = []
            for k in keys:
                v = [fnum(r[c]) for r in rows if (r["board"], r["model"], r["runtime"]) == k]
                vals.append((v[0] or 0) / 1024 if v else 0)
            ax.barh([y + (n - (len(cols) - 1) / 2) * h for y in range(len(keys))], vals, h, color=color, label=lab)
        ax.set_xlabel(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    axes[0].set_yticks(range(len(keys)), labels)
    axes[0].invert_yaxis()
    save(fig, "memory")


def fig_quant_layers(q: list[dict[str, str]]) -> None:
    rows = [r for r in q if r["layer"] != "all"]
    if not rows:
        print("note: quant.csv has no per-layer rows -> skipping quant_layers")
        return
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for i, (model, scheme) in enumerate(sorted({(r["model"], r["scheme"]) for r in rows})):
        sub = [r for r in rows if r["model"] == model and r["scheme"] == scheme]
        ax.plot([r["layer"] for r in sub], [100 * (fnum(r["per_layer_acc_drop"]) or 0) for r in sub],
                marker="o", ms=3, lw=0.8, label=f"{model} / {scheme}")
    ax.set_xlabel("Layer quantized (others fp32)")
    ax.set_ylabel("Accuracy drop (pp)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=6)
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    ax.set_ylim(None, ax.get_ylim()[1] * 1.25)
    save(fig, "quant_layers")


def fig_planner(p: list[dict[str, str]]) -> None:
    models = sorted({r["model"] for r in p})
    strategies = sorted({r["strategy"] for r in p})
    series = {}
    for s in strategies:
        by = {r["model"]: fnum(r["peak_bytes"]) for r in p if r["strategy"] == s}
        series[s] = [None if by.get(m) is None else by[m] / 1024 for m in models]
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    grouped_bars(ax, models, series, "Arena peak (KB)")
    lb = {r["model"]: fnum(r["lower_bound_bytes"]) for r in p}
    for i, m in enumerate(models):
        if lb.get(m) is not None:
            ax.hlines(lb[m] / 1024, i - 0.4, i + 0.4, colors="black", linestyles="--",
                      label="lower bound" if i == 0 else None)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(loc="upper left")
    save(fig, "planner")


def resume_epochs(run: str) -> list[int]:
    """Epochs at which a resumed run restarted, from the jsonl header lines (empty if none)."""
    p = RESULTS / "logs" / f"{run}.jsonl"
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            d = json.loads(line)
            if d.get("header") and "resumed_at_epoch" in d.get("meta", {}):
                out.append(int(d["meta"]["resumed_at_epoch"]))
    return out


def seed_band(ax, runs: list[list[dict[str, str]]], col: str, scale: float, color: str, label: str) -> None:
    """mean line, min-max band and thin per-seed lines across runs that share epochs."""
    by_ep: dict[int, list[float]] = defaultdict(list)
    for rows in runs:
        xs = [int(r["epoch"]) for r in rows]
        ys = [scale * (fnum(r[col]) or 0) for r in rows]
        ax.plot(xs, ys, color=color, lw=0.4, alpha=0.5)
        for x, y in zip(xs, ys):
            by_ep[x].append(y)
    eps = sorted(by_ep)
    ax.fill_between(eps, [min(by_ep[e]) for e in eps], [max(by_ep[e]) for e in eps], color=color, alpha=0.2, lw=0)
    ax.plot(eps, [sum(by_ep[e]) / len(by_ep[e]) for e in eps], color=color, lw=1.2, label=label)


def fig_train_curves(t: list[dict[str, str]]) -> None:
    runs: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in t:
        runs[r["run"]].append(r)
    for rows in runs.values():
        rows.sort(key=lambda r: int(r["epoch"]))
    cifar = [rs for k, rs in sorted(runs.items()) if k.startswith("cifar10-sgd-s")]
    mnist = [rs for k, rs in sorted(runs.items()) if k.startswith("mnist-sgd-e10-s")]
    resnet = runs.get("cifar10_resnet-sgd-s0")
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.2))
    for ax, col, scale, yl in ((axes[0], "train_loss", 1, "Training loss"),
                               (axes[1], "val_acc", 100, "Validation accuracy (%)")):
        if cifar:
            seed_band(ax, cifar, col, scale, PALETTE[0], f"MobileNet-style, {len(cifar)} seeds")
        if resnet:
            xs = [int(r["epoch"]) for r in resnet]
            ax.plot(xs, [scale * (fnum(r[col]) or 0) for r in resnet], color=PALETTE[1], lw=1.2, label="ResNet-8, seed 0")
            for e in resume_epochs("cifar10_resnet-sgd-s0"):  # resume points: faint ticks along the bottom
                ax.axvline(e - 0.5, ymax=0.04, color="0.4", lw=0.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(yl)
        ax.set_title("CIFAR-10", fontsize=7, color="0.3")
        ax.set_xlim(1, 40)
        ax.set_xticks([1, 10, 20, 30, 40])
    axes[1].set_ylim(40, None)
    axes[0].legend(loc="upper right")
    if mnist:
        seed_band(axes[2], mnist, "val_acc", 100, PALETTE[2], f"CNN, {len(mnist)} seeds")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Validation accuracy (%)")
        axes[2].set_title("MNIST", fontsize=7, color="0.3")
        axes[2].legend(loc="lower right")
        axes[2].set_xlim(1, 10)
    save(fig, "train_curves")


def fig_flash(lm: list[dict[str, str]]) -> None:
    """Flash attribution from the link map: stacked bar per runtime x model, one panel per board."""
    groups = ["model", "runtime", "platform", "testset"]
    colors = dict(zip(groups, [PALETTE[0], PALETTE[3], PALETTE[1], "#BBBBBB"]))
    rows = [r for r in lm if r["group"] in groups and not r["model"].endswith(("_nofuse", "_randinit"))]
    boards = sorted({r["target"] for r in rows})
    keys = sorted({(r["model"], r["runtime"]) for r in rows}, key=lambda k: (k[0] != "mnist_cnn", k[1] != "mcugrad", k[1]))
    short = {"mnist_cnn": "MNIST", "cifar_mobilenet": "CIFAR"}
    fig, axes = plt.subplots(1, len(boards), figsize=(W2, 2.5), sharey=True)
    for ax, board in zip(axes, boards):
        ks = [k for k in keys if any(r["target"] == board and (r["model"], r["runtime"]) == k for r in rows)]
        left = [0.0] * len(ks)
        for g in groups:
            vals = [sum(int(r["flash_bytes"]) for r in rows if r["target"] == board and (r["model"], r["runtime"]) == k
                        and r["group"] == g) / 1024 for k in ks]
            ax.barh(range(len(ks)), vals, left=left, color=colors[g], label=g, height=0.7, edgecolor="white", lw=0.4)
            left = [a + b for a, b in zip(left, vals)]
        ax.set_yticks(range(len(ks)), [f"{short[m]} {RT_LABEL[r]}" for m, r in ks])
        ax.invert_yaxis()
        ax.set_xlabel("Flash image (KiB)")
        ax.set_title(board, fontsize=7, color="0.3")
        for y, x in enumerate(left):
            ax.text(x + 15, y, f"{x:,.0f}", va="center", fontsize=6, color="0.3")
        ax.set_xlim(0, max(left) * 1.12)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4)
    save(fig, "flash_attribution")


def fig_scale_rounding(sr: list[dict[str, str]]) -> None:
    """float64 vs float32-rounded requant scales: how much changes, aggregated over seeds."""
    cats = [("mnist_cnn", "1", "MNIST\ntrained"), ("cifar_mobilenet", "1", "CIFAR\ntrained"),
            ("mnist_cnn", "0", "MNIST\nrandinit"), ("cifar_mobilenet", "0", "CIFAR MN\nrandinit"),
            ("cifar_resnet_tiny", "0", "ResNet-8\nrandinit")]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3))
    w = 0.38
    for i, (fusion, color) in enumerate((("on", PALETTE[0]), ("off", PALETTE[1]))):
        mult, img, flips = [], [], []
        for m, tr, _ in cats:
            rs = [r for r in sr if r["model"] == m and r["trained"] == tr and r["fusion"] == fusion]
            mult.append(100 * sum(int(r["mults_diff"]) for r in rs) / max(1, sum(int(r["n_mults"]) for r in rs)))
            img.append(100 * sum(int(r["images_logit_diff"]) for r in rs) / max(1, sum(int(r["n_images"]) for r in rs)))
            flips.append(sum(int(r["argmax_flips"]) for r in rs))
        xs = [k + (i - 0.5) * w for k in range(len(cats))]
        axes[0].bar(xs, mult, w, color=color, label=f"fusion {fusion}")
        axes[1].bar(xs, img, w, color=color, label=f"fusion {fusion}")
        for x, y, f in zip(xs, img, flips):
            if f:
                axes[1].text(x, y, f"{f} flip" + "s" * (f > 1), ha="center", va="bottom", fontsize=6, color="0.3", bbox={"fc": "white", "ec": "none", "pad": 0.5})
    for ax, yl in zip(axes, ("Requant pairs that differ (%)", "Images with any logit change (%)")):
        ax.set_xticks(range(len(cats)), [c[2] for c in cats])
        ax.set_ylabel(yl)
    axes[0].set_ylim(0, 125)
    axes[0].legend(loc="upper center", ncol=2)
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.15)
    save(fig, "scale_rounding")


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
    lm = read("sizes/linkmap.csv")
    if lm:
        fig_flash(lm)
    sr = read("scale_rounding.csv")
    if sr:
        fig_scale_rounding(sr)


if __name__ == "__main__":
    main()
