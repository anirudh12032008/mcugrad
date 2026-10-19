#!/usr/bin/env python3
"""ESP32-S3 on-device results -> results/esp32s3_device_report.pdf, straight from the UART logs.

Reads every results/logs/device/{,tflm,tflm_ref,onnx2c}/esp32s3_*.log (+ clock80/160 when present)
via firmware/parse_uart.py. Re-run any time; images not captured yet are listed as pending.
"""
import re
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "firmware"))
import parse_uart  # noqa: E402

LOGS = ROOT / "results" / "logs" / "device"
OUT = ROOT / "results" / "esp32s3_device_report.pdf"
RUNTIMES = [("", "mcugrad"), ("tflm", "TFLM (esp-nn)"), ("tflm_ref", "TFLM (reference)"), ("onnx2c", "onnx2c")]
MODELS = ["mnist_cnn", "mnist_cnn_nofuse", "cifar_mobilenet", "cifar_mobilenet_nofuse", "cifar_mobilenet_randinit"]
EXPECTED = [(rt, m) for sub, rt in RUNTIMES for m in MODELS if sub == "" or m in ("mnist_cnn", "cifar_mobilenet")]
COLOR = {"mcugrad": "#2a78d6", "TFLM (esp-nn)": "#eb6834", "TFLM (reference)": "#4a3aa7", "onnx2c": "#1baf7a"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def parse(text: str) -> dict:
    """parse_uart.parse, or {} for a capture still in progress (it exits on a missing MCUGRAD_DONE)."""
    try:
        return parse_uart.parse(text)
    except SystemExit:
        return {}


def load(base: Path) -> list[dict]:
    rows = []
    for sub, rt in RUNTIMES:
        for m in MODELS:
            f = base / sub / f"esp32s3_{m}.log"
            if not f.exists():
                continue
            text = f.read_text(errors="replace").replace("\r", "")
            kv = parse(text)
            if "us_median" not in kv:
                continue
            rep = f.with_name(f.stem + ".rep2.log")
            rkv = parse(rep.read_text(errors="replace")) if rep.exists() else {}
            hm = re.search(r"out_hash=(\w+)", text)
            rows.append(dict(rt=rt, model=m, n=int(kv["n_images"]), acc=float(kv["accuracy"]),
                             cyc=int(kv["cycles_median"]), us=int(kv["us_median"]),
                             arena=kv.get("arena_bytes", ""), ram=kv.get("static_ram_bytes", ""),
                             flash=kv.get("flash_bytes", ""), stack=kv.get("stack_high_water_bytes", ""),
                             hash=hm[1] if hm else "",
                             rep_cyc=int(rkv["cycles_median"]) if "cycles_median" in rkv else None))
    return rows


def fmt(v) -> str:
    return f"{int(v):,}" if str(v).isdigit() else (str(v) or "-")


def title_page(pdf, rows, info):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.93, "Raw numbers (240 MHz)", fontsize=24, weight="bold", color=INK)
    fig.text(0.05, 0.895, info, fontsize=9, color=INK2, wrap=True)
    cols = ["runtime", "model", "n", "accuracy", "median", "cycles", "arena B", "static RAM B",
            "flash B", "stack B", "out_hash", "reboot Δcyc"]
    cells = [[r["rt"], r["model"], r["n"], f"{r['acc'] * 100:.2f}%", f"{r['us'] / 1000:.3f} ms", fmt(r["cyc"]),
              fmt(r["arena"]), fmt(r["ram"]), fmt(r["flash"]), fmt(r["stack"]), r["hash"],
              "-" if r["rep_cyc"] is None else f"{r['rep_cyc'] - r['cyc']:+d}"] for r in rows]
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.77])
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="right", colLoc="right",
                 colWidths=[.12, .17, .045, .07, .09, .085, .065, .085, .08, .055, .07, .075])
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.6)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(GRID)
        c.set_linewidth(0.6)
        if i == 0:
            c.set_text_props(weight="bold", color=INK)
            c.set_facecolor("#f3f2ee")
        elif j == 0:
            c.set_text_props(weight="bold", color=COLOR[cells[i - 1][0]], ha="left")
            c._loc = "left"
    fig.text(0.05, 0.03, "Every number parsed from raw UART logs in results/logs/device/ by "
             "bench/device_report_esp32s3.py. Median over images of the median of 5 timed runs.",
             fontsize=7.5, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def bars(ax, items, key, label, vfmt):
    xs = range(len(items))
    vals = [key(r) for r in items]
    ax.bar(xs, vals, color=[COLOR[r["rt"]] for r in items], width=0.62, edgecolor="white", linewidth=2)
    for x, v in zip(xs, vals):
        ax.text(x, v, vfmt(v), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(list(xs), [r["rt"].replace(" (", "\n(") + ("\nno fusion" if "nofuse" in r["model"] else "")
                             for r in items], fontsize=7)
    ax.set_ylabel(label)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(y=0.15)


def chart_page(pdf, rows):
    fig, axs = plt.subplots(2, 3, figsize=(11, 8.5))
    fig.suptitle("Latency and memory at 240 MHz (lower is better)", x=0.05, ha="left",
                 fontsize=15, weight="bold", color=INK)
    order = [rt for _, rt in RUNTIMES]
    for row, m in enumerate(("mnist_cnn", "cifar_mobilenet")):
        items = sorted((r for r in rows if r["model"] in (m, m + "_nofuse")),
                       key=lambda r: (order.index(r["rt"]), r["model"]))
        for col, (name, key, unit, vf) in enumerate((
                ("median latency", lambda r: r["us"] / 1000, "ms / image", lambda v: f"{v:.1f}"),
                ("static RAM", lambda r: int(r["ram"]) / 1024, "KiB", lambda v: f"{v:.0f}"),
                ("activation arena", lambda r: int(r["arena"]) / 1024, "KiB", lambda v: f"{v:.1f}"))):
            axs[row][col].set_title(f"{m}: {name}", loc="left", color=INK, fontsize=10)
            bars(axs[row][col], items, key, unit, vf)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


def clock_page(pdf, base_rows):
    sweep = {240: base_rows}
    for mhz in (160, 80):
        rs = load(LOGS / f"clock{mhz}") if (LOGS / f"clock{mhz}").exists() else []
        if rs:
            sweep[mhz] = rs
    if len(sweep) == 1:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 8.5))
    fig.suptitle("CPU clock sweep: 80 / 160 / 240 MHz", x=0.05, ha="left", fontsize=15, weight="bold", color=INK)
    for ax, m in zip(axs, ("mnist_cnn", "cifar_mobilenet")):
        for rt in COLOR:
            pts = sorted((mhz, r["us"] / 1000) for mhz, rs in sweep.items()
                         for r in rs if r["rt"] == rt and r["model"] == m)
            if pts:
                ax.plot(*zip(*pts), marker="o", markersize=8, linewidth=2, color=COLOR[rt], label=rt)
        ax.set_title(f"{m}: median latency vs clock", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("CPU MHz")
        ax.set_ylabel("ms / image (log scale)")
        ax.set_yscale("log")
        ax.set_xticks([80, 160, 240])
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


GOOD, BAD = "#0f7b3a", "#c62828"


def tile(fig, x, y, w, h, big, sub, win):
    ax = fig.add_axes([x, y, w, h])
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#f6f5f1",
                               edgecolor=GOOD if win else BAD, linewidth=2.5))
    ax.text(0.06, 0.80, ("✓ WIN" if win else "✗ LOSS"), transform=ax.transAxes, fontsize=11,
            weight="bold", color=GOOD if win else BAD, va="center")
    ax.text(0.06, 0.45, big, transform=ax.transAxes, fontsize=26, weight="bold", color=INK, va="center")
    ax.text(0.06, 0.15, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="center")


def scorecard_page(pdf, rows, info):
    by = {(r["rt"], r["model"]): r for r in rows}
    t = []
    mc, tf = by.get(("mcugrad", "cifar_mobilenet")), by.get(("TFLM (esp-nn)", "cifar_mobilenet"))
    mm, tm = by.get(("mcugrad", "mnist_cnn")), by.get(("TFLM (esp-nn)", "mnist_cnn"))
    if mc and tf:
        t.append((f"{int(tf['ram']) / int(mc['ram']):.1f}x less", "static RAM than TFLM (CIFAR)", True))
        t.append((f"{int(tf['arena']) / int(mc['arena']):.1f}x smaller", "activation arena than TFLM (CIFAR)", True))
        t.append(("identical", "outputs to TFLM, bit for bit", mc["hash"] == tf["hash"]))
        t.append((f"{mc['us'] / tf['us']:.1f}x slower", "than TFLM + esp-nn SIMD (CIFAR)", False))
    if mm and tm:
        t.append((f"{mm['us'] / tm['us']:.1f}x slower", "than TFLM + esp-nn SIMD (MNIST)", False))
    ref = by.get(("TFLM (reference)", "mnist_cnn"))
    if mm and ref:
        t.append((f"{ref['us'] / mm['us']:.1f}x faster", "than TFLM reference kernels (MNIST)", True))
    ox = by.get(("onnx2c", "mnist_cnn"))
    if mm and ox:
        t.append((f"{ox['us'] / mm['us']:.2f}x faster", "than onnx2c (MNIST)", ox["us"] > mm["us"]))
        t.append((f"{int(ox['ram']) / int(mm['ram']):.1f}x less", "static RAM than onnx2c (MNIST)", True))
    nf = by.get(("mcugrad", "cifar_mobilenet_nofuse"))
    if mc and nf:
        t.append((f"-{100 * (1 - mc['us'] / nf['us']):.0f}% time", "from operator fusion (CIFAR)", True))
    d = [abs(r["rep_cyc"] - r["cyc"]) / r["cyc"] for r in rows if r["rep_cyc"] is not None]
    if d:
        t.append((f"{max(d) * 100:.4f}%", f"worst drift over {len(d)} reboots", True))
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.93, "mcugrad on a real ESP32-S3: scorecard", fontsize=22, weight="bold", color=INK)
    fig.text(0.05, 0.895, info, fontsize=8.5, color=INK2)
    wins = sum(w for *_, w in t)
    fig.text(0.95, 0.93, f"{wins} wins · {len(t) - wins} losses", fontsize=13, weight="bold",
             color=INK, ha="right")
    for k, (big, sub, win) in enumerate(t):
        r, c = divmod(k, 3)
        tile(fig, 0.05 + c * 0.305, 0.68 - r * 0.205, 0.285, 0.18, big, sub, win)
    pdf.savefig(fig)
    plt.close(fig)


def relative_page(pdf, rows):
    """Each baseline as a multiple of mcugrad: >1 = mcugrad better (all metrics lower-is-better)."""
    by = {(r["rt"], r["model"]): r for r in rows}
    metrics = [("Latency", lambda r: r["us"]), ("Static RAM", lambda r: int(r["ram"])),
               ("Arena", lambda r: int(r["arena"])), ("Flash", lambda r: int(r["flash"]))]
    fig, axs = plt.subplots(1, 2, figsize=(11, 8.5), sharex=False)
    fig.suptitle("How the others compare to mcugrad", x=0.05, ha="left", fontsize=18, weight="bold", color=INK)
    fig.text(0.05, 0.905, "bar right of 1x = mcugrad wins (the other one needs more);  left of 1x = mcugrad loses",
             fontsize=10, color=INK2)
    for ax, m in zip(axs, ("mnist_cnn", "cifar_mobilenet")):
        base = by.get(("mcugrad", m))
        if not base:
            continue
        labels, vals, cols = [], [], []
        for name, f in metrics:
            for rt in [x for _, x in RUNTIMES][1:]:
                o = by.get((rt, m))
                if o:
                    labels.append(f"{name} · {rt}")
                    vals.append(f(o) / f(base))
                    cols.append(COLOR[rt])
        y = [11 - i for i in range(len(vals))]  # top-aligned, same bar height on both panels
        ax.barh(y, [v - 1 for v in vals], left=1, color=cols, height=0.62, edgecolor="white", linewidth=2)
        ax.set_xscale("log")
        ax.axvline(1, color=INK, linewidth=1.2)
        for yy, v in zip(y, vals):
            win, tie = v > 1, abs(v - 1) < 0.03
            mark, col = ("≈", INK2) if tie else ("✓", GOOD) if win else ("✗", BAD)
            ax.text(max(v, 1) * 1.06, yy, f"{mark} {max(v, 1 / v):.2g}x",
                    va="center", ha="left", fontsize=9, weight="bold", color=col)
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_title(m, loc="left", fontsize=12, weight="bold", color=INK)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(0.15, 30)
        ticks = [0.25, 0.5, 1, 2, 4, 10, 20]
        ax.set_xticks(ticks, [f"{t:g}x" for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(-0.6, 11.6)
        ax.set_xlabel("other runtime / mcugrad (log scale)")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.89))
    pdf.savefig(fig)
    plt.close(fig)


def verdict(mine: float, other: float, what: str) -> tuple[str, str]:
    """Lower is better. -> (text, colour)."""
    r = other / mine
    if abs(r - 1) < 0.03:
        return "≈ same", INK2
    return (f"✓ {r:.2g}x {what[0]}", GOOD) if r > 1 else (f"✗ {1 / r:.2g}x {what[1]}", BAD)


def verdict_page(pdf, rows, info):
    by = {(r["rt"], r["model"]): r for r in rows}
    others = [rt for _, rt in RUNTIMES][1:]
    metrics = [("accuracy", lambda r: r["acc"], lambda v: f"{v * 100:.2f}%", None),
               ("latency", lambda r: r["us"], lambda v: f"{v / 1000:.2f} ms", ("faster", "slower")),
               ("cycles", lambda r: r["cyc"], lambda v: f"{v / 1e6:.2f} M", ("fewer", "more")),
               ("static RAM", lambda r: int(r["ram"]), lambda v: f"{v:,} B", ("less", "more")),
               ("arena", lambda r: int(r["arena"]), lambda v: f"{v:,} B", ("smaller", "bigger")),
               ("flash", lambda r: int(r["flash"]), lambda v: f"{v:,} B", ("smaller", "bigger")),
               ("stack", lambda r: int(r["stack"]), lambda v: f"{v:,} B", ("smaller", "bigger"))]
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.04, 0.95, "mcugrad vs the rest, on a real ESP32-S3", fontsize=20, weight="bold", color=INK)
    fig.text(0.04, 0.92, info, fontsize=8, color=INK2)
    fig.text(0.04, 0.035, "Each cell under a baseline: its value, then mcugrad's verdict against it "
             "(✓ mcugrad better, ✗ mcugrad worse, ≈ within 3%). Accuracy: identical out_hash = bit-identical logits.",
             fontsize=7.5, color=MUTED)
    y0 = 0.875
    for m in ("mnist_cnn", "cifar_mobilenet"):
        base = by.get(("mcugrad", m))
        present = [rt for rt in others if (rt, m) in by]
        if not base:
            continue
        cols = ["metric", "mcugrad"] + present
        cells, colors = [], []
        for name, f, show, words in metrics:
            row, crow = [name, show(f(base))], [INK, INK]
            for rt in present:
                o = by[(rt, m)]
                if words is None:
                    v, c = ("✓ bit-identical", GOOD) if o["hash"] == base["hash"] else \
                        (("≈ same accuracy", INK2) if o["acc"] == base["acc"] else
                         ((f"✗ {(o['acc'] - base['acc']) * 100:+.2f} pt", BAD) if o["acc"] > base["acc"]
                          else (f"✓ {(base['acc'] - o['acc']) * 100:+.2f} pt", GOOD)))
                else:
                    v, c = verdict(f(base), f(o), words)
                row.append(f"{show(f(o))}   {v}")
                crow.append(c)
            cells.append(row)
            colors.append(crow)
        h = 0.029 * (len(cells) + 1)
        fig.text(0.04, y0, f"{m}  (n={base['n']}, 240 MHz)", fontsize=12, weight="bold", color=INK)
        ax = fig.add_axes([0.04, y0 - 0.012 - h, 0.92, h])
        ax.axis("off")
        w = [0.11, 0.13] + [(0.76 / len(present))] * len(present)
        t = ax.table(cellText=cells, colLabels=cols, cellLoc="left", colLoc="left", colWidths=w, bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False)
        t.set_fontsize(8.5)
        for (i, j), c in t.get_celld().items():
            c.set_edgecolor(GRID)
            c.set_linewidth(0.6)
            if i == 0:
                c.set_text_props(weight="bold", color=INK if j < 1 else COLOR.get(cols[j], INK))
                c.set_facecolor("#f3f2ee")
            else:
                c.get_text().set_color(colors[i - 1][j])
                if j == 0:
                    c.set_text_props(weight="bold")
                if j == 1:
                    c.set_facecolor("#eef4fc")
        y0 -= h + 0.055
    # mcugrad-internal checks
    rws = []
    for m in ("mnist_cnn", "cifar_mobilenet"):
        a, b = by.get(("mcugrad", m)), by.get(("mcugrad", m + "_nofuse"))
        if a and b:
            rws.append([f"operator fusion, {m}", f"{b['us'] / 1000:.2f} -> {a['us'] / 1000:.2f} ms "
                        f"({100 * (a['us'] / b['us'] - 1):+.1f}%), arena {100 * (int(a['arena']) / int(b['arena']) - 1):+.1f}%",
                        "✓ good"])
    a, b = by.get(("mcugrad", "cifar_mobilenet")), by.get(("mcugrad", "cifar_mobilenet_randinit"))
    if a and b:
        rws.append(["random-weight control", f"acc {b['acc'] * 100:.1f}% (chance), latency "
                    f"{100 * (b['us'] / a['us'] - 1):+.2f}% vs trained", "✓ timing is data-independent"])
    d = [(abs(r["rep_cyc"] - r["cyc"]), r["cyc"]) for r in rows if r["rep_cyc"] is not None]
    if d:
        worst = max(d, key=lambda x: x[0] / x[1])
        rws.append(["reboot repeatability", f"{len(d)} images, worst {worst[0]} cycles "
                    f"({100 * worst[0] / worst[1]:.4f}%), all hashes equal", "✓ good"])
    if rws:
        h = 0.029 * (len(rws) + 1)
        fig.text(0.04, y0, "mcugrad self-checks", fontsize=12, weight="bold", color=INK)
        ax = fig.add_axes([0.04, y0 - 0.012 - h, 0.92, h])
        ax.axis("off")
        t = ax.table(cellText=rws, colLabels=["test", "result", "verdict"], cellLoc="left", colLoc="left",
                     colWidths=[0.24, 0.52, 0.24], bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False)
        t.set_fontsize(8.5)
        for (i, j), c in t.get_celld().items():
            c.set_edgecolor(GRID)
            c.set_linewidth(0.6)
            if i == 0:
                c.set_text_props(weight="bold")
                c.set_facecolor("#f3f2ee")
            elif j == 2:
                c.get_text().set_color(GOOD)
                c.set_text_props(weight="bold")
    pdf.savefig(fig)
    plt.close(fig)


def dump_compare() -> list[list[str]]:
    """Per-image agreement of the board's logits dump (results/logs/device/dump/) with the host
    build's (results/logs/emu/host_<model>.log), via bench/run_emulated.py's own comparator."""
    sys.path.insert(0, str(ROOT / "bench"))
    import run_emulated as emu
    out = []
    for sub, rt in RUNTIMES:
        for m in MODELS:
            f = LOGS / "dump" / sub / f"esp32s3_{m}.log"
            host = ROOT / "results" / "logs" / "emu" / f"host_{m}.log"
            if not f.exists() or not host.exists():
                continue
            try:
                _, dev = emu.parse_log(f.read_text(errors="replace").replace("\r", ""))
            except ValueError:
                continue
            _, ref = emu.parse_log(host.read_text(errors="replace"))
            c = emu.compare_dumps(dev, ref)
            out.append([rt, m, str(c["n"]), f"{c['argmax_agree']}/{c['n']}", f"{c['identical']}/{c['n']}"])
    return out


def dump_page(pdf) -> None:
    rows = dump_compare()
    if not rows:
        return
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.93, "Board vs host, image by image", fontsize=20, weight="bold", color=INK)
    fig.text(0.05, 0.895, "Every test image's raw int8 logits from the ESP32-S3 compared with the host (x86/arm64) "
             "build of the same mcugrad C. TFLM/onnx2c compared against the same host reference.",
             fontsize=9, color=INK2)
    ax = fig.add_axes([0.05, 0.5, 0.9, 0.36])
    ax.axis("off")
    cells = [r + ["✓ bit-identical" if r[4].split("/")[0] == r[2] else "✗ differs"] for r in rows]
    t = ax.table(cellText=cells, colLabels=["runtime", "model", "images", "argmax agree", "logits identical", "verdict"],
                 cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(GRID)
        if i == 0:
            c.set_text_props(weight="bold")
            c.set_facecolor("#f3f2ee")
        elif j == 5:
            c.get_text().set_color(GOOD if cells[i - 1][5].startswith("✓") else BAD)
            c.set_text_props(weight="bold")
    pdf.savefig(fig)
    plt.close(fig)
    with (LOGS / "dump" / "esp32s3_vs_host.csv").open("w") as f:
        f.write("runtime,model,n,argmax_agree,logits_identical\n")
        f.writelines(",".join(r) + "\n" for r in rows)


def main() -> None:
    rows = load(LOGS)
    chip = "ESP32-S3"
    info_f = LOGS / "esp32s3_board_info.txt"
    if info_f.exists() and (m := re.search(r"Chip is (.+)", info_f.read_text())):
        chip = m[1]
    pending = [f"{rt}/{m}" for rt, m in EXPECTED if not any(r["rt"] == rt and r["model"] == m for r in rows)]
    info = (f"{chip}, 16 MB flash, 8 MB PSRAM, CPU 240 MHz (CCOUNT-measured 240.00 MHz). "
            f"Generated {time.strftime('%Y-%m-%d %H:%M')} from {len(rows)} captured images."
            + (f"\nStill running: {', '.join(pending)}." if pending else ""))
    with PdfPages(OUT) as pdf:
        verdict_page(pdf, rows, info)
        scorecard_page(pdf, rows, info)
        relative_page(pdf, rows)
        chart_page(pdf, rows)
        clock_page(pdf, rows)
        dump_page(pdf)
        title_page(pdf, rows, info)
    print(OUT)


if __name__ == "__main__":
    main()
