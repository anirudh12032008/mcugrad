#!/usr/bin/env python3
"""Generate paper/tables/*.tex (booktabs tabular bodies) from results/*.csv.

stdlib only. A missing CSV yields a one-row PENDING table so the paper always compiles.
Usage: python bench/make_tables.py [results_dir] [tables_dir]
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
TABLES = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "paper" / "tables"


def read(name: str) -> list[dict[str, str]] | None:
    p = RESULTS / name
    if not p.exists():
        print(f"note: {p} missing -> PENDING table")
        return None
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def num(s: str, kind: str) -> str:
    """kind: ms (from us), kb (from bytes), pct (from fraction), int, mhz (from hz), raw."""
    try:
        v = float(s)
    except (TypeError, ValueError):
        return tex(s or "PENDING")
    if kind == "ms":
        return f"{v / 1000:.2f}"
    if kind == "kb":
        return f"{v / 1024:,.0f}"
    if kind == "pct":
        return f"{100 * v:.2f}"
    if kind == "int":
        return f"{v:,.0f}"
    if kind == "mhz":
        return f"{v / 1e6:.0f}"
    return tex(s)


def write(name: str, colspec: str, header: list[str], rows: list[list[str]]) -> None:
    if not rows:
        rows = [["PENDING"] + [""] * (len(header) - 1)]
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + r" \\", "\\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    out = TABLES / f"{name}.tex"
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({len(rows)} rows)")


def device_latency(dev: list[dict[str, str]] | None) -> None:
    rows = [
        [tex(r["board"]), tex(r["runtime"]), tex(r["model"]), tex(r["quant"]), num(r["clock_hz"], "mhz"),
         num(r["us_median"], "ms"), num(r["cycles_median"], "int"), num(r["acc"], "pct")]
        for r in dev or [] if r["fusion"] == "on" and r["planner"] == "on"
    ]
    write("device_latency", "llllrrrr",
          ["Board", "Runtime", "Model", "Quant", "MHz", "Latency (ms)", "Cycles", "Acc. (\\%)"], rows)


def device_memory(dev: list[dict[str, str]] | None) -> None:
    rows = [
        [tex(r["board"]), tex(r["runtime"]), tex(r["model"]), num(r["arena_bytes"], "kb"),
         num(r["static_ram_bytes"], "kb"), num(r["stack_bytes"], "kb"), num(r["flash_bytes"], "kb")]
        for r in dev or [] if r["fusion"] == "on" and r["planner"] == "on"
    ]
    write("device_memory", "lllrrrr",
          ["Board", "Runtime", "Model", "Arena (KB)", "Static RAM (KB)", "Stack (KB)", "Flash (KB)"], rows)


def quant_accuracy(q: list[dict[str, str]] | None) -> None:
    rows = [
        [tex(r["model"]), tex(r["dataset"]), tex(r["scheme"]), num(r["calib_n"], "int"),
         num(r["fp32_acc"], "pct"), num(r["int8_acc"], "pct"), num(r["per_layer_acc_drop"], "pct")]
        for r in q or [] if r["layer"] == "all"
    ]
    write("quant_accuracy", "lllrrrr",
          ["Model", "Dataset", "Scheme", "Calib. $n$", "fp32 (\\%)", "int8 (\\%)", "Drop (pp)"], rows)


def planner_peaks(p: list[dict[str, str]] | None) -> None:
    rows = []
    for r in p or []:
        try:
            over = f"{100 * (float(r['peak_bytes']) / float(r['lower_bound_bytes']) - 1):.1f}"
        except (ValueError, ZeroDivisionError):
            over = "PENDING"
        rows.append([tex(r["model"]), tex(r["strategy"]), num(r["peak_bytes"], "int"),
                     num(r["lower_bound_bytes"], "int"), over])
    write("planner_peaks", "llrrr",
          ["Model", "Strategy", "Peak (B)", "Lower bound (B)", "Over bound (\\%)"], rows)


def ablations(dev: list[dict[str, str]] | None) -> None:
    rows = [
        [tex(r["board"]), tex(r["model"]), tex(r["fusion"]), tex(r["planner"]),
         num(r["us_median"], "ms"), num(r["arena_bytes"], "kb"), num(r["flash_bytes"], "kb")]
        for r in dev or [] if r["runtime"] == "mcugrad"
    ]
    write("ablations", "llllrrr",
          ["Board", "Model", "Fusion", "Planner", "Latency (ms)", "Arena (KB)", "Flash (KB)"], rows)


def host_bitexact(h: list[dict[str, str]] | None) -> None:
    rows = [[tex(r["model"]), num(r["n_images"], "int"), num(r["mismatches"], "int")] for r in h or []]
    write("host_bitexact", "lrr", ["Model", "Images", "Mismatches"], rows)


def numbers(q, p, h, t) -> None:
    """paper/tables/numbers.tex: \\newcommand macros so main.tex can cite scalars inline
    without a hand-typed literal. Missing data -> the macro expands to PENDING."""
    m: dict[str, str] = {}
    for r in q or []:
        if r["layer"] == "all":
            k = "".join(w.capitalize() for w in r["scheme"].split("_"))  # PerChannel / PerTensor
            m["QuantFpAcc"] = num(r["fp32_acc"], "pct")
            m[f"QuantInt{k}Acc"] = num(r["int8_acc"], "pct")
            m["QuantCalibN"] = num(r["calib_n"], "int")
            m["QuantTestN"] = "10,000"  # full MNIST test set, see results/MILESTONE_5.md
        else:
            k = "".join(w.capitalize() for w in r["scheme"].split("_"))
            m[f"QuantLayer{k}{r['layer'].replace('_', '').capitalize()}Drop"] = num(r["per_layer_acc_drop"], "pct")
    for r in p or []:
        mk = "".join(w.capitalize() for w in r["model"].split("_"))
        m[f"Arena{mk}"] = num(r["peak_bytes"], "int")
        m[f"Bound{mk}"] = num(r["lower_bound_bytes"], "int")
    for r in h or []:
        mk = "".join(w.capitalize() for w in r["model"].split("_"))
        m[f"Bitexact{mk}N"] = num(r["n_images"], "int")
        m[f"Bitexact{mk}Mismatch"] = num(r["mismatches"], "int")
    best: dict[str, tuple[float, int]] = {}
    for r in t or []:
        v, e = float(r["val_acc"]), int(r["epoch"])
        cur = best.get(r["run"])
        best[r["run"]] = max(cur, (v, e)) if cur else (v, e)
    for run, (v, _e) in best.items():
        mk = "".join(w.capitalize() for w in run.replace("-", "_").split("_"))
        m[f"Train{mk}BestVal"] = f"{100 * v:.2f}"
        m[f"Train{mk}Epochs"] = str(max(int(r["epoch"]) for r in t if r["run"] == run))
    try:
        from mcugrad.models import cifar_mobilenet, mnist_cnn, param_count
        m["ParamsMnistCnn"] = f"{param_count(mnist_cnn()):,}"
        m["ParamsCifarMobilenet"] = f"{param_count(cifar_mobilenet()):,}"
    except Exception as e:  # noqa: BLE001
        print(f"note: param counts unavailable ({e})")
    # TeX control sequences are letters only: spell digits out (s0 -> SZero, relu_1 -> ReluOne).
    digits = str.maketrans({d: w for d, w in zip("0123456789", "Zero One Two Three Four Five Six Seven Eight Nine".split())})
    lines = [f"\\newcommand{{\\{k.translate(digits)}}}{{{v}}}" for k, v in sorted(m.items())]
    out = TABLES / "numbers.tex"
    out.write_text("% generated by bench/make_tables.py -- do not edit\n" + "\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} macros)")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    dev = read("device.csv")
    device_latency(dev)
    device_memory(dev)
    ablations(dev)
    quant_accuracy(read("quant.csv"))
    planner_peaks(read("planner.csv"))
    host_bitexact(read("host_bitexact.csv"))
    numbers(read("quant.csv"), read("planner.csv"), read("host_bitexact.csv"), read("train_curves.csv"))


if __name__ == "__main__":
    main()
