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
        # mnist_cnn keeps the unsuffixed macro names main.tex already cites; every other model
        # gets its own, so a second model in quant.csv cannot silently overwrite MNIST's numbers.
        mk = "" if r["model"] == "mnist_cnn" else "".join(w.capitalize() for w in r["model"].split("_"))
        k = "".join(w.capitalize() for w in r["scheme"].split("_"))  # PerChannel / PerTensor
        if r["layer"] == "all":
            m[f"Quant{mk}FpAcc"] = num(r["fp32_acc"], "pct")
            m[f"Quant{mk}Int{k}Acc"] = num(r["int8_acc"], "pct")
            m[f"Quant{mk}CalibN"] = num(r["calib_n"], "int")
            if not mk:
                m["QuantTestN"] = "10,000"  # full MNIST test set, see results/MILESTONE_5.md
        else:
            m[f"Quant{mk}Layer{k}{r['layer'].replace('_', '').capitalize()}Drop"] = num(r["per_layer_acc_drop"], "pct")
    for r in p or []:
        mk = "".join(w.capitalize() for w in r["model"].split("_"))
        if r["strategy"] == "hill_climb":  # the strategy codegen emits; others would overwrite it
            m[f"Arena{mk}"] = num(r["peak_bytes"], "int")
            m[f"Bound{mk}"] = num(r["lower_bound_bytes"], "int")
        elif r["strategy"] == "no_planner":
            m[f"ArenaNoPlanner{mk}"] = num(r["peak_bytes"], "int")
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
    # Across seeds of one (dataset, model): mean and sample std of best val acc, if >= 2 seeds.
    by_model: dict[tuple[str, str], dict[str, float]] = {}
    for r in t or []:
        d = by_model.setdefault((r["dataset"], r["model"]), {})
        d[r["seed"]] = max(d.get(r["seed"], 0.0), float(r["val_acc"]))
    for (_ds, model), seeds in by_model.items():
        if len(seeds) < 2:
            continue
        vals = list(seeds.values())
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        mk = "".join(w.capitalize() for w in model.split("_"))
        m[f"Seeds{mk}N"] = str(len(vals))
        m[f"Seeds{mk}BestValMean"] = f"{100 * mean:.2f}"
        m[f"Seeds{mk}BestValStd"] = f"{100 * std:.2f}"
        m[f"Seeds{mk}BestValMin"] = f"{100 * min(vals):.2f}"
        m[f"Seeds{mk}BestValMax"] = f"{100 * max(vals):.2f}"
    try:
        from mcugrad.models import cifar_mobilenet, mnist_cnn, param_count
        m["ParamsMnistCnn"] = f"{param_count(mnist_cnn()):,}"
        m["ParamsCifarMobilenet"] = f"{param_count(cifar_mobilenet()):,}"
        try:
            from mcugrad.models import cifar_resnet_tiny
            m["ParamsCifarResnetTiny"] = f"{param_count(cifar_resnet_tiny()):,}"
        except ImportError:
            pass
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


# --- M3/M7/M8 additions (append-only; the functions above are untouched) --------------------

def sci(s: str) -> str:
    """max_rel_err -> $a.b\\times10^{-k}$ (1 dp); exact zero prints as 0."""
    try:
        v = float(s)
    except (TypeError, ValueError):
        return tex(s or "PENDING")
    if v == 0:
        return "0"
    mant, exp = f"{v:.1e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def ir_passes(ir: list[dict[str, str]] | None) -> None:
    """paper/tables/ir_passes.tex from results/ir.csv: one row per (model, stage)."""
    rows, last = [], None
    # fold_const rows equal traced for every model, and the randinit block is one sentence
    # of prose (paper/notes/LENGTH_PLAN.md item 4); both stay in results/ir.csv.
    ir = [r for r in ir or [] if r["stage"] != "fold_const" and not r["model"].endswith("_randinit")]
    for r in ir:
        first = r["model"] != last
        if last is not None and first:
            rows.append(["\\midrule"])
        rows.append([f"\\texttt{{{tex(r['model'])}}}" if first else "", tex(r["stage"]),
                     num(r["n_nodes"], "int"), num(r["n_consts"], "int"),
                     num(r["bitexact_mismatches"], "int"), sci(r["max_rel_err"]),
                     f"{num(r['argmax_agree'], 'int')}/{num(r['n_images'], 'int')}"])
        last = r["model"]
    header = ["Model", "Stage", "Nodes", "Consts", "Mismatches", "Max rel.\\ err", "Argmax agree"]
    if not rows:
        rows = [["PENDING"] + [""] * (len(header) - 1)]
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule", " & ".join(header) + r" \\", "\\midrule"]
    lines += [r[0] if len(r) == 1 else " & ".join(r) + r" \\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    out = TABLES / "ir_passes.tex"
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({len(rows)} rows)")


def camel(s: str) -> str:
    return "".join(w.capitalize() for w in s.replace("-", "_").split("_"))


def size_sections(text: str) -> dict[str, int]:
    """`size -A` -> {section: bytes}; only for the .text macro (totals come from collect_static)."""
    import re
    return {n: int(sz) for n, sz, _ in re.findall(r"^(\.\S+)\s+(\d+)\s+(\d+)\s*$", text, re.M)}


def testset_bytes(model: str) -> int | None:
    """Flash bytes of the embedded test set: TESTSET_N * (MODEL_INPUT_BYTES + 1 label byte)."""
    import re
    d = ROOT / "firmware" / "generated" / model
    try:
        n = int(re.search(r"#define\s+TESTSET_N\s+(\d+)", (d / "testset.h").read_text()).group(1))
        b = int(re.search(r"#define\s+MODEL_INPUT_BYTES\s+(\d+)", (d / "model.h").read_text()).group(1))
    except (OSError, AttributeError):
        return None
    return n * (b + 1)


def extra_numbers(ir, t, p, dev, tflm) -> None:
    """Append the M3/M7/M8 macros to paper/tables/numbers.tex (written by numbers() above).
    Sources: ir.csv, train_curves.csv, planner.csv, device*.csv, results/sizes/*.size
    (via bench/collect_static.parse_size) and results/logs/host/*.log (via firmware/parse_uart).
    A source that is missing simply yields no macro, so the TeX build fails loudly."""
    m: dict[str, str] = {}
    for r in ir or []:
        k = f"Ir{camel(r['model'])}"
        st = camel(r["stage"])
        if r["stage"] == "traced":
            m[f"{k}N"] = num(r["n_images"], "int")
        m[f"{k}Nodes{st}"] = num(r["n_nodes"], "int")
        m[f"{k}Consts{st}"] = num(r["n_consts"], "int")
        m[f"{k}{st}Mismatch"] = num(r["bitexact_mismatches"], "int")
        m[f"{k}{st}MaxRelErr"] = sci(r["max_rel_err"])
    runs: dict[str, list[dict[str, str]]] = {}
    for r in t or []:
        runs.setdefault(r["run"], []).append(r)
    for run, rows in runs.items():
        k = f"Train{camel(run)}"
        best = max(rows, key=lambda r: (float(r["val_acc"]), -int(r["epoch"])))
        final = max(rows, key=lambda r: int(r["epoch"]))
        m[f"{k}BestEpoch"] = best["epoch"]
        m[f"{k}FinalTrainAcc"] = num(final["train_acc"], "pct")
        m[f"{k}WallHours"] = f"{float(final['wall_s']) / 3600:.1f}"
    peaks: dict[tuple[str, str], float] = {}
    for r in p or []:
        try:
            peaks[(r["model"], r["strategy"])] = float(r["peak_bytes"])
        except ValueError:
            pass
    for (model, strat), on in peaks.items():
        off = peaks.get((model, "no_planner"))
        if strat == "hill_climb" and off:
            m[f"PlannerSavingPct{camel(model)}"] = f"{100 * (off - on) / off:.1f}"
    for rows, tag in ((dev, ""), (tflm, "Tflm")):
        for r in rows or []:
            if r["board"] != "rp2040":
                continue
            # fusion=off rows get their own macro names so they cannot overwrite the fused ones
            suffix = "" if r.get("fusion", "on") == "on" else "Nofuse"
            gen_dir = r["model"] + ("_nofuse" if suffix else "")
            k = f"Rp{tag}{camel(r['model'])}{suffix}"
            if r["flash_bytes"].isdigit():
                m[f"Flash{k}"] = num(r["flash_bytes"], "kb")
                ts = testset_bytes(gen_dir)
                if ts is not None:
                    m[f"FlashModelOnly{k}"] = num(str(int(r["flash_bytes"]) - ts), "kb")
                    m[f"TestsetFlash{k}"] = num(str(ts), "kb")
            if r["static_ram_bytes"].isdigit():
                m[f"StaticRam{k}"] = num(r["static_ram_bytes"], "kb")
    try:
        from bench.collect_static import parse_size
        for f, k in ((RESULTS / "sizes" / "rp2040_mnist_cnn.size", "RpMnistCnn"),
                     (RESULTS / "sizes" / "tflm" / "rp2040_mnist_cnn.size", "RpTflmMnistCnn")):
            if f.exists():
                m[f"Text{k}"] = num(str(size_sections(f.read_text())[".text"]), "kb")
        f = RESULTS / "sizes" / "tflm" / "rp2040_mnist_cnn.tight-arena-10368.size"
        if f.exists():
            m["StaticRamRpTflmMnistCnnTightArena"] = num(str(parse_size(f.read_text())["static_ram_bytes"]), "kb")
    except Exception as e:  # noqa: BLE001
        print(f"note: size macros unavailable ({e})")
    try:
        sys.path.insert(0, str(ROOT / "firmware"))
        from parse_uart import parse as parse_log
        for f in sorted((RESULTS / "logs" / "host").glob("tflm_host_*.log")):
            kv = parse_log(f.read_text(errors="replace"))
            k = camel(kv["model"])
            m[f"HostTflmArena{k}"] = num(kv["arena_bytes"], "int")
            m[f"HostTflmAcc{k}"] = num(kv["accuracy"], "pct")
    except Exception as e:  # noqa: BLE001
        print(f"note: host TFLM log macros unavailable ({e})")
    digits = str.maketrans({d: w for d, w in zip("0123456789", "Zero One Two Three Four Five Six Seven Eight Nine".split())})
    out = TABLES / "numbers.tex"
    existing = out.read_text() if out.exists() else "% generated by bench/make_tables.py -- do not edit\n"
    lines = [f"\\newcommand{{\\{k.translate(digits)}}}{{{v}}}" for k, v in sorted(m.items())
             if f"\\newcommand{{\\{k.translate(digits)}}}" not in existing]
    out.write_text(existing + "\n".join(lines) + "\n")
    print(f"appended {len(lines)} macros to {out}")


def pend(s: str, kind: str) -> str:
    """num() but a non-numeric cell prints as --- (PENDING DEVICE), to keep merged tables narrow."""
    try:
        float(s)
    except (TypeError, ValueError):
        return "---"
    return num(s, kind)


def device(dev: list[dict[str, str]] | None) -> None:
    """paper/tables/device.tex: device_latency + device_memory merged (LENGTH_PLAN item 1).
    Flash is model-only (ELF total minus the embedded test set); randinit rows are omitted
    because its accuracy is never reported."""
    rows = []
    for r in dev or []:
        if r["fusion"] != "on" or r["planner"] != "on" or r["model"].endswith("_randinit"):
            continue
        ts = testset_bytes(r["model"])
        flash = pend(str(int(r["flash_bytes"]) - ts), "kb") if r["flash_bytes"].isdigit() and ts else "---"
        rows.append([tex(r["board"]), tex(r["runtime"]), tex(r["model"]), flash,
                     pend(r["static_ram_bytes"], "kb"), pend(r["arena_bytes"], "kb"),
                     pend(r["us_median"], "ms"), pend(r["acc"], "pct")])
    write("device", "lllrrrrr",
          ["Board", "Runtime", "Model", "Flash", "RAM", "Arena", "ms", "Acc."], rows)  # units in the caption


def quant(q: list[dict[str, str]] | None, h: list[dict[str, str]] | None) -> None:
    """paper/tables/quant.tex: quant_accuracy + host_bitexact merged (LENGTH_PLAN item 5)."""
    bit = {r["model"]: f"{num(r['mismatches'], 'int')} / {num(r['n_images'], 'int')}" for r in h or []}
    rows = [
        [tex(r["model"]), tex(r["scheme"]), num(r["calib_n"], "int"), num(r["fp32_acc"], "pct"),
         num(r["int8_acc"], "pct"), num(r["per_layer_acc_drop"], "pct"), bit.get(r["model"], "PENDING")]
        for r in q or [] if r["layer"] == "all"
    ]
    write("quant", "llrrrrr",
          ["Model", "Scheme", "Calib. $n$", "fp32 (\\%)", "int8 (\\%)", "Drop (pp)", "C$\\neq$sim / $n$"], rows)


def codegen_numbers() -> None:
    """results/codegen.csv -> \\Codegen{Model}{Arena,IntAcc,N} macros (appended to numbers.tex).
    Rows for <model>_nofuse become ...Nofuse... names, so fused and unfused never collide."""
    rows = read("codegen.csv")
    if not rows:
        return
    m: dict[str, str] = {}
    for r in rows:
        mk = camel(r["model"])
        m[f"Codegen{mk}Arena"] = num(r["arena"], "int")
        m[f"Codegen{mk}IntAcc"] = num(r["int8_acc"], "pct")
        m[f"Codegen{mk}N"] = num(r["n"], "int")
    fused = {r["model"]: r for r in rows if r["fusion"] == "on"}
    for r in rows:
        base = r["model"].removesuffix("_nofuse")
        if r["fusion"] == "off" and base in fused:
            on, off = float(fused[base]["arena"]), float(r["arena"])
            m[f"Codegen{camel(base)}NofuseArenaPct"] = f"{100 * (off / on - 1):.1f}"
            m[f"Codegen{camel(base)}NofuseAccDrop"] = f"{100 * (float(fused[base]['int8_acc']) - float(r['int8_acc'])):.2f}"
    digits = str.maketrans({d: w for d, w in zip("0123456789", "Zero One Two Three Four Five Six Seven Eight Nine".split())})
    with (TABLES / "numbers.tex").open("a") as f:
        f.write("".join(f"\\newcommand{{\\{k.translate(digits)}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"appended {len(m)} codegen macros")


def main_extra() -> None:
    """Run after main(): the IR pass table, the merged tables and the extra scalar macros."""
    ir_passes(read("ir.csv"))
    device(read("device.csv"))
    quant(read("quant.csv"), read("host_bitexact.csv"))
    # both runtimes now share results/device.csv (bench/collect_static.py); split them here so
    # the Rp* / RpTflm* macro names stay what they were when tflm had its own CSV.
    dev = read("device.csv") or []
    extra_numbers(read("ir.csv"), read("train_curves.csv"), read("planner.csv"),
                  [r for r in dev if r["runtime"] == "mcugrad"],
                  [r for r in dev if r["runtime"] == "tflm"])
    codegen_numbers()


if __name__ == "__main__":
    main_extra()
