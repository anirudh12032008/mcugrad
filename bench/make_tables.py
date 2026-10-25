#!/usr/bin/env python3
"""Generate paper/tables/*.tex (booktabs tabular bodies) from results/*.csv.

stdlib only. A missing CSV yields a one-row PENDING table so the paper always compiles.
Usage: python bench/make_tables.py [results_dir] [tables_dir]
"""

from __future__ import annotations

import csv
import re
import statistics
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
    """Fusion/planner rows of the emitted mcugrad images: arena and model-only flash (ELF total
    minus the embedded test set). Latency is omitted until a board fills it; randinit omitted."""
    rows = []
    for r in dev or []:
        if r["runtime"] != "mcugrad" or "_randinit" in r["model"]:
            continue
        ts = testset_bytes(r["model"])
        flash = str(int(r["flash_bytes"]) - ts) if r["flash_bytes"].isdigit() and ts else ""
        rows.append([tex(r["board"]), tex(r["model"].removesuffix("_nofuse")), tex(r["fusion"]),
                     tex(r["planner"]), num(r["arena_bytes"], "kb"), pend(flash, "kb")])
    write("ablations", "llllrr", ["Board", "Model", "Fusion", "Planner", "Arena", "Flash"], rows)


def host_bitexact(h: list[dict[str, str]] | None) -> None:
    rows = [[tex(r["model"]), num(r["n_images"], "int"), num(r["mismatches"], "int")] for r in h or []]
    write("host_bitexact", "lrr", ["Model", "Images", "Mismatches"], rows)


def run_complete(run: str) -> bool:
    """True if results/logs/<run>.jsonl logged as many epochs as its header planned."""
    import json
    path = RESULTS / "logs" / f"{run}.jsonl"
    if not path.exists():
        return True  # pre-header runs: trust train_curves.csv
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    planned = next((x["meta"]["epochs"] for x in lines if x.get("header")), None)
    return planned is None or max((x.get("epoch", 0) for x in lines), default=0) >= planned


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
    # best-val selection uses the test split (it is the validation set): report the largest
    # best-minus-final gap over completed runs so the paper can bound that selection effect
    gaps = []
    for run, (v, _e) in best.items():
        if not run_complete(run):
            continue  # still training: its best-so-far is not a result
        last = max((r for r in t if r["run"] == run), key=lambda r: int(r["epoch"]))
        gaps.append(v - float(last["val_acc"]))
        mk = "".join(w.capitalize() for w in run.replace("-", "_").split("_"))
        m[f"Train{mk}BestVal"] = f"{100 * v:.2f}"
        m[f"Train{mk}Epochs"] = str(max(int(r["epoch"]) for r in t if r["run"] == run))
    if gaps:
        m["TrainBestFinalMaxGap"] = f"{100 * max(gaps):.2f}"
    # Across seeds of one recipe: runs named <recipe>-s<seed> (bench/train.py) group by <recipe>,
    # so a 10-epoch MNIST sweep never merges with the 5-epoch seeds. Mean, sample std and a
    # two-sided 95% Student-t interval on the mean of best val acc, if >= 2 seeds.
    t95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    by_recipe: dict[str, dict[str, float]] = {}
    for r in t or []:
        recipe, _, seed = r["run"].rpartition("-s")
        if not recipe or not seed.isdigit() or not run_complete(r["run"]):
            continue  # e.g. mnist-sgd-s0-aborted12, or a run still training
        d = by_recipe.setdefault(recipe, {})
        d[seed] = max(d.get(seed, 0.0), float(r["val_acc"]))
    for recipe, seeds in by_recipe.items():
        if len(seeds) < 2:
            continue
        vals = list(seeds.values())
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        mk = "".join(w.capitalize() for w in recipe.replace("-", "_").split("_"))
        m[f"Seeds{mk}N"] = str(len(vals))
        m[f"Seeds{mk}BestValMean"] = f"{100 * mean:.2f}"
        m[f"Seeds{mk}BestValStd"] = f"{100 * std:.2f}"
        m[f"Seeds{mk}BestValCi"] = f"{100 * t95.get(len(vals) - 1, 1.96) * std / len(vals) ** 0.5:.2f}"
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


def extra_numbers(ir, t, p, dev, tflm, others=None) -> None:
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
        if not run_complete(run):
            continue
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
    # others: {macro tag: rows} for the extra baselines (tflm_ref -> TflmRef, onnx2c -> OnnxTwoc)
    for rows, tag in ((dev, ""), (tflm, "Tflm"), *((v, k) for k, v in (others or {}).items())):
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
                     pend(r["static_ram_bytes"], "kb"), pend(r["arena_bytes"], "kb")])
    # latency/accuracy stay in device.csv; the paper table is footprint only until a board runs
    write("device", "lllrrr", ["Board", "Runtime", "Model", "Flash", "RAM", "Arena"], rows)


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
    ablations(read("device.csv"))
    quant(read("quant.csv"), read("host_bitexact.csv"))
    # both runtimes now share results/device.csv (bench/collect_static.py); split them here so
    # the Rp* / RpTflm* macro names stay what they were when tflm had its own CSV.
    dev = read("device.csv") or []
    extra_numbers(read("ir.csv"), read("train_curves.csv"), read("planner.csv"),
                  [r for r in dev if r["runtime"] == "mcugrad"],
                  [r for r in dev if r["runtime"] == "tflm"],
                  {"TflmRef": [r for r in dev if r["runtime"] == "tflm_ref"],
                   "OnnxTwoc": [r for r in dev if r["runtime"] == "onnx2c"]})
    codegen_numbers()
    scale_rounding(read("scale_rounding.csv"), read("quant.csv"))
    emulated_numbers(read("emulated.csv"))


def scale_rounding(sr: list[dict[str, str]] | None, q: list[dict[str, str]] | None) -> None:
    """paper/tables/scale_rounding.tex + ScaleRnd* macros (results/scale_rounding.csv), and 95%
    normal-approximation half-widths for the full-test-set accuracies in quant.csv (n=10,000)."""
    m: dict[str, str] = {}
    for r in q or []:
        if r["layer"] != "all":
            continue
        mk = "" if r["model"] == "mnist_cnn" else camel(r["model"])
        k = camel(r["scheme"])
        for col, name in (("fp32_acc", f"Quant{mk}FpAccCi"), ("int8_acc", f"Quant{mk}Int{k}AccCi")):
            pv = float(r[col])
            m[name] = f"{100 * 1.96 * (pv * (1 - pv) / 10000) ** 0.5:.2f}"
    rows = []
    agg = {"All": sr or [], "Trained": [r for r in sr or [] if r["trained"] == "1"],
           "Randinit": [r for r in sr or [] if r["trained"] == "0"]}
    for r in sr or []:
        if r["trained"] == "1":  # untrained controls are summarized by the ScaleRndRandinit* macros
            rows.append([tex(r["label"]), r["fusion"], f"{int(r['mults_diff']):,} / {int(r['n_mults']):,}",
                         f"{int(r['images_logit_diff']):,} / {int(r['n_images']):,}",
                         f"{int(r['logits_diff']):,}", r["max_abs_logit_diff"], r["argmax_flips"],
                         f"{100 * (float(r['acc_f64']) - float(r['acc_f32'])):+.2f}"])
        mk = camel(r["label"].replace("-", "_"))
        for c in ("n_images", "n_mults", "mults_diff", "images_logit_diff", "logits_diff",
                  "argmax_flips", "max_abs_logit_diff"):
            m[f"ScaleRnd{mk}{camel(c)}"] = f"{int(r[c]):,}"
        m[f"ScaleRnd{mk}ActsDiffPpm"] = (f"{1e6 * int(r['acts_diff']) / int(r['acts_total']):.1f}"
                                         if int(r["acts_total"]) else "0")
    for name, rs in agg.items():
        if not rs:
            continue
        m[f"ScaleRnd{name}Models"] = str(len(rs))
        m[f"ScaleRnd{name}Checkpoints"] = str(len({r["label"].removesuffix("-nofuse") for r in rs}))
        m[f"ScaleRnd{name}Archs"] = str(len({r["model"] for r in rs}))
        for c in ("n_images", "n_mults", "mults_diff", "images_logit_diff", "logits_diff",
                  "argmax_flips", "weights_diff", "bias_diff", "zp_diff"):
            m[f"ScaleRnd{name}{camel(c)}"] = f"{sum(int(r[c]) for r in rs):,}"
        m[f"ScaleRnd{name}GraphsWithDiff"] = str(sum(int(r["images_logit_diff"]) > 0 for r in rs))
        m[f"ScaleRnd{name}MaxAbsLogitDiff"] = str(max(int(r["max_abs_logit_diff"]) for r in rs))
        m[f"ScaleRnd{name}MultsDiffPct"] = f"{100 * sum(int(r['mults_diff']) for r in rs) / max(1, sum(int(r['n_mults']) for r in rs)):.1f}"
        m[f"ScaleRnd{name}ImagesDiffPct"] = f"{100 * sum(int(r['images_logit_diff']) for r in rs) / max(1, sum(int(r['n_images']) for r in rs)):.2f}"
        m[f"ScaleRnd{name}MaxRelMult"] = sci(f"{max(float(r['max_rel_mult_diff']) for r in rs):.2g}")
    write("scale_rounding", "llrrrrrr",
          ["Checkpoint", "Fusion", "Mult.\\ diff", "Img.\\ diff", "Logits", "Max", "Flips", "$\\Delta$acc"],
          rows)
    digits = str.maketrans({d: w for d, w in zip("0123456789", "Zero One Two Three Four Five Six Seven Eight Nine".split())})
    with (TABLES / "numbers.tex").open("a") as f:
        f.write("".join(f"\\newcommand{{\\{k.translate(digits)}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"appended {len(m)} scale-rounding / CI macros")


def emulated_numbers(e: list[dict[str, str]] | None) -> None:
    """Emu* macros from results/emulated.csv (QEMU retired instructions, NOT latency)."""
    m: dict[str, str] = {}
    isa = {"armv6m": "Arm", "xtensa-lx7": "Xt"}
    got: dict[tuple[str, str, str], float] = {}
    raw: list[float] = []
    for r in e or []:
        a, rt, model = isa.get(r["isa"]), camel(r["runtime"]), r["model"]
        if not a or not r["instr_median"].isdigit():
            continue
        got[(a, rt, model)] = float(r["instr_median"])
        k = f"Emu{a}{rt}{camel(model)}"
        m[f"{k}MInstr"] = f"{float(r['instr_median']) / 1e6:.1f}"
        m[f"{k}Identical"] = r["logits_identical_vs_host"].replace("/", " of ")
    for (a, rt, model), v in got.items():
        t = got.get((a, "Tflm", model))
        if rt == "Mcugrad" and t and not model.endswith("_nofuse"):
            m[f"Emu{a}Ratio{camel(model)}"] = f"{t / v:.2f}"
            raw.append(t / v)  # min/max from the unrounded ratio: rounding 3.0525 to 3.05 then to 3.0 was wrong
        f = got.get((a, "Mcugrad", model.removesuffix("_nofuse")))
        if rt == "Mcugrad" and model.endswith("_nofuse") and f:
            m[f"Emu{a}NofuseRatio{camel(model.removesuffix('_nofuse'))}"] = f"{v / f:.2f}"
    if raw:
        m["EmuRatioMin"], m["EmuRatioMax"] = f"{min(raw):.1f}", f"{max(raw):.1f}"
        m["EmuRuns"] = str(len(e or []))
    digits = str.maketrans({d: w for d, w in zip("0123456789", "Zero One Two Three Four Five Six Seven Eight Nine".split())})
    with (TABLES / "numbers.tex").open("a") as f:
        f.write("".join(f"\\newcommand{{\\{k.translate(digits)}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"appended {len(m)} emulation macros")


if __name__ == "__main__":
    main_extra()


# --- linker-map flash attribution (append-only; the functions above are untouched) ----------

def _append_macros(m: dict[str, str], what: str) -> None:
    digits = str.maketrans({d: w for d, w in zip("0123456789", "Zero One Two Three Four Five Six Seven Eight Nine".split())})
    with (TABLES / "numbers.tex").open("a") as f:
        f.write("".join(f"\\newcommand{{\\{k.translate(digits)}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"appended {len(m)} {what} macros")


def linkmap(rows: list[dict[str, str]] | None) -> None:
    """results/sizes/linkmap.csv -> Linkmap{Rp,Esp}{Runtime}{Model}{Model,Runtime,Platform,Testset}
    (bytes) and ...ModelRuntimeKb, plus paper/tables/linkmap.tex (KB; randinit rows omitted)."""
    board = {"rp2040": "Rp", "esp32s3": "Esp"}
    builds: dict[tuple[str, str, str], dict[str, int]] = {}
    for r in rows or []:
        builds.setdefault((r["target"], r["runtime"], r["model"]), {})[r["group"]] = int(r["flash_bytes"])
    m: dict[str, str] = {}
    table = []
    for (tgt, rt, model), g in builds.items():
        k = f"Linkmap{board[tgt]}{camel(rt)}{camel(model)}"
        for grp in ("model", "runtime", "platform", "testset"):
            m[f"{k}{camel(grp)}"] = num(str(g[grp]), "int")
        m[f"{k}ModelRuntimeKb"] = num(str(g["model"] + g["runtime"]), "kb")
        if not model.endswith("_randinit"):
            table.append([tex(tgt), tex(rt), tex(model)] +
                         [num(str(g[x]), "kb") for x in ("model", "runtime", "platform", "testset")] +
                         [num(str(g["model"] + g["runtime"]), "kb")])
    table.sort(key=lambda r: (r[0], r[2], r[1]))
    write("linkmap", "lllrrrrr",
          ["Board", "Runtime", "Model", "Model", "Runtime", "Platform", "Test set", "M+R"], table)
    if m:
        _append_macros(m, "linker-map")


if __name__ == "__main__":
    linkmap(read("sizes/linkmap.csv"))


# --- random-model fuzzing of the compiler (append-only) ------------------------------------

def fuzz_numbers(rows: list[dict[str, str]] | None) -> None:
    """results/fuzz_codegen.csv (one row per seed) -> Fuzz* macros."""
    if not rows:
        return
    agree = [tuple(map(int, r["fp32_argmax_agree"].split("/"))) for r in rows if r["fp32_argmax_agree"]]
    _append_macros({
        "FuzzModels": num(str(len(rows)), "int"),
        "FuzzOk": num(str(sum(r["stage"] == "ok" for r in rows)), "int"),
        "FuzzRejected": num(str(sum(r["stage"] == "rejected" for r in rows)), "int"),
        "FuzzCompileOk": num(str(sum(r["compile_ok"] == "1" for r in rows)), "int"),
        "FuzzInputs": num(str(sum(int(r["n_inputs"]) for r in rows)), "int"),
        "FuzzBytes": num(str(sum(int(r["n_logits"]) for r in rows)), "int"),
        "FuzzBytesDiff": num(str(sum(int(r["n_mismatched_logits"]) for r in rows)), "int"),
        "FuzzFpArgmaxAgree": num(str(sum(a for a, _ in agree)), "int"),
        "FuzzFpArgmaxN": num(str(sum(b for _, b in agree)), "int"),
    }, "fuzz")


if __name__ == "__main__":
    fuzz_numbers(read("fuzz_codegen.csv"))


# --- emulation calibration factor (append-only) ---------------------------------------------

def emu_tick(e: list[dict[str, str]] | None) -> None:
    """EmuXtInstrPerTick: the Xtensa CCOUNT calibration factor, parsed from emulated.csv's
    instr_unit (`insn=25xCCOUNT@icount0`); refuses to emit if the runs disagree."""
    import re
    f = {m.group(1) for r in e or [] if (m := re.match(r"insn=(\d+)xCCOUNT", r["instr_unit"]))}
    if len(f) == 1:
        _append_macros({"EmuXtInstrPerTick": f.pop()}, "emulation calibration")


if __name__ == "__main__":
    emu_tick(read("emulated.csv"))


# --- host TFLM comparison scope (append-only) ------------------------------------------------

def host_tflm_n() -> None:
    """HostTflmN{Model}: images in each host TFLM run (results/logs/host/tflm_host_*.log), the
    scope of the generated-C-vs-TFLM logit agreement."""
    sys.path.insert(0, str(ROOT / "firmware"))
    from parse_uart import parse as parse_log
    m = {}
    for f in sorted((RESULTS / "logs" / "host").glob("tflm_host_*.log")):
        kv = parse_log(f.read_text(errors="replace"))
        m[f"HostTflmN{camel(kv['model'])}"] = num(kv["n_images"], "int")
    if m:
        _append_macros(m, "host TFLM scope")


if __name__ == "__main__":
    host_tflm_n()


# --- device latency / accuracy / stack / energy macros (append-only) --------------------------

TODO_MEASURE = r"\todo{MEASURE}"
_BOARD = {"rp2040": "Rp", "esp32s3": "Esp"}


_NUM = re.compile(r"[0-9]+(\.[0-9]+)?")  # plain non-negative decimals only: no nan/inf/e-notation/sign


def _f(s) -> float | None:
    """A csv cell as a float, or None for PENDING DEVICE / empty / absent / anything not a plain decimal."""
    return float(s) if isinstance(s, str) and _NUM.fullmatch(s) else None


def _val(s, fmt) -> str:
    """fmt(float) for a plain-decimal cell, \\todo{MEASURE} for PENDING DEVICE / empty / absent / nan / inf."""
    v = _f(s)
    return TODO_MEASURE if v is None else fmt(v)


def _runs(s) -> list[float] | None:
    """us_run_medians cell 'a;b;c;d;e' -> floats, None unless every part is a plain decimal."""
    v = [_f(p) for p in s.split(";")] if isinstance(s, str) else []
    return v if v and None not in v else None


def _leg_l(a: dict[str, str], b: dict[str, str]) -> str:
    """Leg L of runtime row a against b: holds / refuted / inconclusive (run-median ranges
    [min,max] overlap, touching included) / \\todo{MEASURE} while either side is pending."""
    ua, ub = _f(a.get("us_median")), _f(b.get("us_median"))
    ra, rb = _runs(a.get("us_run_medians")), _runs(b.get("us_run_medians"))
    if ua is None or ub is None or ra is None or rb is None:
        return TODO_MEASURE
    if min(ra) <= max(rb) and min(rb) <= max(ra):
        return "inconclusive"
    return "holds" if ua < ub else "refuted"


_FIELDS = {  # Field -> (device.csv column, formatter)
    "UsMedian": ("us_median", lambda v: f"{v:,.0f}"),
    "MsMedian": ("us_median", lambda v: f"{v / 1000:.1f}"),
    "CyclesMedian": ("cycles_median", lambda v: f"{v:,.0f}"),
    "Acc": ("acc", lambda v: f"{100 * v:.2f}"),
    "N": ("n", lambda v: f"{v:,.0f}"),
    "StackBytes": ("stack_bytes", lambda v: f"{v:,.0f}"),
    "ClockMhz": ("clock_hz", lambda v: f"{v / 1e6:.0f}"),
    "ArenaKb": ("arena_bytes", lambda v: f"{v / 1024:,.0f}"),
    "StaticRamKb": ("static_ram_bytes", lambda v: f"{v / 1024:,.0f}"),
    "FlashKb": ("flash_bytes", lambda v: f"{v / 1024:,.0f}"),
    # harness v2 columns (bench/collect_static.py appends them; absent in an older device.csv -> todo)
    "Correct": ("correct", lambda v: f"{v:,.0f}"),
    "StackInferBytes": ("stack_infer_bytes", lambda v: f"{v:,.0f}"),
    "ClockMeasuredMhz": ("clock_measured_khz", lambda v: f"{v / 1000:.1f}"),
}


def device_macros(dev, energy) -> dict[str, str]:
    m: dict[str, str] = {}
    rows = [(_BOARD[r["board"]], camel(r["runtime"]), camel(r["model"]),
             "" if r["fusion"] == "on" else "Nofuse", r)
            for r in dev or [] if r["planner"] == "on" and r["board"] in _BOARD]
    for b, rt, mod, nf, r in rows:
        for field, (col, fmt) in _FIELDS.items():
            if field == "CyclesMedian" and b == "Rp":
                continue  # RP2040 cycles would be time_us_64()*125 (no DWT on the M0+): not emitted
            m[f"Dev{b}{rt}{mod}{nf}{field}"] = _val(r.get(col), fmt)
        m[f"Dev{b}{rt}{mod}{nf}RunSpreadPct"] = _spread_pct(r)
        m[f"Dev{b}{rt}{mod}{nf}OutHash"] = _hash8(r.get("out_hash")) or TODO_MEASURE
        # peak RAM = static RAM + stack high-water mark; todo while either is pending.
        # "KB" in these macros is KiB (divisor 1024), as in StaticRamKb / ArenaKb / FlashKb above.
        pk = _peak(r)
        m[f"DevPeakRam{b}{rt}{mod}{nf}"] = TODO_MEASURE if pk is None else f"{pk / 1024:,.0f}"
        if not nf:
            m[f"Energy{b}{rt}{mod}Uj"] = m[f"Energy{b}{rt}{mod}Mw"] = TODO_MEASURE
    ours = {(b, mod): r for b, rt, mod, nf, r in rows if rt == "Mcugrad" and not nf}
    for b, rt, mod, nf, r in rows:
        if rt != "Mcugrad" and not nf and (b, mod) in ours:
            us, uo = _f(r.get("us_median")), _f(ours[(b, mod)].get("us_median"))
            if _leg_l(ours[(b, mod)], r) == "inconclusive":
                m[f"DevLatRatio{b}{rt}{mod}"] = "inconclusive"  # the run-median ranges overlap: no ratio claim
            else:
                m[f"DevLatRatio{b}{rt}{mod}"] = TODO_MEASURE if us is None or not uo else f"{us / uo:.2f}"
    m["DevRowsTotal"] = str(len(dev or []))
    m["DevRowsMeasured"] = str(sum(_val(r["us_median"], str) != TODO_MEASURE for r in dev or []))
    for r in energy or []:
        k = f"Energy{_BOARD.get(r['board'], camel(r['board']))}{camel(r['runtime'])}{camel(r['model'])}"
        m[f"{k}Uj"] = _val(r["energy_uj_median"], lambda v: f"{v:,.0f}")
        m[f"{k}Mw"] = _val(r["power_mw_mean"], lambda v: f"{v:.1f}")
    return m


def device_latency_todo(dev) -> None:
    """paper/tables/device_latency.tex: Board | Runtime | Model | Latency | Acc | Stack, with
    \\todo{MEASURE} (not ---) in pending cells. Overwrites the older 8-column table; randinit
    omitted (its accuracy is never reported), as in device.tex."""
    rows = [[tex(r["board"]), tex(r["runtime"]), tex(r["model"]),
             _val(r["us_median"], lambda v: f"{v / 1000:.2f}"),
             _val(r["acc"], lambda v: f"{100 * v:.2f}"),
             _val(r["stack_bytes"], lambda v: f"{v:,.0f}")]
            for r in dev or [] if r["fusion"] == "on" and r["planner"] == "on"
            and not r["model"].endswith("_randinit")]
    write("device_latency", "lllrrr",
          ["Board", "Runtime", "Model", "Latency (ms)", "Acc (\\%)", "Stack (B)"], rows)


def _hash8(s) -> str | None:
    """out_hash cell -> 8 lowercase hex chars (an optional 0x prefix is dropped), else None."""
    m = re.fullmatch(r"(?:0x)?([0-9a-fA-F]{8})", s) if isinstance(s, str) else None
    return m.group(1).lower() if m else None


def _spread_pct(r: dict[str, str]) -> str:
    """(max - min) / median of the per-run medians * 100, one decimal."""
    v = _runs(r.get("us_run_medians"))
    med = statistics.median(v) if v else 0
    return f"{(max(v) - min(v)) / med * 100:.1f}" if v and med else TODO_MEASURE


def _peak(r: dict[str, str]) -> float | None:
    """Peak RAM in bytes = static RAM + stack high-water mark; None while either is pending."""
    sr, sk = _f(r.get("static_ram_bytes")), _f(r.get("stack_bytes"))
    return None if sr is None or sk is None else sr + sk


def _lt_both(x: float | None, y1: float | None, y2: float | None) -> str:
    """holds iff x < y1 and x < y2 (equal is not smaller); todo while any is pending."""
    if x is None or y1 is None or y2 is None:
        return TODO_MEASURE
    return "holds" if x < y1 and x < y2 else "refuted"


def _flash_mr(groups: dict[str, str]) -> float | None:
    """Link-map model + runtime flash of one build (test set and platform excluded)."""
    a, b = _f(groups.get("model")), _f(groups.get("runtime"))
    return None if a is None or b is None else a + b


def _flag(s) -> bool | None:
    s = s.strip().lower() if isinstance(s, str) else ""
    return True if s in ("1", "yes", "true") else False if s in ("0", "no", "false") else None


def _leg_a(a: dict[str, str], b: dict[str, str]) -> str:
    """Leg A, a (mcugrad) against b (tflm_ref): equal `correct` and `out_hash`, and, where the
    column exists, out_hash_runs_equal true on both. Any definite difference refutes (even while
    other cells are pending); otherwise pending cells keep it open."""
    ca, cb = _f(a.get("correct")), _f(b.get("correct"))
    ha, hb = _hash8(a.get("out_hash")), _hash8(b.get("out_hash"))
    flags = [_flag(r["out_hash_runs_equal"]) for r in (a, b) if "out_hash_runs_equal" in r]
    if (ca is not None and cb is not None and ca != cb) or (ha and hb and ha != hb) or False in flags:
        return "refuted"
    if None in (ca, cb, ha, hb) or None in flags:
        return TODO_MEASURE
    return "holds"


def _differs(a: dict[str, str], b: dict[str, str]) -> str:
    """yes / no / todo: do the optimised-kernel TFLM outputs (a) differ from the reference ones (b)?"""
    ca, cb = _f(a.get("correct")), _f(b.get("correct"))
    ha, hb = _hash8(a.get("out_hash")), _hash8(b.get("out_hash"))
    if (ca is not None and cb is not None and ca != cb) or (ha and hb and ha != hb):
        return "yes"
    return TODO_MEASURE if None in (ca, cb, ha, hb) else "no"


_CLAIM_MODELS = ("mnist_cnn", "cifar_mobilenet")


def claim_macros(dev, linkmap_rows) -> dict[str, str]:
    """The pre-registered verdicts (SPEC 2, DESIGN 6.4): DevClaim<Rp|Esp><Model><L|R|F|A> per
    cell, DevTflmOptOutputDiffers<Board><Model>, DevClaimOverall and DevClaimLegs{Holds,Refuted,
    Inconclusive,Pending}. L/R/A read device.csv (fused, planned rows), F the linker-map
    model+runtime split. Overall: refuted if any leg is refuted; holds iff all 16 hold; else todo
    while any leg is pending, else inconclusive."""
    by = {(r["board"], r["runtime"], r["model"]): r for r in dev or []
          if r.get("fusion", "on") == "on" and r.get("planner", "on") == "on"}
    groups: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in linkmap_rows or []:
        groups.setdefault((r["target"], r["runtime"], r["model"]), {})[r["group"]] = r["flash_bytes"]
    m: dict[str, str] = {}
    legs: list[str] = []
    for board, b in _BOARD.items():
        for model in _CLAIM_MODELS:
            ours, tf, tr = (by.get((board, rt, model), {}) for rt in ("mcugrad", "tflm", "tflm_ref"))
            fl = [_flash_mr(groups.get((board, rt, model), {})) for rt in ("mcugrad", "tflm", "tflm_ref")]
            v = {"L": _leg_l(ours, tr), "R": _lt_both(_peak(ours), _peak(tf), _peak(tr)),
                 "F": _lt_both(*fl), "A": _leg_a(ours, tr)}
            for name, verdict in v.items():
                m[f"DevClaim{b}{camel(model)}{name}"] = verdict
            m[f"DevTflmOptOutputDiffers{b}{camel(model)}"] = _differs(tf, tr)
            legs += v.values()
    n = {k: legs.count(k) for k in ("holds", "refuted", "inconclusive", TODO_MEASURE)}
    m["DevClaimLegsHolds"], m["DevClaimLegsRefuted"] = str(n["holds"]), str(n["refuted"])
    m["DevClaimLegsInconclusive"], m["DevClaimLegsPending"] = str(n["inconclusive"]), str(n[TODO_MEASURE])
    m["DevClaimOverall"] = ("refuted" if n["refuted"] else "holds" if n["holds"] == len(legs)
                            else TODO_MEASURE if n[TODO_MEASURE] else "inconclusive")
    return m


def device_numbers() -> None:
    """Dev*/Energy* macros appended to numbers.tex, plus the \\todo fallback right after its
    header line (\\AtBeginDocument + \\providecommand: main.tex or a package may define \\todo itself) and the latency table."""
    dev = read("device.csv")
    _append_macros({**device_macros(dev, read("energy.csv")), **claim_macros(dev, read("sizes/linkmap.csv"))},
                   "device/energy/claim")
    p = TABLES / "numbers.tex"
    head, _, rest = p.read_text().partition("\n")
    line = "\\AtBeginDocument{\\providecommand{\\todo}[1]{\\textbf{[#1]}}}"
    if line not in rest:
        p.write_text(f"{head}\n{line}\n{rest}")
    device_latency_todo(dev)


if __name__ == "__main__":
    device_numbers()


# --- derived device macros (append-only): tightened TFLM arena, paired fusion test, emulation vs device --------

def _tflm_arena_capacity(model: str) -> int | None:
    """Shipped TFLM arena capacity: TFLM_ARENA_BYTES in firmware/tflm/models/<model>_model.h (written by
    bench/export_tflite.py as 4 * planner peak + 16 KiB). The firmware prints the same value as
    arena_capacity_bytes in every TFLM device log (results/logs/device/tflm*/)."""
    p = ROOT / "firmware" / "tflm" / "models" / f"{model}_model.h"
    if not p.exists():
        return None
    m = re.search(r"#define TFLM_ARENA_BYTES (\d+)", p.read_text())
    return int(m.group(1)) if m else None


def tight_arena_macros(dev) -> dict[str, str]:
    """Leg R re-derived with TFLM's arena tightened from its shipped capacity to the use the board
    reported (device.csv arena_bytes = interpreter.arena_used_bytes()): tight peak RAM = static RAM
    - (capacity - used) + stack high-water. A derivation, not a measurement: the two-pass right-sizing
    of docs/DEVICE_RUNBOOK.md was not run for the committed captures, which carry the shipped capacity.
    DevPeakRamTight<Rp|Esp><Tflm|TflmRef><Model> (KiB), DevTflmArenaUsed..., DevTflmArenaCapacity<Model>,
    DevClaimRTight<Rp|Esp><Model>, DevClaimRTightMarginPct..., DevClaimRTightHolds, DevClaimRTightMinMarginPct."""
    by = {(r["board"], r["runtime"], r["model"]): r for r in dev or []
          if r.get("fusion", "on") == "on" and r.get("planner", "on") == "on"}
    m: dict[str, str] = {}
    margins: list[float] = []
    holds = 0
    for board, b in _BOARD.items():
        for model in _CLAIM_MODELS:
            cap = _tflm_arena_capacity(model)
            m[f"DevTflmArenaCapacity{camel(model)}"] = TODO_MEASURE if cap is None else f"{cap:,}"
            ours = _peak(by.get((board, "mcugrad", model), {}))
            tight: dict[str, float | None] = {}
            for rt in ("tflm", "tflm_ref"):
                r = by.get((board, rt, model), {})
                sr, used, sk = _f(r.get("static_ram_bytes")), _f(r.get("arena_bytes")), _f(r.get("stack_bytes"))
                t = None if cap is None or sr is None or used is None or sk is None else sr - (cap - used) + sk
                tight[rt] = t
                m[f"DevTflmArenaUsed{b}{camel(rt)}{camel(model)}"] = TODO_MEASURE if used is None else f"{used:,.0f}"
                m[f"DevPeakRamTight{b}{camel(rt)}{camel(model)}"] = TODO_MEASURE if t is None else f"{t / 1024:.1f}"
            v = _lt_both(ours, tight["tflm"], tight["tflm_ref"])
            m[f"DevClaimRTight{b}{camel(model)}"] = v
            holds += v == "holds"
            if ours is not None and tight["tflm"] is not None and tight["tflm_ref"] is not None:
                lo = min(tight["tflm"], tight["tflm_ref"])
                pct = (lo - ours) / lo * 100
                m[f"DevClaimRTightMarginPct{b}{camel(model)}"] = f"{pct:.1f}"
                margins.append(pct)
            else:
                m[f"DevClaimRTightMarginPct{b}{camel(model)}"] = TODO_MEASURE
    m["DevClaimRTightHolds"] = str(holds)
    m["DevClaimRTightMinMarginPct"] = f"{min(margins):.1f}" if len(margins) == 4 else TODO_MEASURE
    return m


def paired_numbers(rows: list[dict[str, str]] | None) -> None:
    """results/paired_predictions.csv (bench/paired_predictions.py) -> Paired<Model><A><B>{N, Changed,
    ChangedPct, LogitsDiffer, AOnlyCorrect, BOnlyCorrect, McnemarP}: the per-image comparison of two
    builds of one model, with an exact two-sided McNemar p-value on the discordant pairs."""
    m: dict[str, str] = {}
    for r in rows or []:
        k = f"Paired{camel(r['model'])}{camel(r['a'])}{camel(r['b'])}"
        n = int(r["n"])
        m[k + "N"] = f"{n:,}"
        for col, name in (("changed_pred", "Changed"), ("logits_differ", "LogitsDiffer"),
                          ("a_only_correct", "AOnlyCorrect"), ("b_only_correct", "BOnlyCorrect")):
            m[k + name] = f"{int(r[col]):,}"
        m[k + "ChangedPct"] = f"{100 * int(r['changed_pred']) / n:.1f}"
        p = float(r["mcnemar_p"])
        m[k + "McnemarP"] = f"{p:.2f}" if p >= 0.01 else sci(f"{p:.1e}")
    _append_macros(m, "paired-prediction")


def emu_vs_device_macros(emu, dev) -> dict[str, str]:
    """EmuDevRatioDiffPct<Arm|Xt><Model>: the emulated TFLM-reference/mcugrad instruction ratio
    (results/emulated.csv) against the measured TFLM-reference/mcugrad latency ratio on the board the
    ISA stands in for (ARMv6-M -> rp2040, Xtensa LX7 -> esp32s3), as (emulated - measured) / measured
    * 100, signed; EmuDevRatioMaxAbsDiffPct<Arm|Xt> is the larger magnitude over the two models.
    Instruction counts are not cycles, so the difference is the CPI asymmetry between the runtimes."""
    isa = {"armv6m": ("Arm", "rp2040"), "xtensa-lx7": ("Xt", "esp32s3")}
    instr: dict[tuple[str, str, str], float] = {}
    for r in emu or []:
        if r["isa"] in isa and r["instr_median"].isdigit() and not r["model"].endswith("_nofuse"):
            instr[(r["isa"], r["runtime"], r["model"])] = float(r["instr_median"])
    lat: dict[tuple[str, str, str], float | None] = {}
    for r in dev or []:
        if r.get("fusion", "on") == "on" and r.get("planner", "on") == "on":
            lat[(r["board"], r["runtime"], r["model"])] = _f(r.get("us_median"))
    m: dict[str, str] = {}
    worst: dict[str, float] = {}
    for (i, rt, model), v in instr.items():
        if rt != "mcugrad":
            continue
        a, board = isa[i]
        t = instr.get((i, "tflm", model))
        lo, lt = lat.get((board, "mcugrad", model)), lat.get((board, "tflm_ref", model))
        if not t or not lo or not lt:
            m[f"EmuDevRatioDiffPct{a}{camel(model)}"] = TODO_MEASURE
            continue
        pct = ((t / v) - (lt / lo)) / (lt / lo) * 100
        m[f"EmuDevRatioDiffPct{a}{camel(model)}"] = f"{pct:+.1f}"
        worst[a] = max(worst.get(a, 0.0), abs(pct))
    for a, w in worst.items():
        m[f"EmuDevRatioMaxAbsDiffPct{a}"] = f"{w:.1f}"
    return m


if __name__ == "__main__":
    _dev = read("device.csv")
    _append_macros(tight_arena_macros(_dev), "tightened-arena")
    paired_numbers(read("paired_predictions.csv"))
    _append_macros(emu_vs_device_macros(read("emulated.csv"), _dev), "emulation-vs-device")


# --- original ESP32 (WROVER, Xtensa LX6) rows: measured after the claim was registered, outside it ----------

def lx6_macros(dev) -> dict[str, str]:
    """DevLxSix<Runtime><Model>[Nofuse]<Field> and DevLatRatioLxSix<Runtime><Model> for board `esp32`,
    the same fields and ratio rule as device_macros(); no claim legs, because the pre-registered claim
    names the RP2040 and ESP32-S3 only (docs/SPEC.md). Rows that do not link stay \\todo{MEASURE}."""
    rows = [(camel(r["runtime"]), camel(r["model"]), "" if r["fusion"] == "on" else "Nofuse", r)
            for r in dev or [] if r.get("planner", "on") == "on" and r["board"] == "esp32"]
    m: dict[str, str] = {}
    for rt, mod, nf, r in rows:
        for field, (col, fmt) in _FIELDS.items():
            m[f"DevLxSix{rt}{mod}{nf}{field}"] = _val(r.get(col), fmt)
        pk = _peak(r)
        m[f"DevPeakRamLxSix{rt}{mod}{nf}"] = TODO_MEASURE if pk is None else f"{pk / 1024:,.0f}"
        m[f"DevLxSix{rt}{mod}{nf}OutHash"] = _hash8(r.get("out_hash")) or TODO_MEASURE
    ours = {mod: r for rt, mod, nf, r in rows if rt == "Mcugrad" and not nf}
    for rt, mod, nf, r in rows:
        if rt != "Mcugrad" and not nf and mod in ours:
            us, uo = _f(r.get("us_median")), _f(ours[mod].get("us_median"))
            if _leg_l(ours[mod], r) == "inconclusive":
                m[f"DevLatRatioLxSix{rt}{mod}"] = "inconclusive"
            else:
                m[f"DevLatRatioLxSix{rt}{mod}"] = TODO_MEASURE if us is None or not uo else f"{us / uo:.2f}"
    return m


if __name__ == "__main__":
    _append_macros(lx6_macros(read("device.csv")), "esp32-lx6")
