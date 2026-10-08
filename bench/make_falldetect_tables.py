#!/usr/bin/env python3
"""paper/falldetect/tables/*.tex from results/: scalar macros (numbers.tex) and the tables of the
fall-detector paper. Like bench/make_tables.py for the main paper, main.tex types no measured
number; a value whose source file is missing is simply not defined, and main.tex's
\\providecommand fallbacks print PENDING.

    python3 bench/make_falldetect_tables.py

Sources: falldetect.csv, falldetect_activity.csv, falldetect_seeds.csv (bench/eval_falls.py),
codegen.csv and host_bitexact.csv (bench/bench_codegen.py), quant.csv (bench/bench_quant.py),
sizes/falldetect_<target>_*.{csv,txt} (bench/collect_falldetect_size.sh), and
logs/fall_cnn-sgd-s0.jsonl (bench/train.py).
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper" / "falldetect" / "tables"
RUN = "fall_cnn-sgd-s0"
ACTIVITY = {  # SisFall Readme.txt, shortened
    "D01": "Walk slowly", "D02": "Walk quickly", "D03": "Jog slowly", "D04": "Jog quickly",
    "D05": "Stairs, slowly", "D06": "Stairs, quickly", "D07": "Sit, half-height chair, slowly",
    "D08": "Sit, half-height chair, quickly", "D09": "Sit, low chair, slowly",
    "D10": "Sit, low chair, quickly", "D11": "Collapse into a chair", "D12": "Lie down slowly",
    "D13": "Lie down quickly", "D14": "Roll back to side", "D15": "Bend at knees",
    "D16": "Bend at waist", "D17": "Car in and out", "D18": "Stumble while walking",
    "D19": "Gentle jump", "F01": "Forward, slip (walking)", "F02": "Backward, slip (walking)",
    "F03": "Lateral, slip (walking)", "F04": "Forward, trip (walking)",
    "F05": "Forward, trip (jogging)", "F06": "Vertical, fainting (walking)",
    "F07": "Fainting, hands on table", "F08": "Forward, getting up", "F09": "Lateral, getting up",
    "F10": "Forward, sitting down", "F11": "Backward, sitting down",
    "F12": "Lateral, sitting down", "F13": "Forward from sitting", "F14": "Backward from sitting",
    "F15": "Lateral from sitting",
}


def read(name: str) -> list[dict] | None:
    p = RES / name
    if not p.exists():
        print(f"note: {p} missing", file=sys.stderr)
        return None
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def pct(v: float) -> str:
    return f"{100 * float(v):.1f}"


def num(v) -> str:
    return f"{int(float(v)):,}"


def macro_name(s: str) -> str:
    return re.sub(r"[^A-Za-z]", "", s)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    m: dict[str, str] = {}

    ev = read("falldetect.csv")
    if ev:
        get = {(r["split"], r["policy"], r["metric"]): r["value"] for r in ev}
        sel = next(r["policy"] for r in ev if r["policy"].endswith("_selected"))
        k = int(sel[1:sel.index("_")])
        m["FdK"] = str(k)
        for split in ("train", "val", "test"):
            S = split.capitalize()
            for metric in ("subjects", "trials", "fall_trials", "windows", "fall_windows"):
                m[f"Fd{S}{macro_name(metric.title())}"] = num(get[(split, "dataset", metric)])
            m[f"Fd{S}AdlTrials"] = num(int(get[(split, "dataset", "trials")])
                                         - int(get[(split, "dataset", "fall_trials")]))
        for split in ("val", "test"):
            S = split.capitalize()
            w = lambda metric: get[(split, "window", metric)]  # noqa: E731
            m[f"FdWin{S}Acc"] = pct(w("accuracy"))
            m[f"FdWin{S}Sens"] = pct(w("sensitivity"))
            m[f"FdWin{S}Spec"] = pct(w("specificity"))
            e = lambda metric, s=split: get[(s, sel, metric)]  # noqa: E731
            n = int(e("fall_trials"))
            det = round(float(e("sensitivity")) * n)
            m[f"Fd{S}Sens"] = pct(e("sensitivity"))
            m[f"Fd{S}Detected"] = num(det)
            m[f"Fd{S}Missed"] = num(n - det)
            m[f"Fd{S}Spec"] = pct(e("specificity"))
            m[f"Fd{S}AdlFaTrials"] = num(e("adl_trials_with_false_alarm"))
            m[f"Fd{S}FaPerHour"] = f"{float(e('false_alarms_per_hour')):.2f}"
            m[f"Fd{S}AdlHours"] = f"{float(e('adl_hours')):.2f}"
            m[f"Fd{S}PreImpact"] = num(e("pre_impact_alarms"))
            for grp in ("young", "elderly"):
                G = grp.capitalize()
                for metric, fmt in (("sensitivity", pct), ("fall_trials", num),
                                    ("false_alarms_per_hour", lambda v: f"{float(v):.2f}"),
                                    ("adl_trials", num), ("adl_trials_with_false_alarm", num),
                                    ("adl_hours", lambda v: f"{float(v):.2f}")):
                    key = (split, sel, f"{grp}_{metric}")
                    if key in get:
                        m[f"Fd{S}{G}{macro_name(metric.title())}"] = fmt(get[key])
        # event table: every K, val and test
        lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
                 r"Split & $K$ & Falls detected & Recordings w/ false alarm & False alarms/h "
                 r"& Pre-impact \\", r"\midrule"]
        for split in ("val", "test"):
            for pol in sorted({r["policy"] for r in ev if r["policy"].startswith("k")}):
                kk = pol[1:].split("_")[0]
                e = lambda metric, s=split, p=pol: get[(s, p, metric)]  # noqa: E731
                n = int(e("fall_trials"))
                det = round(float(e("sensitivity")) * n)
                mark = r"$^\ast$" if pol.endswith("_selected") else ""
                lines.append(
                    f"{split} & {kk}{mark} & {det}/{n} ({pct(e('sensitivity'))}\\%) & "
                    f"{num(e('adl_trials_with_false_alarm'))}/{num(e('adl_trials'))} & "
                    f"{float(e('false_alarms_per_hour')):.2f} & {num(e('pre_impact_alarms'))} \\\\")
            if split == "val":
                lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / "events.tex").write_text("\n".join(lines) + "\n")

    act = read("falldetect_activity.csv")
    if act:
        test = [r for r in act if r["split"] == "test"]
        falls = [r for r in test if r["kind"] == "fall"]
        adls = [r for r in test if r["kind"] == "adl"]
        lines = [r"\begin{tabular}{llr@{\hskip 10pt}llr}", r"\toprule",
                 r"\multicolumn{3}{c}{Falls: detected} & \multicolumn{3}{c}{Activities: "
                 r"false alarm} \\", r"\midrule"]
        for i in range(max(len(falls), len(adls))):
            cells = []
            for rows in (falls, adls):
                if i < len(rows):
                    r = rows[i]
                    cells += [r["code"], ACTIVITY.get(r["code"], ""),
                              f"{pct(r['rate'])}\\% ({r['trials']})"]
                else:
                    cells += ["", "", ""]
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / "activity.tex").write_text("\n".join(lines) + "\n")
        worst_fall = min(falls, key=lambda r: (float(r["rate"]), r["code"]))
        m["FdWorstFallCode"], m["FdWorstFallRate"] = worst_fall["code"], pct(worst_fall["rate"])
        m["FdWorstFallName"] = ACTIVITY[worst_fall["code"]].lower()
        worst_adl = max(adls, key=lambda r: (float(r["rate"]), r["code"]))
        m["FdWorstAdlCode"], m["FdWorstAdlRate"] = worst_adl["code"], pct(worst_adl["rate"])
        m["FdWorstAdlName"] = ACTIVITY[worst_adl["code"]].lower()
        m["FdAdlCodesWithFa"] = str(sum(float(r["rate"]) > 0 for r in adls))
        m["FdAdlCodes"] = str(len(adls))
        m["FdFallCodesPerfect"] = str(sum(float(r["rate"]) == 1 for r in falls))
        m["FdFallCodes"] = str(len(falls))

    seeds = read("falldetect_seeds.csv")
    if seeds:
        runs = sorted({r["run"] for r in seeds})
        m["FdSeedsN"] = str(len(runs))
        m["FdSeedsKs"] = ", ".join(next(r["k"] for r in seeds if r["run"] == x) for x in runs)
        lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
                 r"Run & $K$ & Window acc. (\%) & Falls detected (\%) & Recordings w/ "
                 r"false alarm (\%) & False alarms/h \\", r"\midrule"]
        cols = {"window_accuracy": [], "sensitivity": [], "specificity": [],
                "false_alarms_per_hour": []}
        for x in runs:
            g = {r["metric"]: r["value"] for r in seeds if r["run"] == x and r["split"] == "test"}
            kk = next(r["k"] for r in seeds if r["run"] == x)
            for c in cols:
                cols[c].append(float(g[c]))
            lines.append(f"seed {x.rsplit('-s', 1)[1]} & {kk} & {pct(g['window_accuracy'])} & "
                         f"{pct(g['sensitivity'])} & {100 - float(pct(g['specificity'])):.1f} & "
                         f"{float(g['false_alarms_per_hour']):.2f} \\\\")
        lines.append(r"\midrule")
        if len(runs) > 1:
            def ms(v, scale=100.0, d=1):
                return (f"{scale * statistics.mean(v):.{d}f} $\\pm$ "
                        f"{scale * statistics.stdev(v):.{d}f}")
            fa_trials = [1 - v for v in cols["specificity"]]
            lines.append(f"mean $\\pm$ s.d. & & {ms(cols['window_accuracy'])} & "
                         f"{ms(cols['sensitivity'])} & {ms(fa_trials)} & "
                         f"{ms(cols['false_alarms_per_hour'], 1.0, 2)} \\\\")
            m["FdSeedsSensMean"] = f"{100 * statistics.mean(cols['sensitivity']):.1f}"
            m["FdSeedsSensStd"] = f"{100 * statistics.stdev(cols['sensitivity']):.1f}"
            m["FdSeedsSensMin"] = f"{100 * min(cols['sensitivity']):.1f}"
            m["FdSeedsSensMax"] = f"{100 * max(cols['sensitivity']):.1f}"
            m["FdSeedsFaMean"] = f"{statistics.mean(cols['false_alarms_per_hour']):.2f}"
            m["FdSeedsFaStd"] = f"{statistics.stdev(cols['false_alarms_per_hour']):.2f}"
            m["FdSeedsFaMin"] = f"{min(cols['false_alarms_per_hour']):.2f}"
            m["FdSeedsFaMax"] = f"{max(cols['false_alarms_per_hour']):.2f}"
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / "seeds.tex").write_text("\n".join(lines) + "\n")

    cg = read("codegen.csv")
    row = next((r for r in cg or [] if r["model"] == "fall_cnn"), None)
    if row:
        m["FdArena"] = num(row["arena"])
        m["FdLowerBound"] = num(row["lower_bound"])
        m["FdWeightBytes"] = num(row["weight_bytes"])
        m["FdModelCBytes"] = num(row["model_c_bytes"])
        m["FdNumOps"] = row["n_ops"]
        m["FdCodegenN"] = num(row["n"])
        m["FdCodegenTestsetN"] = num(row["testset_n"])
        m["FdCodegenMismatches"] = num(row["mismatches"])
    q = read("quant.csv")
    qrow = next((r for r in q or [] if r["model"] == "fall_cnn" and r["scheme"] == "per_channel"
                 and r["layer"] == "all"), None)
    if qrow:
        m["FdQuantFpAcc"] = pct(qrow["fp32_acc"])
        m["FdQuantIntAcc"] = pct(qrow["int8_acc"])
        m["FdQuantCalibN"] = num(qrow["calib_n"])
        trow = next((r for r in q if r["model"] == "fall_cnn" and r["scheme"] == "per_tensor"
                     and r["layer"] == "all"), None)
        if trow:
            m["FdQuantIntPerTensorAcc"] = pct(trow["int8_acc"])

    log = RES / "logs" / f"{RUN}.jsonl"
    if log.exists():
        rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        meta = next(r["meta"] for r in rows if r.get("header"))
        ep = [r for r in rows if "epoch" in r]
        best = max(ep, key=lambda r: (r["val_acc"], -r["epoch"]))
        m["FdParams"] = num(meta["param_count"])
        m["FdEpochs"] = str(meta["epochs"])
        m["FdBatch"] = str(meta["batch"])
        m["FdLr"] = str(meta["lr"])
        m["FdBestEpoch"] = str(best["epoch"])
        m["FdBestValAcc"] = pct(best["val_acc"])
        m["FdTrainMinutes"] = f"{ep[-1]['wall_s'] / 60:.0f}"

    sizes = []
    for target, T in (("esp32", "Esp"), ("esp32s3", "EspSThree")):
        tot, files, binf = (RES / "sizes" / f"falldetect_{target}_{s}" for s in
                            ("total.csv", "files.csv", "bin.txt"))
        if not (tot.exists() and files.exists() and binf.exists()):
            continue
        b = int(re.search(r"0x[0-9a-f]+", binf.read_text()).group(0), 16)
        with tot.open(newline="") as f:
            trows = list(csv.reader(f))[1:]
        with files.open(newline="") as f:
            fr = list(csv.reader(f))
        hdr = fr[0]
        mdl = next(r for r in fr if r[0] == "model.c.obj")
        ram = "DIRAM" if "DIRAM" in hdr else "DRAM"  # ESP32-S3 reports data RAM as DIRAM

        def first(name, after=0):  # column names repeat (".text", ".bss"); take the next one
            return int(mdl[hdr.index(name, after)])

        def static_ram() -> int:  # .bss + .data of the DRAM/DIRAM group of the whole image
            i = next(j for j, r in enumerate(trows) if r[0] == ram)
            total = 0
            for r in trows[i + 1:]:
                if not r[0].startswith("."):
                    break
                total += int(r[1]) if r[0] in (".bss", ".data") else 0
            return total
        ram_i = hdr.index(ram)
        model_ram = first(".bss", ram_i) + first(".data", ram_i)
        dram = static_ram()
        m[f"FdBin{T}Kb"] = f"{b / 1024:.0f}"
        m[f"FdDram{T}Kb"] = f"{dram / 1024:.1f}"
        m[f"FdModelFlashCode{T}"] = num(first("Flash Code"))
        m[f"FdModelFlashData{T}"] = num(first("Flash Data"))
        m[f"FdModelDram{T}"] = num(model_ram)
        sizes.append((target, b, dram, first("Flash Code"), first("Flash Data"), model_ram))
    if sizes:
        lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
                 r" & \multicolumn{2}{c}{Whole firmware} & \multicolumn{3}{c}{\texttt{model.c} "
                 r"only} \\", r"Target & App image & Static RAM & Code & Constants & RAM \\",
                 r"\midrule"]
        for target, b, dram, code, data, mdram in sizes:
            lines.append(f"{target.upper().replace('ESP32S3', 'ESP32-S3')} & {b / 1024:.0f} KB & "
                         f"{dram / 1024:.1f} KB & {code:,} B & {data:,} B & {mdram:,} B \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / "footprint.tex").write_text("\n".join(lines) + "\n")

    dev = read("falldetect_device.csv")
    if dev:
        board = dev[0]["board"]
        d = {r["metric"]: r["value"] for r in dev if r["board"] == board}

        def v(metric, unit=""):
            x = d.get(metric, "PENDING DEVICE")
            return x if x == "PENDING DEVICE" else f"{x}{unit}"

        def pair(a, b, sep, unit=""):
            if "PENDING DEVICE" in (d.get(a), d.get(b)):
                return "PENDING DEVICE"
            return f"{d[a]}{sep}{d[b]}{unit}"
        rows = [
            ("Inference time, mean (min, max)",
             "PENDING DEVICE" if d.get("infer_us_mean") == "PENDING DEVICE" else
             f"{d['infer_us_mean']} ({d['infer_us_min']}, {d['infer_us_max']}) \\textmu s"),
            ("CPU clock", v("cpu_mhz", " MHz")),
            ("Detector stack headroom", v("stack_free_min", " B")),
            ("Free heap, lowest", v("heap_free_min", " B")),
            ("Battery current, idle / alarm", pair("current_idle_ma", "current_alarm_ma", " / ",
                                                   " mA")),
            ("Battery life, estimated", v("battery_life_h", " h")),
            ("Mattress falls detected", pair("falls_detected", "falls_attempted", " of ")),
            ("False alarms while worn", pair("false_alarms", "wear_minutes", " in ", " min")),
            ("Countdown end to phone alert", v("alert_delay_s", " s")),
        ]
        lines = [r"\begin{tabular}{ll}", r"\toprule", r"Quantity & Value \\", r"\midrule"]
        lines += [f"{q} & {x} \\\\" for q, x in rows]
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / "device.tex").write_text("\n".join(lines) + "\n")
        m["FdDevicePending"] = str(sum(x == "PENDING DEVICE" for _, x in rows))
        m["FdDeviceRows"] = str(len(rows))

    (OUT / "numbers.tex").write_text(
        "% Generated by bench/make_falldetect_tables.py -- do not edit.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"wrote {len(m)} macros and tables to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
