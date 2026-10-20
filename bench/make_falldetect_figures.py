#!/usr/bin/env python3
"""Figure for the fall-detector paper: one test-split fall and one test-split stumble, replayed
through the emitted fall_cnn C model exactly as the firmware runs it.

    python3 bench/make_falldetect_figures.py      # after bench/eval_falls.py

Top: acceleration magnitude |a| (g) at 50 Hz. Bottom: the model's int8 logit margin
(fall - no fall) at the end of each 2.56 s window (every 0.5 s); > 0 means "fall". Vertical
lines mark the impact (|a| maximum) and the alarms raised with the K chosen on val.
Writes results/figures/falldetect_trace.pdf. numpy/matplotlib are allowed here (bench/).
"""
from __future__ import annotations

import importlib
import re
import sys
from array import array
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from mcugrad.codegen.hosttest import compile_and_load, run_c  # noqa: E402
from mcugrad.data import sisfall as sf  # noqa: E402

eval_falls = importlib.import_module("eval_falls")
make_figures = importlib.import_module("make_figures")  # shared rcParams / palette
W1 = make_figures.W1
GEN = ROOT / "firmware" / "generated" / "fall_cnn"
LUT_H = ROOT / "firmware" / "falldetect" / "main" / "input_lut.h"
OUT = ROOT / "results" / "figures" / "falldetect_trace.pdf"
CASES = (("F01", "SA19", 1, "Fall: forward, slip while walking (F01)"),
         ("D18", "SA19", 1, "No fall: stumble while walking (D18)"))


def lut_and_k() -> tuple[array, int]:
    text = LUT_H.read_text()
    k = int(re.search(r"#define FD_K_SELECTED (\d+)", text).group(1))
    body = text[text.index("{") + 1:text.index("}")]
    return array("b", [int(v) for v in body.replace(",", " ").split()]), k


def main() -> int:
    lib = compile_and_load({k: (GEN / k).read_text() for k in ("model.h", "model.c")},
                           str(GEN / "host_build"))
    lut, k = lut_and_k()
    trials = {(t["code"], t["subject"], t["trial"]): t for t in sf.trials(split="test")}
    fig, axes = plt.subplots(2, len(CASES), figsize=(W1 * 2, 2.3), sharex="col",
                             gridspec_kw={"height_ratios": [1.2, 1]})
    for col, (code, subj, trial, title) in enumerate(CASES):
        u = trials[(code, subj, trial)]["u"]
        g = sf.decode(u)
        t = np.arange(len(u)) / sf.RATE_HZ
        q = bytes(lut[int(c)] & 0xFF for c in u.reshape(-1))
        ends, margin = [], []
        for s in range(0, len(u) - sf.WINDOW + 1, eval_falls.HOP):
            y = run_c(lib, array("b", q[s * 3:(s + sf.WINDOW) * 3]))
            ends.append((s + sf.WINDOW) / sf.RATE_HZ)
            margin.append(y[1] - y[0])
        preds = [int(m > 0) for m in margin]
        alarms = [a / sf.RATE_HZ for a in eval_falls.alarms(preds, k)]
        imp = sf.impact_index(u) / sf.RATE_HZ
        top, bot = axes[0, col], axes[1, col]
        top.plot(t, np.sqrt((g * g).sum(axis=1)), color="#0072B2", lw=0.7)
        top.set_title(title)
        top.set_ylabel("|a| (g)" if col == 0 else "")
        bot.step(ends, margin, where="post", color="#000000", lw=0.8)
        bot.axhline(0, color="#999999", lw=0.5, ls=":")
        bot.set_ylabel("fall logit margin" if col == 0 else "")
        bot.set_xlabel("time (s)")
        for ax in (top, bot):
            if code[0] == "F":
                ax.axvline(imp, color="#E69F00", lw=0.8, ls="--",
                           label="impact (|a| max)" if ax is top else None)
            for i, a in enumerate(alarms):
                ax.axvline(a, color="#D55E00", lw=1.0,
                           label=f"alarm (K={k})" if ax is top and i == 0 else None)
        if code[0] == "F" or alarms:
            top.legend(loc="upper left")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
