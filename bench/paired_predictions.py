#!/usr/bin/env python3
"""Paired per-image comparison of two builds of one model, from the committed host dumps.

Reads results/logs/emu/host_<model>.log (fusion on) and host_<model>_nofuse.log (fusion off), whose
MCUGRAD_ARGMAX lines carry, per image, the predicted class, the label and the ten int8 logits of
the host build of the generated C (bench/run_emulated.py; that build is bit-exact against the
simulator, results/host_bitexact.csv). Writes results/paired_predictions.csv (schema:
results/schema.md): discordant-pair counts and an exact two-sided McNemar p-value, so that a
difference of a few images is judged on the images that changed rather than on two unpaired
accuracies. stdlib only.

    python3 bench/paired_predictions.py
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "logs" / "emu"
OUT = ROOT / "results" / "paired_predictions.csv"
LINE = re.compile(r"^MCUGRAD_ARGMAX (\d+) (-?\d+) (-?\d+)((?: -?\d+)+)$", re.M)
COLUMNS = ["model", "a", "b", "source_a", "source_b", "n", "acc_a", "acc_b", "changed_pred",
           "logits_differ", "a_only_correct", "b_only_correct", "both_correct", "both_wrong", "mcnemar_p"]


def dump(path: Path) -> dict[int, tuple[int, int, tuple[int, ...]]]:
    """image index -> (predicted class, label, int8 logits)."""
    return {int(i): (int(p), int(lab), tuple(int(v) for v in lg.split()))
            for i, p, lab, lg in LINE.findall(path.read_text())}


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs (b, c): 2 * P[X <= min(b, c)], X ~ Bin(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(model: str, a: str, b: str, pa: Path, pb: Path) -> dict[str, str]:
    da, db = dump(pa), dump(pb)
    if set(da) != set(db):
        raise ValueError(f"{pa} and {pb} dump different image sets")
    n = len(da)
    ca = {i: da[i][0] == da[i][1] for i in da}
    cb = {i: db[i][0] == db[i][1] for i in db}
    a_only = sum(ca[i] and not cb[i] for i in da)
    b_only = sum(cb[i] and not ca[i] for i in da)
    return {"model": model, "a": a, "b": b, "source_a": pa.relative_to(ROOT).as_posix(),
            "source_b": pb.relative_to(ROOT).as_posix(), "n": str(n),
            "acc_a": f"{sum(ca.values()) / n:.4f}", "acc_b": f"{sum(cb.values()) / n:.4f}",
            "changed_pred": str(sum(da[i][0] != db[i][0] for i in da)),
            "logits_differ": str(sum(da[i][2] != db[i][2] for i in da)),
            "a_only_correct": str(a_only), "b_only_correct": str(b_only),
            "both_correct": str(sum(ca[i] and cb[i] for i in da)),
            "both_wrong": str(sum(not ca[i] and not cb[i] for i in da)),
            "mcnemar_p": f"{mcnemar_exact(a_only, b_only):.4g}"}


def main() -> None:
    rows = []
    for model in ("mnist_cnn", "cifar_mobilenet"):
        fused, nofuse = LOGS / f"host_{model}.log", LOGS / f"host_{model}_nofuse.log"
        if fused.exists() and nofuse.exists():
            rows.append(compare(model, "fused", "nofuse", fused, nofuse))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: r[k] for k in ("model", "n", "changed_pred", "a_only_correct", "b_only_correct", "mcnemar_p")})
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
