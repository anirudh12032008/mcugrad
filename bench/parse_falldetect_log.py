#!/usr/bin/env python3
"""On-device fall-detector measurements -> results/falldetect_device.csv.

    python3 bench/parse_falldetect_log.py [--board esp32]

Inputs, both optional, under results/logs/device/ (procedure: results/notes/falldetect_device.md):
- falldetect_<board>.log: the serial log captured with `idf.py monitor | tee ...`. Every
  `FD_STATS ...` line the firmware prints once a minute is parsed: inference time (min / mean /
  max over all lines, mean weighted by count), the smallest stack headroom, the smallest free
  heap and the CPU clock.
- falldetect_<board>_bench.csv: what a person measured or counted with the device, one
  `metric,value` row per item of BENCH_METRICS (multimeter currents, falls attempted and
  detected, minutes worn and false alarms, alert delay).

Every metric without a source value is written as PENDING DEVICE, so the CSV (and the paper
table generated from it) always lists everything that still has to be measured.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs" / "device"
OUT = ROOT / "results" / "falldetect_device.csv"
PENDING = "PENDING DEVICE"

LOG_METRICS = (  # (metric, unit, description)
    ("cpu_mhz", "MHz", "CPU clock"),
    ("infer_us_min", "us", "fd_push + model_run, fastest"),
    ("infer_us_mean", "us", "fd_push + model_run, mean"),
    ("infer_us_max", "us", "fd_push + model_run, slowest"),
    ("infer_n", "count", "inferences timed"),
    ("stack_free_min", "B", "detector task stack headroom"),
    ("heap_free_min", "B", "free heap, lowest seen"),
)
BENCH_METRICS = (
    ("current_idle_ma", "mA", "battery current, WiFi connected, no alarm"),
    ("current_alarm_ma", "mA", "battery current during the buzzer countdown"),
    ("battery_mah", "mAh", "battery capacity used for the estimate"),
    ("falls_attempted", "count", "falls onto a mattress"),
    ("falls_detected", "count", "of those, alarms within 4 s"),
    ("wear_minutes", "min", "daily activities while worn"),
    ("false_alarms", "count", "alarms during that wear time"),
    ("alert_delay_s", "s", "countdown end to phone notification"),
)
STATS = re.compile(r"FD_STATS (.*)$")


def parse_log(text: str) -> dict[str, float]:
    """Aggregate every FD_STATS line of a serial log."""
    rows = []
    for line in text.splitlines():
        m = STATS.search(line)
        if m:
            rows.append({k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", m.group(1))})
    if not rows:
        return {}
    n = sum(r["infer_n"] for r in rows)
    return {
        "cpu_mhz": rows[-1]["cpu_mhz"],
        "infer_us_min": min(r["infer_us_min"] for r in rows),
        "infer_us_mean": round(sum(r["infer_us_mean"] * r["infer_n"] for r in rows) / n),
        "infer_us_max": max(r["infer_us_max"] for r in rows),
        "infer_n": n,
        "stack_free_min": min(r["stack_free_min"] for r in rows),
        "heap_free_min": min(r["heap_free"] for r in rows),
    }


def parse_bench(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {r["metric"]: float(r["value"]) for r in csv.DictReader(f)
                if r.get("value", "").strip()}


def rows_for(board: str, log: dict, bench: dict) -> list[dict]:
    rows = []
    for metric, unit, desc in LOG_METRICS:
        v = log.get(metric)
        rows.append({"board": board, "metric": metric, "value": PENDING if v is None else v,
                     "unit": unit, "source": f"falldetect_{board}.log", "what": desc})
    for metric, unit, desc in BENCH_METRICS:
        v = bench.get(metric)
        rows.append({"board": board, "metric": metric, "value": PENDING if v is None else v,
                     "unit": unit, "source": f"falldetect_{board}_bench.csv", "what": desc})
    if {"battery_mah", "current_idle_ma"} <= bench.keys() and bench["current_idle_ma"] > 0:
        life = 0.8 * bench["battery_mah"] / bench["current_idle_ma"]
        rows.append({"board": board, "metric": "battery_life_h", "value": f"{life:.1f}",
                     "unit": "h", "source": "derived", "what": "0.8 x capacity / idle current"})
    else:
        rows.append({"board": board, "metric": "battery_life_h", "value": PENDING, "unit": "h",
                     "source": "derived", "what": "0.8 x capacity / idle current"})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board", action="append", help="default: esp32")
    a = ap.parse_args(argv)
    rows = []
    for board in a.board or ["esp32"]:
        logp = LOGS / f"falldetect_{board}.log"
        log = parse_log(logp.read_text(errors="replace")) if logp.exists() else {}
        rows += rows_for(board, log, parse_bench(LOGS / f"falldetect_{board}_bench.csv"))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, ["board", "metric", "value", "unit", "source", "what"])
        w.writeheader()
        w.writerows(rows)
    pending = sum(r["value"] == PENDING for r in rows)
    print(f"wrote {OUT}: {len(rows)} rows, {pending} {PENDING}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
