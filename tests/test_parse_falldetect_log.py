"""bench/parse_falldetect_log.py: FD_STATS aggregation and PENDING DEVICE fallbacks."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
pfl = importlib.import_module("parse_falldetect_log")

LOG = """I (1234) falldetect: fall detector running
FD_STATS cpu_mhz=240 infer_n=100 infer_us_min=900 infer_us_mean=1000 infer_us_max=1500 stack_free_min=3000 heap_free=150000 alarms=0
noise line
FD_STATS cpu_mhz=240 infer_n=300 infer_us_min=950 infer_us_mean=1200 infer_us_max=1400 stack_free_min=2800 heap_free=149000 alarms=1
"""


def test_parse_log_aggregates_weighted():
    got = pfl.parse_log(LOG)
    assert got == {"cpu_mhz": 240, "infer_us_min": 900, "infer_us_mean": 1150,
                   "infer_us_max": 1500, "infer_n": 400, "stack_free_min": 2800,
                   "heap_free_min": 149000}


def test_no_measurements_means_every_cell_pending():
    rows = pfl.rows_for("esp32", {}, {})
    assert rows and all(r["value"] == pfl.PENDING for r in rows)
    assert {r["metric"] for r in rows} >= {"infer_us_mean", "current_idle_ma", "falls_detected",
                                            "false_alarms", "battery_life_h"}


def test_battery_life_derived_only_from_measured_inputs():
    rows = pfl.rows_for("esp32", {}, {"battery_mah": 1000.0, "current_idle_ma": 80.0})
    life = next(r for r in rows if r["metric"] == "battery_life_h")
    assert life["value"] == "10.0"
