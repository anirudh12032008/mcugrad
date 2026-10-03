"""Model-only flash (device.csv flash_bytes - embedded test set, as make_tables computes it)
must match the linker-map ground truth in results/sizes/linkmap.csv within 1 KiB."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.make_tables import testset_bytes  # noqa: E402


def _rows(name):
    return list(csv.DictReader((ROOT / "results" / name).open()))


def test_model_only_flash_matches_linkmap():
    lm = defaultdict(dict)
    for r in _rows("sizes/linkmap.csv"):
        lm[(r["target"], r["runtime"], r["model"])][r["group"]] = int(r["flash_bytes"])
    dev = {}
    for r in _rows("device.csv"):
        gen = r["model"] + ("" if r["fusion"] == "on" else "_nofuse")
        dev[(r["board"], r["runtime"], gen)] = r
    checked = 0
    for key, g in lm.items():
        r = dev.get(key)
        assert r is not None and r["flash_bytes"].isdigit(), key
        ts = testset_bytes(key[2])
        assert ts == g["testset"], (key, ts, g["testset"])
        model_only = int(r["flash_bytes"]) - ts
        assert abs(model_only - (g["model"] + g["runtime"] + g["platform"])) <= 1024, key
        checked += 1
    assert checked == 22, checked
