"""bench/check_like_for_like.py is the mechanical form of the M4 'same everything but the runtime'
claim: it passes on the tree, and each invariant really fails when its input drifts."""
from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
chk = importlib.import_module("check_like_for_like")


def _copy(tmp: Path) -> Path:
    for rel in chk.INPUTS:
        if (ROOT / rel).is_file():
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, tmp / rel)
    return tmp


def _verdicts(root: Path) -> dict[str, bool]:
    return {name[0]: ok for name, ok, _ in chk.run(root)}


def test_passes_on_current_tree():
    res = chk.run(ROOT)
    assert len(res) == 6
    assert all(ok for _, ok, _ in res), res


def test_copy_of_tree_passes_and_runs_drift_fails_d(tmp_path):
    root = _copy(tmp_path)
    assert all(_verdicts(root).values())
    p = root / chk.TFLM
    p.write_text(p.read_text().replace("#define BENCH_RUNS 5", "#define BENCH_RUNS 3"))
    v = _verdicts(root)
    assert v["d"] is False and all(ok for k, ok in v.items() if k != "d")


def test_other_drifts_fail(tmp_path):
    root = _copy(tmp_path)
    p = root / "firmware/tflm/rp2040/CMakeLists.txt"
    p.write_text(p.read_text().replace("set(CMAKE_BUILD_TYPE Release)", "set(CMAKE_BUILD_TYPE MinSizeRel)"))
    p = root / "firmware/onnx2c/esp32s3/sdkconfig.defaults"
    p.write_text(p.read_text().replace("COMPILER_OPTIMIZATION_PERF", "COMPILER_OPTIMIZATION_SIZE"))
    p = root / chk.BENCH
    p.write_text(p.read_text().replace("MCUGRAD_RESULT correct=", "MCUGRAD_RESULT bench_only="))
    p = root / "firmware/tflm/esp32s3/main/CMakeLists.txt"
    p.write_text(p.read_text().replace("testset.c", "other.c"))
    v = _verdicts(root)
    assert v == {"a": False, "b": False, "c": False, "d": True, "e": False, "f": True}


def test_esp_flag_drifts_fail(tmp_path):
    """SPEC 3.4: -O3 on every ESP32-S3 main component (f) and assertions off in all three (c)."""
    root = _copy(tmp_path)
    p = root / "firmware/esp32s3/main/CMakeLists.txt"
    p.write_text(p.read_text().replace("PRIVATE -O3", "PRIVATE -O2"))
    v = _verdicts(root)
    assert v["f"] is False and all(ok for k, ok in v.items() if k != "f")

    root = _copy(tmp_path / "c")
    for d in chk.ESP:   # dropped from all three: still identical, so only the presence rule catches it
        p = root / d / "sdkconfig.defaults"
        p.write_text(p.read_text().replace("CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y\n", ""))
    v = _verdicts(root)
    assert v["c"] is False and all(ok for k, ok in v.items() if k != "c")
