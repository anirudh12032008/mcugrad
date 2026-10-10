"""Host harness (firmware/common/host_main.c): harness v2 output from a fresh stub build, and every
committed results/logs/host/mcugrad_host_*.log parses with firmware/parse_uart.py and has the v2 keys."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "firmware"))
import parse_uart  # noqa: E402

CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
V2_KEYS = ("harness_version", "out_hash", "out_hash_runs_equal")


def build_host(model_dir: Path, exe: Path, extra: list[str] = ()) -> None:
    c = ROOT / "firmware" / "common"
    subprocess.run([CC, "-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", "-Werror",
                    "-D_POSIX_C_SOURCE=199309L", '-DBENCH_BOARD="host"', "-DBENCH_RUNS=2",
                    f"-I{c}", f"-I{model_dir}", str(c / "host_main.c"), str(c / "bench_main.c"),
                    str(model_dir / "model.c"), str(model_dir / "testset.c"), "-o", str(exe), *extra],
                   check=True, capture_output=True, text=True)


def test_stub_host_run_is_harness_v2(tmp_path):
    if not CC:
        pytest.skip("no C compiler")
    exe = tmp_path / "stub"
    try:
        build_host(ROOT / "firmware" / "common" / "stub", exe)
    except subprocess.CalledProcessError as e:
        if "cache" in e.stderr or "xcrun" in e.stderr:
            pytest.skip(f"C compiler not usable here: {e.stderr[:120]}")
        raise
    kv = parse_uart.parse(subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout)
    assert kv["harness_version"] == "2"
    assert re.fullmatch(r"[0-9a-f]{8}", kv["out_hash"])
    assert kv["out_hash_runs_equal"] == "1"


@pytest.mark.parametrize("log", sorted((ROOT / "results" / "logs" / "host").glob("mcugrad_host_*.log")),
                         ids=lambda p: p.stem)
def test_committed_mcugrad_host_logs_have_v2_keys(log):
    kv = parse_uart.parse(log.read_text())
    for k in V2_KEYS:
        assert k in kv, f"{log.name}: missing {k}"
    assert kv["harness_version"] == "2"
    assert re.fullmatch(r"[0-9a-f]{8}", kv["out_hash"])
    assert kv["out_hash_runs_equal"] == "1"
    assert kv["board"] == "host"
