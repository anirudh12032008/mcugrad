"""The host build of the benchmark (firmware/common/{bench_main,host_main}.c + the stub model) runs
and prints the harness-v2 contract: v1 keys in their v1 order, then the v2 additions before DONE."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "firmware" / "common"
V1_KEYS = ["board", "model", "quant", "clock_hz", "runs", "n_images", "correct", "accuracy",
           "cycles_min", "cycles_mean", "cycles_max", "cycles_run_medians", "cycles_median",
           "us_min", "us_mean", "us_max", "us_run_medians", "us_median", "arena_bytes",
           "stack_high_water_bytes", "static_ram_bytes", "flash_bytes"]
V2_KEYS = ["harness_version", "marker_pin", "clock_measured_khz", "stack_infer_bytes", "out_hash",
           "out_hash_runs_equal"]


@pytest.fixture(scope="module")
def host_log(tmp_path_factory) -> str:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("no host C compiler")
    exe = tmp_path_factory.mktemp("host") / "bench_stub"
    stub = COMMON / "stub"
    subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", "-Werror",
                    "-D_POSIX_C_SOURCE=199309L", '-DBENCH_BOARD="host"', "-DBENCH_RUNS=3",
                    f"-I{COMMON}", f"-I{stub}", COMMON / "host_main.c", COMMON / "bench_main.c",
                    stub / "model.c", stub / "testset.c", "-o", exe], check=True)
    return subprocess.run([exe], check=True, capture_output=True, text=True, timeout=120).stdout


def test_v2_keys_and_formats(host_log):
    kv = dict(re.findall(r"^MCUGRAD_RESULT (\w+)=(\S+)$", host_log, re.M))
    assert kv["harness_version"] == "2"
    assert re.fullmatch(r"[0-9a-f]{8}", kv["out_hash"])
    assert kv["out_hash_runs_equal"] == "1"
    assert kv["marker_pin"] == "none"


def test_key_order(host_log):
    assert host_log.splitlines()[0] == "MCUGRAD_BEGIN" and host_log.rstrip().endswith("MCUGRAD_DONE")
    keys = re.findall(r"^MCUGRAD_RESULT (\w+)=", host_log, re.M)
    assert keys == V1_KEYS + V2_KEYS
