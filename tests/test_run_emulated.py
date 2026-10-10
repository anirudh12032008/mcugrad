"""bench/run_emulated.py: log parsing, host comparison and CSV merge (no QEMU needed), plus a
live instruction-counter self-check that runs only when qemu-system-arm and the Arm toolchain
are installed."""
import csv
import importlib
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
emu = importlib.import_module("run_emulated")

LOG = """boot noise
MCUGRAD_BEGIN
MCUGRAD_RESULT n_images=2
MCUGRAD_RESULT correct=1
MCUGRAD_RESULT accuracy=0.5000
MCUGRAD_ARGMAX 0 3 3 -128 -9 0 90 -128 -128 -128 -128 -128 -128
MCUGRAD_ARGMAX 1 7 1 -1 2 3 4 5 6 7 99 8 9
MCUGRAD_RESULT cycles_min=100
MCUGRAD_RESULT cycles_mean=150
MCUGRAD_RESULT cycles_max=200
MCUGRAD_RESULT cycles_median=150
MCUGRAD_RESULT stack_high_water_bytes=512
MCUGRAD_DONE
"""
META = {"isa": "armv6m", "emulator": "qemu-system-arm", "machine": "microbit", "cpu": "cortex-m0",
        "runtime": "mcugrad", "kernels": "mcugrad", "model": "m", "fusion": "fused",
        "instr_unit": "insn", "qemu_version": "11.1.1", "toolchain": "gcc", "log": "x.log"}


def test_parse_log_reads_results_and_dump():
    kv, dump = emu.parse_log(LOG)
    assert kv["cycles_median"] == "150" and kv["n_images"] == "2"
    assert dump[0] == (3, 3, (-128, -9, 0, 90, -128, -128, -128, -128, -128, -128))
    assert dump[1][0] == 7 and len(dump[1][2]) == 10


def test_parse_log_rejects_incomplete_run():
    with pytest.raises(ValueError, match="MCUGRAD_DONE"):
        emu.parse_log(LOG.replace("MCUGRAD_DONE", ""))


def test_compare_dumps_counts_identical_vectors_not_just_argmax():
    _, host = emu.parse_log(LOG)
    same = emu.compare_dumps(host, host)
    assert same == {"n": 2, "argmax_agree": 2, "identical": 2, "labels_agree": 2}
    off_by_one = dict(host)
    p, lab, lg = host[1]
    off_by_one[1] = (p, lab, lg[:-1] + (lg[-1] + 1,))   # same argmax, one logit differs
    assert emu.compare_dumps(off_by_one, host)["argmax_agree"] == 2
    assert emu.compare_dumps(off_by_one, host)["identical"] == 1
    with pytest.raises(ValueError):
        emu.compare_dumps({0: host[0]}, host)


def test_parse_calib():
    c = emu.parse_calib("x\nEMU_CALIB n1=1000 d1=2007 diff=1998000 expected=1998000 ok=1\n")
    assert c["ok"] == 1 and c["diff"] == c["expected"]


def test_ccount_factor_allows_other_core_excess_but_not_a_slow_or_wrong_counter():
    # measured on esp32s3 QEMU: n=1e6 exact, the longer loops caught core 1's tick ISR
    real = ("EMU_CALIB_CCOUNT n=1000000 insns=2000000 ccount=80000\n"
            "EMU_CALIB_CCOUNT n=2000000 insns=4000000 ccount=160044\n"
            "EMU_CALIB_CCOUNT n=4000000 insns=8000000 ccount=320043\n")
    assert emu.ccount_factor(real) == (25, 1100)
    with pytest.raises(ValueError):   # no sample matches the factor
        emu.ccount_factor(real.replace("ccount=80000", "ccount=80044"))
    with pytest.raises(ValueError):   # counter reads low
        emu.ccount_factor(real.replace("ccount=160044", "ccount=159000"))


def test_make_row_and_csv_merge(tmp_path):
    kv, dump = emu.parse_log(LOG)
    row = emu.make_row(META, kv, emu.compare_dumps(dump, dump))
    assert list(row) == emu.COLUMNS
    assert row["logits_identical_vs_host"] == "2/2" and row["instr_median"] == "150"
    p = tmp_path / "emulated.csv"
    emu.write_csv([row], p)
    emu.write_csv([{**row, "instr_median": "151"}, {**row, "runtime": "tflm"}], p)
    rows = list(csv.DictReader(open(p)))
    assert [(r["runtime"], r["instr_median"]) for r in rows] == [("mcugrad", "151"), ("tflm", "150")]


def test_make_row_rejects_dump_count_mismatch():
    kv, dump = emu.parse_log(LOG)
    with pytest.raises(ValueError, match="n_images"):
        emu.make_row(META, {**kv, "n_images": "3"}, emu.compare_dumps(dump, dump))


# --- ESP32-S3 sdkconfig guard (assertions must be off, like -DNDEBUG on the RP2040) ---------------
DEFAULTS = 'CONFIG_IDF_TARGET="esp32s3"\nCONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y\n'
OLD = "CONFIG_COMPILER_OPTIMIZATION_PERF=y\nCONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_ENABLE=y\n"


def test_stale_sdkconfig_is_moved_aside(tmp_path):
    (tmp_path / "sdkconfig.defaults").write_text(DEFAULTS)
    bdir = tmp_path / "build-emu-m"
    bdir.mkdir()
    (bdir / "sdkconfig").write_text(OLD)
    moved = emu.quarantine_stale_sdkconfig(tmp_path, bdir)
    assert moved is not None and moved.name.startswith("sdkconfig.stale-")
    assert moved.read_text() == OLD and not (bdir / "sdkconfig").exists()


def test_matching_or_missing_sdkconfig_is_left_alone(tmp_path):
    (tmp_path / "sdkconfig.defaults").write_text(DEFAULTS)
    bdir = tmp_path / "b"
    assert emu.quarantine_stale_sdkconfig(tmp_path, bdir) is None      # no build dir yet
    bdir.mkdir()
    (bdir / "sdkconfig").write_text(DEFAULTS)
    assert emu.quarantine_stale_sdkconfig(tmp_path, bdir) is None
    assert (bdir / "sdkconfig").exists()


def test_check_assertions_disabled(tmp_path):
    ok, bad = tmp_path / "ok", tmp_path / "bad"
    ok.write_text(DEFAULTS)
    bad.write_text(OLD)
    emu.check_assertions_disabled(ok)
    with pytest.raises(SystemExit, match="ASSERTIONS_DISABLE"):
        emu.check_assertions_disabled(bad)


def test_model_o_flag_from_compile_commands(tmp_path):
    import json
    cc = [{"file": "/x/main.c", "command": "xtensa-gcc -Os -c main.c"},
          {"file": "/x/generated/m/model.c", "command": "xtensa-gcc -O2 -DX -O3 -c model.c"}]
    (tmp_path / "compile_commands.json").write_text(json.dumps(cc))
    assert emu.model_o_flag(tmp_path) == "-O3"
    assert emu.model_o_flag(tmp_path / "nope") == "unknown"


@pytest.mark.skipif(not shutil.which("qemu-system-arm") or not shutil.which("pkg-config")
                    or not (emu.ARM_BIN / "arm-none-eabi-gcc").exists(),
                    reason="needs qemu-system-arm, pkg-config and the Arm GNU toolchain")
def test_live_armv6m_instruction_counter_self_check():
    t = emu.arm_tools()
    text, _ = emu.run_arm(emu.build_mcugrad_arm("", calibrate=True), emu.build_plugin(t["include"]),
                          t["qemu"], 60)
    cal = emu.parse_calib(text)
    assert cal["ok"] == 1 and cal["diff"] == cal["expected"], text
