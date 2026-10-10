"""bench/measure.py without a board: capture() over a fake serial, a real pty, command
construction per (board, runtime), log validation, the atomic evidence writer, provenance, and the
hand-off to bench/collect_static.py. The only path into results/device.csv stays
log -> collect_static."""
from __future__ import annotations

import importlib
import json
import os
import pty
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from test_device_logs import synthetic_log

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
measure = importlib.import_module("measure")
RUNTIMES = ("mcugrad", "tflm", "tflm_ref", "onnx2c")
BOARDS = ("rp2040", "esp32s3")
REAL_TESTSET_N = measure.testset_n
REAL_GIT_STATE = measure.git_state
SIZE_TEXT = """bench.elf  :
section              size        addr
.boot2                256   268435456
.text               36404   268435712
.rodata            796800   268472120
.ram_vector_table     192   536870912
.data                3944   536871104
.bss                19704   536875056
.heap                2048   536894760
.debug_info        215326           0
Total             1078770
"""


class FakeSerial:
    """Anything with readline() -> bytes; b'' means 'read timeout', as in pyserial."""

    port = "/dev/fake"

    def __init__(self, text: str):
        self.lines = [ln.encode() for ln in text.splitlines(keepends=True)]
        self.events: list[str] = []

    def __setattr__(self, name, value):
        if name in ("dtr", "rts"):
            self.events.append(f"{name}={value}")
        else:
            object.__setattr__(self, name, value)

    def readline(self) -> bytes:
        return self.lines.pop(0) if self.lines else b""

    def reset_input_buffer(self) -> None:
        self.events.append("reset_input_buffer")


class Runner:
    """Stands in for measure.run_cmd: records every command; `size -A` gets SIZE_TEXT."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, argv, board, capture=False):
        self.calls.append(list(argv))
        return SIZE_TEXT if capture else ""

    def text(self) -> str:
        return "\n".join(" ".join(c) for c in self.calls)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """No sleeps, no toolchain probes, a clean git tree, and the synthetic logs' 4 images."""
    monkeypatch.setattr(measure, "SETTLE_S", 0)
    monkeypatch.setattr(measure, "tool_versions", lambda *a, **k: {
        "cmake": "cmake version 3.30.0", "idf_py": "ESP-IDF v5.5.5", "picotool": "picotool v2.3.1",
        "pyserial": "3.5"})
    monkeypatch.setattr(measure, "git_state", lambda: ("a" * 40, []))
    monkeypatch.setattr(measure, "testset_n", lambda model: 4)
    monkeypatch.setattr(measure, "tflmicro_rev", lambda path: measure.PICO_TFLMICRO_PIN + "0000")


def test_capture_stops_at_done_and_returns_full_text():
    log = synthetic_log("rp2040", "mnist_cnn") + "MCUGRAD_RESULT after_done=1\n"
    echoed: list[str] = []
    got = measure.capture(FakeSerial(log), timeout=5, echo=echoed.append)
    assert got == synthetic_log("rp2040", "mnist_cnn")        # nothing after DONE
    assert "".join(echoed) == got


def test_capture_joins_partial_lines():
    s = FakeSerial("")
    s.lines = [b"MCUGRAD_BEGIN\n", b"MCUGRAD_RESULT us_me", b"dian=8\n", b"MCUGRAD_DONE\n"]
    assert "us_median=8" in measure.capture(s, timeout=5)


def test_capture_error_line_fails():
    log = "MCUGRAD_BEGIN\nMCUGRAD_ERROR arena too small\nMCUGRAD_DONE\n"
    with pytest.raises(measure.MeasureError, match="arena too small"):
        measure.capture(FakeSerial(log), timeout=5)


def test_capture_stack_overflow_warning_fails():
    log = "MCUGRAD_BEGIN\nMCUGRAD_WARN stack overflowed below __StackBottom\nMCUGRAD_DONE\n"
    with pytest.raises(measure.MeasureError, match="stack overflowed"):
        measure.capture(FakeSerial(log), timeout=5)


def test_capture_without_begin_fails():
    with pytest.raises(measure.MeasureError, match="MCUGRAD_BEGIN"):
        measure.capture(FakeSerial("MCUGRAD_RESULT us_median=8\nMCUGRAD_DONE\n"), timeout=5)


def test_capture_times_out_without_done():
    t0 = time.monotonic()
    with pytest.raises(measure.MeasureError, match="timed out") as ei:
        measure.capture(FakeSerial("MCUGRAD_BEGIN\n"), timeout=0.3)
    assert time.monotonic() - t0 < 5
    assert ei.value.partial == "MCUGRAD_BEGIN\n"       # kept for results/logs/device/failed/


@pytest.mark.parametrize("marker", ["Guru Meditation Error: Core 0 panic'ed", "abort: kernel panic",
                                    "MCUGRAD_ARGMAX 3 7", "EMU_CALIB_CCOUNT 12"])
def test_capture_rejects_crash_and_non_device_markers(marker):
    with pytest.raises(measure.MeasureError, match="invalid run"):
        measure.capture(FakeSerial(f"MCUGRAD_BEGIN\n{marker}\nMCUGRAD_DONE\n"), timeout=5)


def test_capture_serial_exception_is_one_line_error():
    class Dying(FakeSerial):
        def readline(self):
            raise OSError("device reports readiness to read but returned no data")

    with pytest.raises(measure.MeasureError, match="serial") as ei:
        measure.capture(Dying(""), timeout=5)
    assert "\n" not in str(ei.value)


# --- H2: validate before anything is written ---------------------------------------------------
GOOD = [(b, r) for b in BOARDS for r in RUNTIMES]


def _validate(log: str, board="rp2040", runtime="mcugrad", model="mnist_cnn", runs=5, n=4):
    return measure.validate_log(log, board, runtime, model, runs, n)


@pytest.mark.parametrize("board,runtime", GOOD)
def test_validate_accepts_a_good_log_per_board_and_runtime(board, runtime):
    log = synthetic_log(board, "mnist_cnn", runtime=runtime)
    text, kv, begins = _validate(log, board, runtime)
    assert text == log and begins == 1 and kv["harness_version"] == "2"


def test_expected_quant_is_read_from_the_firmware_sources():
    assert measure.expected_quant("mcugrad", "mnist_cnn") == "int8_pc"
    assert measure.expected_quant("tflm", "mnist_cnn") == "int8_pc"
    assert measure.expected_quant("tflm_ref", "cifar_mobilenet") == "int8_pc"
    assert measure.expected_quant("onnx2c", "mnist_cnn") == "int8_qdq"


REJECT = [
    ("board", dict(overrides={"board": "esp32s3"}), {}, "board"),
    ("model", dict(overrides={"model": "cifar_mobilenet"}), {}, "model"),
    ("quant", dict(overrides={"quant": "int8"}), {}, "quant"),
    ("runs", dict(overrides={"runs": 3}), {}, "runs"),
    ("n_images", dict(overrides={"n_images": 1000}), {}, "n_images"),
    ("clock", dict(overrides={"clock_hz": 133000000}), {}, "clock_hz"),
    ("old harness", dict(drop=("harness_version",)), {}, "harness_version/tflm_kernels missing"),
    ("harness v1", dict(overrides={"harness_version": 1}), {}, "harness_version"),
    ("missing key", dict(drop=("out_hash",)), {}, "out_hash"),
    ("missing stack", dict(drop=("stack_infer_bytes",)), {}, "stack_infer_bytes"),
    ("missing clock_measured", dict(drop=("clock_measured_khz",)), {}, "clock_measured_khz"),
    ("missing parse_uart key", dict(drop=("static_ram_bytes",)), {}, "static_ram_bytes"),
    ("runtime key on mcugrad", dict(overrides={}), {"inject": "MCUGRAD_RESULT runtime=tflm\n"},
     "runtime"),
]


@pytest.mark.parametrize("name,kw,extra,needle", REJECT, ids=[r[0] for r in REJECT])
def test_validate_rejects(name, kw, extra, needle):
    log = synthetic_log("rp2040", "mnist_cnn", **kw)
    if "inject" in extra:
        log = log.replace("MCUGRAD_DONE", extra["inject"] + "MCUGRAD_DONE")
    with pytest.raises(measure.MeasureError, match=needle) as ei:
        _validate(log)
    assert "\n" not in str(ei.value)


@pytest.mark.parametrize("runtime,kw,needle", [
    ("tflm", dict(drop=("tflm_kernels",)), "harness_version/tflm_kernels missing"),
    ("tflm", dict(overrides={"tflm_kernels": "reference"}), "tflm_kernels"),
    ("tflm_ref", dict(overrides={"tflm_kernels": "optimized"}), "tflm_kernels"),
    ("tflm", dict(drop=("runtime",)), "runtime"),
    ("tflm", dict(overrides={"runtime": "mcugrad"}), "runtime"),
    ("tflm", dict(drop=("arena_capacity_bytes",)), "arena_capacity_bytes"),
])
def test_validate_rejects_tflm_flavour_mismatch(runtime, kw, needle):
    log = synthetic_log("rp2040", "mnist_cnn", runtime=runtime, **kw)
    with pytest.raises(measure.MeasureError, match=needle):
        _validate(log, runtime=runtime)


def test_validate_rp2040_does_not_need_cycles_but_esp32s3_does():
    _validate(synthetic_log("rp2040", "mnist_cnn", drop=("cycles_median",)))
    with pytest.raises(measure.MeasureError, match="cycles_median"):
        _validate(synthetic_log("esp32s3", "mnist_cnn", drop=("cycles_median",)), "esp32s3")


@pytest.mark.parametrize("marker", ["MCUGRAD_ARGMAX 1 2", "EMU_CALIB_CCOUNT 9", "Guru Meditation Error",
                                    "abort() panic", "MCUGRAD_ERROR x", "MCUGRAD_WARN x"])
def test_validate_rejects_non_device_and_crash_markers(marker):
    log = synthetic_log("rp2040", "mnist_cnn").replace("MCUGRAD_DONE", f"{marker}\nMCUGRAD_DONE")
    with pytest.raises(measure.MeasureError, match="invalid run"):
        _validate(log)


def test_validate_starts_at_the_last_begin_and_rejects_errors_after_it():
    good = synthetic_log("rp2040", "mnist_cnn")
    cut = "boot noise\nMCUGRAD_BEGIN\nMCUGRAD_RESULT board=rp2040\n"       # reset mid-run
    text, kv, begins = _validate(cut + good)
    assert begins == 2 and text.startswith("MCUGRAD_BEGIN\n") and "boot noise" not in text
    assert text == good[good.index("MCUGRAD_BEGIN"):]
    with pytest.raises(measure.MeasureError, match="invalid run"):
        _validate(cut + good.replace("MCUGRAD_DONE", "MCUGRAD_ERROR late\nMCUGRAD_DONE"))
    with pytest.raises(measure.MeasureError, match="MCUGRAD_DONE"):             # last BEGIN has no DONE
        _validate(good + "MCUGRAD_BEGIN\nMCUGRAD_RESULT board=rp2040\n")


def test_testset_n_missing_header_is_an_error_not_1000():
    assert REAL_TESTSET_N("mnist_cnn") == 1000
    with pytest.raises(measure.MeasureError, match="testset.h"):
        REAL_TESTSET_N("no_such_model")


# --- run(): end to end over a fake serial ------------------------------------------------------
def _tree(tmp_path: Path, models=("mnist_cnn", "cifar_mobilenet")) -> dict[str, Path]:
    """results/ plus the three model sources collect_static enumerates."""
    gen, tfl, onx = tmp_path / "generated", tmp_path / "tflm", tmp_path / "onnx2c"
    for m in models:
        (gen / m).mkdir(parents=True)
        (gen / m / "model.h").write_text("#define MODEL_ARENA_BYTES 7840\n")
        (onx / m).mkdir(parents=True)
        (onx / m / "model.h").write_text("#define MODEL_ARENA_BYTES 7840\n")
    tfl.mkdir()
    for m in models:
        (tfl / f"{m}.tflite").write_bytes(b"")
    res = tmp_path / "results"
    res.mkdir()
    return {"results": res, "generated": gen, "tflm": tfl, "onnx2c": onx}


def _extra(t: dict[str, Path]) -> list[str]:
    return ["--generated", str(t["generated"]), "--tflm-models", str(t["tflm"]),
            "--onnx2c-models", str(t["onnx2c"])]


def _run(t, board, runtime, model, logs, runner=None, **kw):
    it = iter([logs] if isinstance(logs, str) else logs)
    args = dict(results=t["results"], port="/dev/fake", skip_build=True, skip_flash=True,
                timeout=5, opener=lambda **k: FakeSerial(next(it)), collect_extra=_extra(t),
                toolchain_version="test-gcc 1.0", force_stale=True, runner=runner or Runner())
    args.update(kw)
    return measure.run(board, runtime, model, **args)


def _log(t, board, runtime, model):
    sub = "" if runtime == "mcugrad" else runtime
    return t["results"] / "logs" / "device" / sub / f"{board}_{model}.log"


@pytest.mark.parametrize("board,runtime,model", [
    ("rp2040", "mcugrad", "mnist_cnn"), ("esp32s3", "tflm_ref", "cifar_mobilenet"),
    ("rp2040", "onnx2c", "mnist_cnn"), ("esp32s3", "tflm", "mnist_cnn")])
def test_run_end_to_end_writes_log_meta_and_csv_row(tmp_path, capsys, board, runtime, model):
    t = _tree(tmp_path)
    log = synthetic_log(board, model, runtime=runtime)
    rows = _run(t, board, runtime, model, log)
    path = _log(t, board, runtime, model)
    assert path.read_text() == log
    assert not list(path.parent.glob("*.tmp*"))
    meta = json.loads(Path(f"{path}.meta.json").read_text())
    assert len(meta["git_sha"]) == 40 and meta["git_dirty"] is False
    assert (meta["board"], meta["runtime"], meta["model"]) == (board, runtime, model)
    assert meta["port"] == "/dev/fake" and meta["toolchain_version"] == "test-gcc 1.0"
    assert meta["bench_runs"] == 5 and meta["elapsed_s"] >= 0
    for k in ("utc_time", "host", "build_dir"):
        assert meta[k]
    # the row comes from bench/collect_static.py reading that log, not from measure.py
    (r,) = [r for r in rows if (r["board"], r["runtime"], r["model"]) == (board, runtime, model)]
    assert (r["us_median"], r["acc"], r["n"]) == ("8", "0.7500", "4")
    assert (r["out_hash"], r["harness_version"]) == ("0x1b2c3d4e", "2")
    assert (t["results"] / "device.csv").exists()
    assert "us_median" in capsys.readouterr().out


def test_run_without_git_records_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(measure, "git_state", lambda: ("unknown", []))
    t = _tree(tmp_path)
    _run(t, "rp2040", "mcugrad", "mnist_cnn", synthetic_log("rp2040", "mnist_cnn"))
    meta = json.loads(Path(f"{_log(t, 'rp2040', 'mcugrad', 'mnist_cnn')}.meta.json").read_text())
    assert meta["git_sha"] == "unknown"


def _only_failed(res: Path) -> list[Path]:
    """Every file under results/ that is not in logs/device/failed/ (must stay empty on failure)."""
    return [p for p in res.rglob("*") if p.is_file() and "failed" not in p.parts]


def test_failed_capture_writes_no_evidence_but_keeps_a_failed_copy(tmp_path):
    t = _tree(tmp_path)
    bad = "MCUGRAD_BEGIN\nMCUGRAD_ERROR schema version\n"
    with pytest.raises(measure.MeasureError):
        _run(t, "rp2040", "mcugrad", "mnist_cnn", bad)
    assert not _only_failed(t["results"])
    (kept,) = (t["results"] / "logs" / "device" / "failed").glob("*_rp2040_mcugrad_mnist_cnn.log")
    assert "schema version" in kept.read_text()


def test_timeout_writes_no_evidence(tmp_path):
    t = _tree(tmp_path)
    with pytest.raises(measure.MeasureError, match="timed out"):
        _run(t, "rp2040", "mcugrad", "mnist_cnn", "MCUGRAD_BEGIN\n", timeout=0.3)
    assert not _only_failed(t["results"])


@pytest.mark.parametrize("kw,needle", [
    (dict(runs=3), "runs"),                                    # log says 5, 3 requested
    (dict(), "n_images")])
def test_run_rejects_a_log_that_does_not_match_the_request(tmp_path, kw, needle):
    t = _tree(tmp_path)
    log = synthetic_log("rp2040", "mnist_cnn", n=5) if needle == "n_images" else \
        synthetic_log("rp2040", "mnist_cnn")
    with pytest.raises(measure.MeasureError, match=needle):
        _run(t, "rp2040", "mcugrad", "mnist_cnn", log, **kw)
    assert not _only_failed(t["results"])


def test_run_rejects_an_old_harness_tflm_log(tmp_path):
    t = _tree(tmp_path)
    log = synthetic_log("rp2040", "mnist_cnn", runtime="tflm_ref",
                        drop=("harness_version", "tflm_kernels"))
    with pytest.raises(measure.MeasureError, match="rebuild with the frozen harness"):
        _run(t, "rp2040", "tflm_ref", "mnist_cnn", log)
    assert not _only_failed(t["results"])


def test_log_is_trimmed_to_the_last_begin(tmp_path):
    t = _tree(tmp_path)
    good = synthetic_log("rp2040", "mnist_cnn")
    _run(t, "rp2040", "mcugrad", "mnist_cnn", "x\nMCUGRAD_BEGIN\nMCUGRAD_RESULT board=r\n" + good)
    path = _log(t, "rp2040", "mcugrad", "mnist_cnn")
    assert path.read_text() == good[good.index("MCUGRAD_BEGIN"):]
    assert json.loads(Path(f"{path}.meta.json").read_text())["begin_count"] == 2


def test_existing_log_is_backed_up_unless_force(tmp_path):
    t = _tree(tmp_path)
    path = _log(t, "rp2040", "mcugrad", "mnist_cnn")
    old = synthetic_log("rp2040", "mnist_cnn", correct=2)
    new = synthetic_log("rp2040", "mnist_cnn", correct=4)
    _run(t, "rp2040", "mcugrad", "mnist_cnn", old)
    _run(t, "rp2040", "mcugrad", "mnist_cnn", new)
    assert path.read_text() == new and Path(f"{path}.prev").read_text() == old
    Path(f"{path}.prev").unlink()
    _run(t, "rp2040", "mcugrad", "mnist_cnn", old, force=True)
    assert path.read_text() == old and not Path(f"{path}.prev").exists()


def test_size_file_and_log_are_written_together_or_not_at_all(tmp_path):
    t = _tree(tmp_path)
    size = t["results"] / "sizes" / "rp2040_mnist_cnn.size"
    with pytest.raises(measure.MeasureError):
        _run(t, "rp2040", "mcugrad", "mnist_cnn", "MCUGRAD_BEGIN\nMCUGRAD_ERROR boom\n",
             skip_build=False)
    assert not size.exists()                                  # staged in memory, dropped
    _run(t, "rp2040", "mcugrad", "mnist_cnn", synthetic_log("rp2040", "mnist_cnn"), skip_build=False)
    assert size.read_text() == SIZE_TEXT and _log(t, "rp2040", "mcugrad", "mnist_cnn").exists()


# --- H4: port opening ----------------------------------------------------------------------------
def test_rp2040_reboots_before_opening_the_port_even_with_skip_flash(tmp_path):
    t = _tree(tmp_path)
    order: list[str] = []
    runner = Runner()

    def run_cmd(argv, board, capture=False):
        order.append("reboot" if argv[:3] == ["picotool", "reboot", "-f"] else "cmd")
        return runner(argv, board, capture)

    def opener(**kw):
        order.append("open")
        return FakeSerial(synthetic_log("rp2040", "mnist_cnn"))

    _run(t, "rp2040", "mcugrad", "mnist_cnn", "", runner=run_cmd, opener=opener)
    assert order == ["reboot", "open"]
    assert measure.reboot_cmd() == ["picotool", "reboot", "-f"]


def test_esp32s3_has_no_picotool_step(tmp_path):
    t = _tree(tmp_path)
    runner = Runner()
    _run(t, "esp32s3", "mcugrad", "mnist_cnn", synthetic_log("esp32s3", "mnist_cnn"), runner=runner)
    assert "picotool" not in runner.text()


@pytest.mark.parametrize("board,expect", [
    ("rp2040", ["reset_input_buffer"]),
    ("esp32s3", ["dtr=False", "rts=True", "rts=False", "reset_input_buffer"])])
def test_prepare_port_flushes_after_open_and_after_the_esp_reset_pulse(board, expect, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    ser = FakeSerial("")
    measure.prepare_port(ser, board)
    assert ser.events == expect


def test_run_flushes_the_input_buffer_before_reading(tmp_path):
    t = _tree(tmp_path)
    seen: list[FakeSerial] = []

    def opener(**kw):
        seen.append(FakeSerial(synthetic_log("rp2040", "mnist_cnn")))
        return seen[0]

    _run(t, "rp2040", "mcugrad", "mnist_cnn", "", opener=opener)
    assert seen[0].events == ["reset_input_buffer"]


def test_open_serial_failure_is_one_line(tmp_path, monkeypatch):
    serial = pytest.importorskip("serial")
    port = tmp_path / "cu.fake"
    port.touch()

    def boom(self):
        raise serial.SerialException(f"[Errno 16] could not open port {port}: Resource busy")

    monkeypatch.setattr(serial.Serial, "open", boom)
    with pytest.raises(measure.MeasureError, match="Resource busy") as ei:
        measure.open_serial(port=str(port), board="rp2040", wait_s=0)
    assert "\n" not in str(ei.value)


def test_port_globs_and_usbmodem_hint_on_esp32s3():
    assert "/dev/cu.wchusbserial*" in measure.PORT_GLOBS
    hint = measure.port_hint("esp32s3", "/dev/cu.usbmodem1101")
    assert "USB-JTAG" in hint and "usbserial" in hint
    assert measure.port_hint("esp32s3", "/dev/cu.usbserial-0") == ""
    assert measure.port_hint("rp2040", "/dev/cu.usbmodem1101") == ""


# --- command construction (never executed) -------------------------------------------------
PROJ = {("rp2040", "mcugrad"): "firmware/rp2040", ("rp2040", "tflm"): "firmware/tflm/rp2040",
        ("rp2040", "tflm_ref"): "firmware/tflm/rp2040",
        ("rp2040", "onnx2c"): "firmware/onnx2c/rp2040",
        ("esp32s3", "mcugrad"): "firmware/esp32s3", ("esp32s3", "tflm"): "firmware/tflm/esp32s3",
        ("esp32s3", "tflm_ref"): "firmware/tflm/esp32s3",
        ("esp32s3", "onnx2c"): "firmware/onnx2c/esp32s3"}


def _text(cmds: list[list[str]]) -> str:
    return "\n".join(" ".join(c) for c in cmds)


def _esp_args(cmds: list[list[str]]) -> list[str]:
    """The idf.py argv inside the `bash -c '. export.sh && idf.py ...'` wrapper."""
    return shlex.split(cmds[0][2].split("&& ", 1)[1])


@pytest.mark.parametrize("board", BOARDS)
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_build_flash_size_commands(board, runtime):
    cmds = measure.build_cmds(board, runtime, "mnist_cnn")
    text = _text(cmds)
    ref = runtime == "tflm_ref"
    bdir = f"{PROJ[board, runtime]}/{'buildref' if ref else 'build'}-mnist_cnn"
    assert bdir in text and ("TFLM_KERNELS=reference" in text) == ref
    assert measure.build_dir(board, runtime, "mnist_cnn") == ROOT / bdir
    if board == "rp2040":
        assert cmds[0][0] == "cmake" and cmds[1][:2] == ["cmake", "--build"]
    else:
        assert cmds[0][:2] == ["bash", "-c"] and "export.sh" in cmds[0][2]
        assert "idf.py" in text and "set-target esp32s3" in text
    flash = measure.flash_cmds(board, runtime, "mnist_cnn", port="/dev/cu.X")
    if board == "rp2040":
        uf2 = str(ROOT / bdir / f"{measure.BINARY[runtime]}.uf2")
        assert flash == [["picotool", "load", "-f", "-x", uf2]]       # one command, -x reboots
    else:
        ftext = _text(flash)
        assert "idf.py" in ftext and "-p /dev/cu.X" in ftext and ftext.endswith("flash")
        assert bdir in ftext
    size = _text(measure.size_cmds(board, runtime, "mnist_cnn"))
    tool = "arm-none-eabi-size" if board == "rp2040" else "xtensa-esp32s3-elf-size"
    assert f"{tool} -A" in size and ".elf" in size


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_rp2040_always_passes_bench_runs_and_never_cmake_c_flags(runtime):
    for runs, args in ((None, ()), (3, (3,))):
        text = _text(measure.build_cmds("rp2040", runtime, "mnist_cnn", *args))
        assert f"-DBENCH_RUNS={runs or 5}" in text
        assert "CMAKE_C_FLAGS" not in text and "CMAKE_CXX_FLAGS" not in text
        assert "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON" in text
    assert "-DMCUGRAD_MODEL_DIR=" in _text(measure.build_cmds("rp2040", "mcugrad", "mnist_cnn"))


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_esp32s3_always_passes_extra_defs(runtime):
    a = _esp_args(measure.build_cmds("esp32s3", runtime, "mnist_cnn"))
    assert "-DMCUGRAD_EXTRA_DEFS=BENCH_RUNS=5" in a
    a = _esp_args(measure.build_cmds("esp32s3", runtime, "mnist_cnn", 3))
    assert "-DMCUGRAD_EXTRA_DEFS=BENCH_RUNS=3" in a


def test_tight_arena_pass_two_build_commands():
    a = _esp_args(measure.build_cmds("esp32s3", "tflm", "mnist_cnn", 5, 48))
    assert "-DMCUGRAD_EXTRA_DEFS=BENCH_RUNS=5;TFLM_ARENA_BYTES=48" in a
    rp = _text(measure.build_cmds("rp2040", "tflm_ref", "mnist_cnn", 5, 48))
    assert "-DMCUGRAD_TFLM_ARENA_BYTES=48" in rp and "-DBENCH_RUNS=5" in rp
    assert "ARENA" not in _text(measure.build_cmds("rp2040", "tflm_ref", "mnist_cnn"))


def test_model_defines_per_runtime():
    rp = _text(measure.build_cmds("rp2040", "mcugrad", "mnist_cnn", 3))
    assert "-DMCUGRAD_MODEL_DIR=" in rp and "firmware/generated/mnist_cnn" in rp
    es = _text(measure.build_cmds("esp32s3", "onnx2c", "mnist_cnn", 3))
    assert "-DMCUGRAD_ONNX2C_MODEL=mnist_cnn" in es
    assert "-DMCUGRAD_TFLM_MODEL=cifar_mobilenet" in _text(
        measure.build_cmds("rp2040", "tflm", "cifar_mobilenet"))


def test_evidence_paths_match_collect_static():
    r = ROOT / "results"
    assert measure.log_path("rp2040", "mcugrad", "mnist_cnn") == \
        r / "logs/device/rp2040_mnist_cnn.log"
    assert measure.log_path("esp32s3", "tflm_ref", "cifar_mobilenet") == \
        r / "logs/device/tflm_ref/esp32s3_cifar_mobilenet.log"
    assert measure.log_path("esp32s3", "tflm_ref", "cifar_mobilenet", loose=True) == \
        r / "logs/device/tflm_ref/loose/esp32s3_cifar_mobilenet.log"
    assert measure.size_path("esp32s3", "onnx2c", "mnist_cnn") == \
        r / "sizes/onnx2c/esp32s3_mnist_cnn.size"
    assert measure.size_path("rp2040", "mcugrad", "mnist_cnn_nofuse") == \
        r / "sizes/rp2040_mnist_cnn_nofuse.size"


def test_discover_port(tmp_path):
    pat = [str(tmp_path / "cu.usbmodem*"), str(tmp_path / "cu.usbserial*")]
    with pytest.raises(measure.MeasureError, match=r"no serial port found.*cu\.usbmodem"):
        measure.discover_port(None, 0, patterns=pat)
    (tmp_path / "cu.usbmodem1").touch()
    assert measure.discover_port(None, 0, patterns=pat) == str(tmp_path / "cu.usbmodem1")
    (tmp_path / "cu.usbserial-2").touch()
    with pytest.raises(measure.MeasureError, match=r"2 candidates.*--port"):
        measure.discover_port(None, 0, patterns=pat)
    assert measure.discover_port("/x/explicit", 0, patterns=pat,
                                 exists=lambda p: True) == "/x/explicit"


# --- M4: timeouts ---------------------------------------------------------------------------------
def _emulated(res: Path) -> None:
    (res / "emulated.csv").write_text(
        "isa,runtime,kernels,model,fusion,n,correct,instr_median\n"
        "armv6m,mcugrad,mcugrad,cifar_mobilenet,fused,400,333,16101414\n"
        "armv6m,mcugrad,mcugrad,mnist_cnn,fused,1000,982,2732632\n"
        "xtensa-lx7,tflm,tflm-reference,cifar_mobilenet,fused,400,333,142616525\n"
        "armv6m,tflm,tflm-reference,cifar_mobilenet,fused,400,333,49151339\n")


def test_default_timeout_from_the_emulated_floor(tmp_path):
    _emulated(tmp_path)
    t = lambda *a: measure.default_timeout(*a, results=tmp_path)           # noqa: E731
    assert t("rp2040", "mcugrad", "cifar_mobilenet", 5, 400) == pytest.approx(
        16101414 * 5 * 400 / 125e6 * 3)
    assert t("esp32s3", "tflm_ref", "cifar_mobilenet", 5, 400) == pytest.approx(
        142616525 * 5 * 400 / 240e6 * 3)
    assert t("rp2040", "tflm_ref", "cifar_mobilenet", 5, 400) == pytest.approx(
        49151339 * 5 * 400 / 125e6 * 3)
    assert t("rp2040", "mcugrad", "mnist_cnn", 5, 1000) == 600            # 328 s -> floor of 600
    assert t("rp2040", "tflm", "mnist_cnn", 5, 1000) == 3 * 3600          # no emulated row
    assert t("rp2040", "onnx2c", "mnist_cnn", 5, 1000) == 3 * 3600
    assert t("rp2040", "tflm_ref", "mnist_cnn", 5, 1000) == 3 * 3600      # row absent here
    assert measure.default_timeout("rp2040", "mcugrad", "mnist_cnn", 5, 1000,
                                   results=tmp_path / "nowhere") == 3 * 3600


# --- M1: stale builds ----------------------------------------------------------------------------
def _fake_build(tmp_path: Path, cache_lines: list[str]):
    elf, cache = tmp_path / "x.elf", tmp_path / "CMakeCache.txt"
    src = tmp_path / "model.c"
    src.write_text("int x;")
    elf.write_text("elf")
    cache.write_text("\n".join(cache_lines) + "\n")
    os.utime(src, (1000, 1000))
    os.utime(elf, (2000, 2000))
    return elf, cache, src


def test_stale_problems(tmp_path):
    elf, cache, src = _fake_build(tmp_path, [
        "MCUGRAD_MODEL_DIR:PATH=/m", "BENCH_RUNS:STRING=5", "TFLM_KERNELS:STRING=optimized"])
    expect = {"MCUGRAD_MODEL_DIR": "/m", "BENCH_RUNS": "5", "TFLM_KERNELS": "optimized"}
    assert measure.stale_problems(elf, cache, [src], expect, "rp2040") == []
    os.utime(src, (3000, 3000))
    (p,) = measure.stale_problems(elf, cache, [src], expect, "rp2040")
    assert "newer than the ELF" in p and "model.c" in p
    os.utime(src, (1000, 1000))
    bad = measure.stale_problems(elf, cache, [src], {**expect, "BENCH_RUNS": "3",
                                                     "MCUGRAD_MODEL_DIR": "/other"}, "rp2040")
    assert len(bad) == 2 and any("BENCH_RUNS" in b and "'5'" in b for b in bad)
    assert measure.stale_problems(tmp_path / "gone.elf", cache, [src], expect, "rp2040")
    assert measure.stale_problems(elf, tmp_path / "gone.txt", [src], expect, "rp2040")


def test_stale_problems_reads_bench_runs_from_esp_extra_defs(tmp_path):
    elf, cache, src = _fake_build(tmp_path, [
        "MCUGRAD_EXTRA_DEFS:UNINITIALIZED=BENCH_RUNS=5;TFLM_ARENA_BYTES=64"])
    assert measure.stale_problems(elf, cache, [src], {"BENCH_RUNS": "5"}, "esp32s3") == []
    assert measure.stale_problems(elf, cache, [src], {"BENCH_RUNS": "3"}, "esp32s3")


def test_expected_cache_per_runtime():
    assert measure.expected_cache("rp2040", "tflm_ref", "mnist_cnn", 5) == {
        "MCUGRAD_TFLM_MODEL": "mnist_cnn", "TFLM_KERNELS": "reference", "BENCH_RUNS": "5"}
    assert measure.expected_cache("rp2040", "tflm", "mnist_cnn", 5)["TFLM_KERNELS"] == "optimized"
    assert measure.expected_cache("esp32s3", "mcugrad", "mnist_cnn", 3)["MCUGRAD_MODEL_DIR"] == \
        str(ROOT / "firmware" / "generated" / "mnist_cnn")
    assert measure.expected_cache("rp2040", "onnx2c", "mnist_cnn", 5)["MCUGRAD_ONNX2C_MODEL"] == \
        "mnist_cnn"


def test_skip_build_is_refused_without_a_fresh_elf_unless_force_stale(tmp_path):
    t = _tree(tmp_path)
    log = synthetic_log("rp2040", "mnist_cnn")
    with pytest.raises(measure.MeasureError, match="stale|ELF") as ei:
        _run(t, "rp2040", "mcugrad", "mnist_cnn", log, force_stale=False)
    assert "--force-stale" in str(ei.value) and not _only_failed(t["results"])
    _run(t, "rp2040", "mcugrad", "mnist_cnn", log)                      # helper passes force_stale
    meta = json.loads(Path(f"{_log(t, 'rp2040', 'mcugrad', 'mnist_cnn')}.meta.json").read_text())
    assert meta["force_stale"] is True and meta["stale_problems"]


# --- M2: provenance ------------------------------------------------------------------------------
def test_dirty_tree_is_refused_unless_allow_dirty(tmp_path, monkeypatch):
    monkeypatch.setattr(measure, "git_state", lambda: ("b" * 40, [" M bench/measure.py"]))
    t = _tree(tmp_path)
    log = synthetic_log("rp2040", "mnist_cnn")
    with pytest.raises(measure.MeasureError, match="uncommitted.*--allow-dirty") as ei:
        _run(t, "rp2040", "mcugrad", "mnist_cnn", log)
    assert "bench/measure.py" in str(ei.value) and not _only_failed(t["results"])
    _run(t, "rp2040", "mcugrad", "mnist_cnn", log, allow_dirty=True)
    meta = json.loads(Path(f"{_log(t, 'rp2040', 'mcugrad', 'mnist_cnn')}.meta.json").read_text())
    assert meta["git_dirty"] is True and meta["allow_dirty"] is True
    assert meta["dirty_paths"] == [" M bench/measure.py"]


def test_git_state_reports_dirty_paths_of_the_three_trees(tmp_path):
    sha, dirty = REAL_GIT_STATE()                            # un-patched on purpose
    assert sha == "unknown" or len(sha) == 40
    assert isinstance(dirty, list)


def test_meta_has_the_provenance_fields(tmp_path):
    t = _tree(tmp_path)
    log = synthetic_log("rp2040", "mnist_cnn")
    _run(t, "rp2040", "mcugrad", "mnist_cnn", log)
    path = _log(t, "rp2040", "mcugrad", "mnist_cnn")
    meta = json.loads(Path(f"{path}.meta.json").read_text())
    import hashlib
    assert meta["log_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    gen = ROOT / "firmware" / "generated" / "mnist_cnn"
    assert meta["inputs_sha256"]["model.c"] == hashlib.sha256((gen / "model.c").read_bytes()).hexdigest()
    assert set(meta["inputs_sha256"]) >= {"model.c", "testset.c", "model.h"}
    for k in ("elf_sha256", "compiler", "opt_flags", "tool_versions", "checks", "console",
              "allow_dirty", "force_stale", "allow_unpinned", "tight_arena", "begin_count"):
        assert k in meta, k
    assert meta["tool_versions"]["cmake"].startswith("cmake") and meta["compiler"]
    assert meta["console"] == {"port": "/dev/fake", "baud": 115200, "stdio": "usb-cdc"}
    assert meta["tight_arena"] is None and meta["allow_unpinned"] is False


def test_inputs_sha256_per_runtime():
    keys = lambda rt: set(measure.inputs_sha256(rt, "mnist_cnn"))            # noqa: E731
    assert {"model.c", "testset.c", "model.h"} <= keys("mcugrad")
    assert {"mnist_cnn.tflite", "testset.c"} <= keys("tflm")
    assert {"model.c", "model.h", "testset.c"} <= keys("onnx2c")


def test_opt_flags_from_compile_commands(tmp_path):
    cc = [
        {"directory": "/b", "file": "/r/firmware/generated/mnist_cnn/model.c",
         "command": "arm-none-eabi-gcc -mcpu=cortex-m0plus -O3 -DNDEBUG -std=gnu11 -c model.c"},
        {"directory": "/b", "file": "/r/firmware/generated/mnist_cnn/testset.c",
         "arguments": ["gcc", "-O2", "-c", "testset.c"]},
        {"directory": "/b", "file": "/p/src/tensorflow/lite/micro/kernels/conv.cc",
         "command": "g++ -Os -c conv.cc"},
        {"directory": "/b", "file": "/p/src/other.cc", "command": "g++ -O0 -c other.cc"}]
    (tmp_path / "compile_commands.json").write_text(json.dumps(cc))
    assert measure.opt_flags(tmp_path, "mnist_cnn") == {
        "model.c": ["-O3", "-DNDEBUG"], "testset.c": ["-O2"], "tflm_kernel": ["-Os"]}
    assert measure.opt_flags(tmp_path / "none", "mnist_cnn") == {}


def test_cmake_cache_compiler_version(tmp_path):
    (tmp_path / "CMakeCache.txt").write_text(
        "// c\nCMAKE_C_COMPILER:FILEPATH=/usr/bin/true\nFOO:STRING=a=b\n")
    cache = measure.read_cache(tmp_path / "CMakeCache.txt")
    assert cache["CMAKE_C_COMPILER"] == "/usr/bin/true" and cache["FOO"] == "a=b"


# --- M3: pico-tflmicro pin -----------------------------------------------------------------------
def test_default_tflmicro_path_prefers_project_local_then_home(monkeypatch, tmp_path):
    """.deps/pico-tflmicro (project-local, docs/ENVIRONMENT.md) wins when present; else $HOME."""
    monkeypatch.delenv("PICO_TFLMICRO_PATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(measure, "ROOT", tmp_path / "repo")
    assert measure.cfg()["PICO_TFLMICRO_PATH"] == f"{tmp_path}/pico-tflmicro"   # even if absent
    (tmp_path / "repo" / ".deps" / "pico-tflmicro").mkdir(parents=True)
    assert measure.cfg()["PICO_TFLMICRO_PATH"] == str(tmp_path / "repo" / ".deps" / "pico-tflmicro")


@pytest.mark.parametrize("runtime", ["tflm", "tflm_ref"])
def test_unpinned_pico_tflmicro_is_refused_on_rp2040(tmp_path, monkeypatch, runtime):
    monkeypatch.setattr(measure, "tflmicro_rev", lambda path: "0123456789abcdef")
    t = _tree(tmp_path)
    log = synthetic_log("rp2040", "mnist_cnn", runtime=runtime)
    with pytest.raises(measure.MeasureError, match=f"dfea53b.*--allow-unpinned"):
        _run(t, "rp2040", runtime, "mnist_cnn", log)
    assert not _only_failed(t["results"])
    _run(t, "rp2040", runtime, "mnist_cnn", log, allow_unpinned=True)
    meta = json.loads(Path(f"{_log(t, 'rp2040', runtime, 'mnist_cnn')}.meta.json").read_text())
    assert meta["allow_unpinned"] is True and meta["pico_tflmicro_rev"] == "0123456789abcdef"


def test_pin_is_not_checked_for_other_runtimes_or_esp32s3(tmp_path, monkeypatch):
    monkeypatch.setattr(measure, "tflmicro_rev", lambda path: "0123456789abcdef")
    t = _tree(tmp_path)
    _run(t, "rp2040", "mcugrad", "mnist_cnn", synthetic_log("rp2040", "mnist_cnn"))
    _run(t, "esp32s3", "tflm", "mnist_cnn", synthetic_log("esp32s3", "mnist_cnn", runtime="tflm"))


# --- result checks (never gating) ----------------------------------------------------------------
def _host_log(res: Path, name: str, **kv) -> None:
    d = res / "logs" / "host"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("MCUGRAD_BEGIN\n" + "".join(
        f"MCUGRAD_RESULT {k}={v}\n" for k, v in kv.items()) + "MCUGRAD_DONE\n")


def _kv(board="rp2040", runtime="mcugrad", n=1000, correct=982, **ov):
    import parse_uart  # noqa: PLC0415
    text = synthetic_log(board, "mnist_cnn", n=n, correct=correct, runtime=runtime, overrides=ov)
    return parse_uart.parse(text)


def test_result_checks_all_pass(tmp_path):
    _emulated(tmp_path)
    _host_log(tmp_path, "mcugrad_host_mnist_cnn.log", out_hash="0x1b2c3d4e")
    c = measure.result_checks(_kv(), "rp2040", "mcugrad", "mnist_cnn", tmp_path)
    assert {k: v["status"] for k, v in c.items()} == {
        "correct_vs_host": "pass", "out_hash_vs_host": "pass", "out_hash_runs_equal": "pass",
        "run_spread": "pass", "clock_measured": "pass"}


def test_result_checks_record_failures_without_raising(tmp_path):
    _emulated(tmp_path)
    _host_log(tmp_path, "mcugrad_host_mnist_cnn.log", out_hash="0xdeadbeef")
    kv = _kv(correct=981, out_hash_runs_equal=0, us_run_medians="8,8,8,8,12",
             clock_measured_khz=120000)
    c = measure.result_checks(kv, "rp2040", "mcugrad", "mnist_cnn", tmp_path)
    assert {k: v["status"] for k, v in c.items()} == {
        "correct_vs_host": "fail", "out_hash_vs_host": "fail", "out_hash_runs_equal": "fail",
        "run_spread": "warn", "clock_measured": "fail"}
    assert "981" in c["correct_vs_host"]["detail"] and "982" in c["correct_vs_host"]["detail"]


def test_result_checks_skip_when_no_reference(tmp_path):
    c = measure.result_checks(_kv(), "rp2040", "mcugrad", "mnist_cnn", tmp_path)
    assert c["correct_vs_host"]["status"] == "skip" and c["out_hash_vs_host"]["status"] == "skip"


def test_correct_falls_back_to_codegen_csv_only_for_matching_n(tmp_path):
    (tmp_path / "codegen.csv").write_text(
        "model,fusion,n,testset_n,mismatches,int8_acc\n"
        "mnist_cnn,on,1000,1000,0,0.9820\ncifar_mobilenet,on,1000,400,0,0.8290\n")
    ok = measure.result_checks(_kv(), "rp2040", "mcugrad", "mnist_cnn", tmp_path)
    assert ok["correct_vs_host"]["status"] == "pass"
    kv = _kv(n=400, correct=333)
    kv["model"] = "cifar_mobilenet"
    cif = measure.result_checks(kv, "rp2040", "mcugrad", "cifar_mobilenet", tmp_path)
    assert cif["correct_vs_host"]["status"] == "skip"


# --- --tight-arena -------------------------------------------------------------------------------
def _tflm(board, arena_bytes=1234, cap=1248, **ov):
    ov = {"arena_bytes": arena_bytes, "arena_capacity_bytes": cap, **ov}
    return synthetic_log(board, "mnist_cnn", runtime="tflm_ref", overrides=ov)


@pytest.mark.parametrize("board", BOARDS)
def test_tight_arena_two_passes_only_the_second_is_evidence(tmp_path, board):
    t = _tree(tmp_path)
    runner = Runner()
    loose = _tflm(board, 1234, 8192)                  # pass 1: default (loose) arena
    tight = _tflm(board, 1234, 1248)                  # pass 2: 1234 rounded up to 16
    _run(t, board, "tflm_ref", "mnist_cnn", [loose, tight], runner=runner, skip_build=False,
         tight_arena=True)
    builds = [c for c in runner.calls if c[0] in ("cmake", "bash")
              and ("-S" in c or "set-target" in " ".join(c))]
    assert len(builds) == 2
    first, second = (" ".join(c) for c in builds)
    arena_key = "TFLM_ARENA_BYTES=1248"
    assert "ARENA" not in first and arena_key in second
    assert _log(t, board, "tflm_ref", "mnist_cnn").read_text() == tight
    lp = t["results"] / "logs" / "device" / "tflm_ref" / "loose" / f"{board}_mnist_cnn.log"
    assert lp.read_text() == loose
    assert len(list((t["results"] / "sizes" / "tflm_ref").glob("*.size"))) == 1
    meta = json.loads(Path(f"{_log(t, board, 'tflm_ref', 'mnist_cnn')}.meta.json").read_text())
    assert meta["tight_arena"] == {
        "pass1_arena_bytes": 1234, "pass1_arena_capacity_bytes": 8192, "final_arena_bytes": 1248,
        "rebuilt": True, "pass1_log": os.path.relpath(lp, t["results"].parent)}


def test_tight_arena_rejects_a_pass_two_that_is_not_the_requested_arena(tmp_path):
    t = _tree(tmp_path)
    for tight in (_tflm("rp2040", 1234, 8192),                 # capacity not applied
                  _tflm("rp2040", 1300, 1248)):                # used bytes moved between passes
        with pytest.raises(measure.MeasureError, match="arena"):
            _run(t, "rp2040", "tflm_ref", "mnist_cnn", [_tflm("rp2040", 1234, 8192), tight],
                 skip_build=False, tight_arena=True)
        assert not _log(t, "rp2040", "tflm_ref", "mnist_cnn").exists()
        assert not (t["results"] / "sizes" / "tflm_ref").exists()


def test_tight_arena_needs_a_tflm_runtime_and_a_build(tmp_path):
    t = _tree(tmp_path)
    with pytest.raises(measure.MeasureError, match="tflm"):
        _run(t, "rp2040", "mcugrad", "mnist_cnn", "", tight_arena=True, skip_build=False)
    with pytest.raises(measure.MeasureError, match="skip-build"):
        _run(t, "rp2040", "tflm", "mnist_cnn", "", tight_arena=True)


def test_dry_run_tight_arena_shows_both_passes(capsys):
    assert measure.main(["--dry-run", "--board", "rp2040", "--runtime", "tflm_ref",
                         "--model", "mnist_cnn", "--tight-arena"]) == 0
    out = capsys.readouterr().out
    assert "pass 1" in out and "pass 2" in out and "-DMCUGRAD_TFLM_ARENA_BYTES=" in out
    assert out.count("picotool load -f -x") == 2 and out.count("picotool reboot -f") == 2
    assert "/loose/" in out


# --- --sizes-only: build + size -A, no board -----------------------------------------------------
def _no_serial(**kw):
    raise AssertionError("--sizes-only must not open a serial port")


def _sizes(t, board, runtime, model, **kw):
    kw.setdefault("runner", Runner())
    return _run(t, board, runtime, model, "", skip_build=False, skip_flash=False,
                opener=_no_serial, sizes_only=True, **kw)


@pytest.mark.parametrize("board,runtime", [("rp2040", "mcugrad"), ("esp32s3", "tflm_ref"),
                                           ("rp2040", "onnx2c")])
def test_sizes_only_writes_the_size_file_and_nothing_else(tmp_path, monkeypatch, board, runtime):
    t = _tree(tmp_path)
    runner = Runner()

    def no_port(*a, **k):
        raise AssertionError("--sizes-only must not look for a serial port")
    monkeypatch.setattr(measure, "discover_port", no_port)
    _sizes(t, board, runtime, "mnist_cnn", runner=runner)
    size = measure.size_path(board, runtime, "mnist_cnn", t["results"])
    assert size.read_text() == SIZE_TEXT
    assert not list(t["results"].rglob("*.log*")) and not list(t["results"].rglob("*.meta.json"))
    assert not list(t["results"].rglob("*.tmp*"))
    text = runner.text()
    assert "size" in text and ("cmake --build" in text or "idf.py" in text)
    for banned in ("picotool load", "picotool reboot", " flash", "reboot"):
        assert banned not in text, text
    assert "BENCH_RUNS=5" in text                      # the same like-for-like build flags


def test_sizes_only_keeps_an_equal_committed_size_file(tmp_path):
    t = _tree(tmp_path)
    dest = measure.size_path("rp2040", "mcugrad", "mnist_cnn", t["results"])
    dest.parent.mkdir(parents=True)
    dest.write_text(SIZE_TEXT + "\n")                # same allocated sections, different bytes
    before = dest.read_text()
    _sizes(t, "rp2040", "mcugrad", "mnist_cnn")
    assert dest.read_text() == before


def test_sizes_only_refuses_tight_arena_and_skip_build(tmp_path):
    t = _tree(tmp_path)
    with pytest.raises(measure.MeasureError, match="tight-arena"):
        _sizes(t, "rp2040", "tflm", "mnist_cnn", tight_arena=True)
    with pytest.raises(measure.MeasureError, match="skip-build"):
        _run(t, "rp2040", "mcugrad", "mnist_cnn", "", sizes_only=True, skip_build=True)
    assert not list(t["results"].rglob("*.size"))


def test_sizes_only_cli_conflicts_are_one_line_errors(capsys):
    base = ["--board", "rp2040", "--runtime", "tflm", "--model", "mnist_cnn", "--sizes-only"]
    for extra, needle in ((["--tight-arena"], "tight-arena"), (["--skip-build"], "skip-build")):
        for dry in ([], ["--dry-run"]):
            assert measure.main(base + extra + dry) == 1
            err = capsys.readouterr().err
            assert needle in err and err.count("\n") == 1


@pytest.mark.parametrize("board,runtime,tool", [("esp32s3", "tflm_ref", "xtensa-esp32s3-elf-size"),
                                                ("rp2040", "onnx2c", "arm-none-eabi-size")])
def test_dry_run_sizes_only_shows_build_and_size_only(capsys, board, runtime, tool):
    assert measure.main(["--dry-run", "--sizes-only", "--board", board, "--runtime", runtime,
                         "--model", "cifar_mobilenet"]) == 0
    out = capsys.readouterr().out
    assert "BENCH_RUNS=5" in out and tool in out and ".size" in out
    for banned in ("flash", "picotool load", "capture", ".log", "meta.json", "RTS", "reboot"):
        assert banned not in out, (banned, out)


def test_pty_round_trip():
    serial = pytest.importorskip(
        "serial", reason="pyserial missing: python3 -m pip install pyserial")
    try:
        master, slave = pty.openpty()
    except OSError as e:                      # e.g. a sandbox without /dev/ptmx
        pytest.skip(f"cannot allocate a pty here: {e}")
    log = synthetic_log("rp2040", "mnist_cnn")
    try:
        with serial.Serial(os.ttyname(slave), 115200, timeout=0.2) as ser:
            def feed() -> None:
                for ln in log.splitlines(keepends=True):
                    os.write(master, ln.encode())
                    time.sleep(0.005)
            th = threading.Thread(target=feed)
            th.start()
            got = measure.capture(ser, timeout=10)
            th.join()
    finally:
        os.close(master)
        os.close(slave)
    assert got == log


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(ROOT / "bench" / "measure.py"), *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=60)


def test_cli_dry_run_subprocess():
    before = sorted((ROOT / "results").rglob("*"))
    p = _cli("--dry-run", "--board", "rp2040", "--runtime", "tflm_ref", "--model", "mnist_cnn")
    assert p.returncode == 0, p.stderr
    for n in ("cmake", "TFLM_KERNELS=reference", "buildref-mnist_cnn", "picotool load -f -x",
              "-DBENCH_RUNS=5", "picotool reboot -f"):
        assert n in p.stdout, (n, p.stdout)
    assert sorted((ROOT / "results").rglob("*")) == before


def test_dry_run_esp32s3(capsys):
    assert measure.main(["--dry-run", "--board", "esp32s3", "--runtime", "mcugrad",
                         "--model", "mnist_cnn", "--port", "/dev/cu.usbserial-1"]) == 0
    out = capsys.readouterr().out
    for n in ("idf.py", "set-target esp32s3", "build-mnist_cnn", "-p /dev/cu.usbserial-1 flash",
              "xtensa-esp32s3-elf-size", "RTS reset", "BENCH_RUNS=5"):
        assert n in out, (n, out)


def test_missing_model_is_one_line_error(capsys):
    assert measure.main(["--board", "rp2040", "--runtime", "mcugrad", "--model", "nope",
                         "--skip-build", "--skip-flash"]) == 1
    err = capsys.readouterr().err
    assert "nope" in err and err.count("\n") == 1


def test_make_reproduce_fails_when_figures_cannot_be_generated():
    mk = (ROOT / "Makefile").read_text()
    block = mk[mk.index("\nreproduce:"):].split("\n\n")[0]
    assert "continuing" not in block and "|| echo" not in block
    assert "pip install matplotlib" in block and "exit 1" in block
