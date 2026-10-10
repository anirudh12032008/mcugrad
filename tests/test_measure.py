"""bench/measure.py without a board: capture() over a fake serial, a real pty, command
construction per (board, runtime), the atomic log + meta writer, and the hand-off to
bench/collect_static.py. The only path into results/device.csv stays log -> collect_static."""
from __future__ import annotations

import importlib
import json
import os
import pty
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


class FakeSerial:
    """Anything with readline() -> bytes; b'' means 'read timeout', as in pyserial."""

    def __init__(self, text: str):
        self.lines = [ln.encode() for ln in text.splitlines(keepends=True)]

    def readline(self) -> bytes:
        return self.lines.pop(0) if self.lines else b""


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
    with pytest.raises(measure.MeasureError, match="timed out"):
        measure.capture(FakeSerial("MCUGRAD_BEGIN\n"), timeout=0.3)
    assert time.monotonic() - t0 < 5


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


@pytest.mark.parametrize("board,runtime,model", [
    ("rp2040", "mcugrad", "mnist_cnn"), ("esp32s3", "tflm_ref", "cifar_mobilenet")])
def test_run_end_to_end_writes_log_meta_and_csv_row(tmp_path, capsys, board, runtime, model):
    t = _tree(tmp_path)
    log = synthetic_log(board, model)
    rows = measure.run(
        board, runtime, model, results=t["results"], port="/dev/fake", skip_build=True,
        skip_flash=True, timeout=5, opener=lambda **kw: FakeSerial(log),
        collect_extra=_extra(t), toolchain_version="test-gcc 1.0")
    sub = "" if runtime == "mcugrad" else runtime
    path = t["results"] / "logs" / "device" / sub / f"{board}_{model}.log"
    assert path.read_text() == log
    assert not list(path.parent.glob("*.tmp*"))
    meta = json.loads(Path(f"{path}.meta.json").read_text())
    assert len(meta["git_sha"]) == 40 and isinstance(meta["git_dirty"], bool)
    assert (meta["board"], meta["runtime"], meta["model"]) == (board, runtime, model)
    assert meta["port"] == "/dev/fake" and meta["toolchain_version"] == "test-gcc 1.0"
    assert meta["bench_runs"] == 5 and meta["elapsed_s"] >= 0
    for k in ("utc_time", "host", "build_dir"):
        assert meta[k]
    # the row comes from bench/collect_static.py reading that log, not from measure.py
    (r,) = [r for r in rows if (r["board"], r["runtime"], r["model"]) == (board, runtime, model)]
    assert (r["us_median"], r["acc"], r["n"]) == ("8", "0.7500", "4")
    assert (t["results"] / "device.csv").exists()
    assert "us_median" in capsys.readouterr().out


def test_failed_capture_writes_no_log(tmp_path):
    t = _tree(tmp_path)
    bad = "MCUGRAD_BEGIN\nMCUGRAD_ERROR schema version\n"
    with pytest.raises(measure.MeasureError):
        measure.run("rp2040", "mcugrad", "mnist_cnn", results=t["results"], port="/dev/fake",
                    skip_build=True, skip_flash=True, timeout=5,
                    opener=lambda **kw: FakeSerial(bad), collect_extra=_extra(t))
    assert not list(t["results"].rglob("*.log*"))


def test_timeout_writes_no_log(tmp_path):
    t = _tree(tmp_path)
    with pytest.raises(measure.MeasureError, match="timed out"):
        measure.run("rp2040", "mcugrad", "mnist_cnn", results=t["results"], port="/dev/fake",
                    skip_build=True, skip_flash=True, timeout=0.3,
                    opener=lambda **kw: FakeSerial("MCUGRAD_BEGIN\n"), collect_extra=_extra(t))
    assert not list(t["results"].rglob("*.log*"))


# --- command construction (never executed) -------------------------------------------------
PROJ = {("rp2040", "mcugrad"): "firmware/rp2040", ("rp2040", "tflm"): "firmware/tflm/rp2040",
        ("rp2040", "tflm_ref"): "firmware/tflm/rp2040",
        ("rp2040", "onnx2c"): "firmware/onnx2c/rp2040",
        ("esp32s3", "mcugrad"): "firmware/esp32s3", ("esp32s3", "tflm"): "firmware/tflm/esp32s3",
        ("esp32s3", "tflm_ref"): "firmware/tflm/esp32s3",
        ("esp32s3", "onnx2c"): "firmware/onnx2c/esp32s3"}


def _text(cmds: list[list[str]]) -> str:
    return "\n".join(" ".join(c) for c in cmds)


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
    flash = _text(measure.flash_cmds(board, runtime, "mnist_cnn", port="/dev/cu.X"))
    if board == "rp2040":
        assert "picotool load -f" in flash and "picotool reboot" in flash and ".uf2" in flash
    else:
        assert "idf.py" in flash and "-p /dev/cu.X" in flash and flash.endswith("flash")
    assert bdir in flash
    size = _text(measure.size_cmds(board, runtime, "mnist_cnn"))
    tool = "arm-none-eabi-size" if board == "rp2040" else "xtensa-esp32s3-elf-size"
    assert f"{tool} -A" in size and ".elf" in size


def test_runs_flag_and_model_dirs():
    rp = _text(measure.build_cmds("rp2040", "mcugrad", "mnist_cnn", runs=3))
    assert "-DCMAKE_C_FLAGS=-DBENCH_RUNS=3" in rp and "-DCMAKE_CXX_FLAGS=-DBENCH_RUNS=3" in rp
    assert "-DMCUGRAD_MODEL_DIR=" in rp and "firmware/generated/mnist_cnn" in rp
    es = _text(measure.build_cmds("esp32s3", "onnx2c", "mnist_cnn", runs=3))
    assert "-DMCUGRAD_EXTRA_DEFS=BENCH_RUNS=3" in es and "-DMCUGRAD_ONNX2C_MODEL=mnist_cnn" in es
    assert "-DMCUGRAD_TFLM_MODEL=cifar_mobilenet" in _text(
        measure.build_cmds("rp2040", "tflm", "cifar_mobilenet"))


def test_evidence_paths_match_collect_static():
    r = ROOT / "results"
    assert measure.log_path("rp2040", "mcugrad", "mnist_cnn") == \
        r / "logs/device/rp2040_mnist_cnn.log"
    assert measure.log_path("esp32s3", "tflm_ref", "cifar_mobilenet") == \
        r / "logs/device/tflm_ref/esp32s3_cifar_mobilenet.log"
    assert measure.size_path("esp32s3", "onnx2c", "mnist_cnn") == \
        r / "sizes/onnx2c/esp32s3_mnist_cnn.size"
    assert measure.size_path("rp2040", "mcugrad", "mnist_cnn_nofuse") == \
        r / "sizes/rp2040_mnist_cnn_nofuse.size"


def test_default_timeout():
    assert measure.default_timeout(10, 5) == 600           # floor
    assert measure.default_timeout(1000, 5) == 10000        # n * runs * 2 s
    assert measure.testset_n("mnist_cnn") == 1000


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
    for n in ("cmake", "TFLM_KERNELS=reference", "buildref-mnist_cnn", "picotool load"):
        assert n in p.stdout, (n, p.stdout)
    assert sorted((ROOT / "results").rglob("*")) == before


def test_dry_run_esp32s3(capsys):
    assert measure.main(["--dry-run", "--board", "esp32s3", "--runtime", "mcugrad",
                         "--model", "mnist_cnn", "--port", "/dev/cu.usbserial-1"]) == 0
    out = capsys.readouterr().out
    for n in ("idf.py", "set-target esp32s3", "build-mnist_cnn", "-p /dev/cu.usbserial-1 flash",
              "xtensa-esp32s3-elf-size", "RTS reset"):
        assert n in out, (n, out)


def test_missing_model_is_one_line_error(capsys):
    assert measure.main(["--board", "rp2040", "--runtime", "mcugrad", "--model", "nope",
                         "--skip-build", "--skip-flash"]) == 1
    err = capsys.readouterr().err
    assert "nope" in err and err.count("\n") == 1
