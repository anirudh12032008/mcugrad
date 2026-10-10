#!/usr/bin/env python3
"""Build, flash and capture one on-device benchmark run, then hand the log to collect_static.

    python3 bench/measure.py --board {rp2040,esp32s3} --runtime {mcugrad,tflm,tflm_ref,onnx2c} \
        --model mnist_cnn [--port /dev/cu.X] [--skip-build] [--skip-flash] [--timeout SEC] \
        [--runs N] [--dry-run]

Steps (docs/DEVICE_RUNBOOK.md has the same commands by hand): build -> `size -A` -> flash ->
serial capture until MCUGRAD_DONE -> atomic log write (only on success) -> bench/collect_static.py.
This script never writes a number into results/device.csv: the log file is the only evidence and
collect_static.py is the only reader. Environment defaults are the Makefile header's
(ARM_TOOLCHAIN, PICO_SDK_PATH, PICO_TFLMICRO_PATH, PICOTOOL_DIR) plus IDF_PATH.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import glob
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "firmware"))
import collect_static  # noqa: E402  (repo-local, stdlib only)
import parse_uart  # noqa: E402

RESULTS = ROOT / "results"
BOARDS = ("rp2040", "esp32s3")
RUNTIMES = ("mcugrad", "tflm", "tflm_ref", "onnx2c")
BAUD = 115200
DEFAULT_RUNS = 5                      # BENCH_RUNS in firmware/common/bench_main.c
SEC_PER_IMAGE = 2                     # assumed upper bound for the capture timeout
PORT_GLOBS = ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.SLAB*",
              "/dev/ttyACM*", "/dev/ttyUSB*")
BINARY = {"mcugrad": "mcugrad_bench", "tflm": "mcugrad_tflm_bench",
          "tflm_ref": "mcugrad_tflm_bench", "onnx2c": "mcugrad_onnx2c_bench"}


class MeasureError(RuntimeError):
    """A failed step; main() prints it as one line."""


# --- configuration and paths -------------------------------------------------------------------
def cfg() -> dict[str, str]:
    e, home = os.environ, str(Path.home())
    tflm = e.get("PICO_TFLMICRO_PATH") or (
        f"{home}/pico-tflmicro" if Path(f"{home}/pico-tflmicro").is_dir()
        else f"{e.get('TMPDIR') or '/tmp'}/pico-tflmicro")
    return {
        "ARM_TOOLCHAIN": e.get("ARM_TOOLCHAIN") or
        f"{home}/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi",
        "PICO_SDK_PATH": e.get("PICO_SDK_PATH") or f"{home}/pico-sdk",
        "PICO_TFLMICRO_PATH": tflm,
        "PICOTOOL_DIR": e.get("PICOTOOL_DIR") or
        "/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool",
        "IDF_PATH": e.get("IDF_PATH") or f"{home}/esp/esp-idf",
    }


def tool_env(board: str) -> dict[str, str]:
    c, env = cfg(), dict(os.environ)
    if board == "rp2040":      # NOT Homebrew's arm-none-eabi-gcc: no newlib, cannot link
        env["PATH"] = f"{c['ARM_TOOLCHAIN']}/bin:{env.get('PATH', '')}"
        env["PICO_SDK_PATH"] = c["PICO_SDK_PATH"]
    else:
        env["IDF_PATH"] = c["IDF_PATH"]
        if Path("/etc/ssl/cert.pem").exists():
            env.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")
    return env


def project_dir(board: str, runtime: str) -> Path:
    base = ROOT / "firmware"
    return base / board if runtime == "mcugrad" else base / runtime.removesuffix("_ref") / board


def build_dir(board: str, runtime: str, model: str) -> Path:
    prefix = "buildref" if runtime == "tflm_ref" else "build"
    return project_dir(board, runtime) / f"{prefix}-{model}"


def elf_path(board: str, runtime: str, model: str) -> Path:
    return build_dir(board, runtime, model) / f"{BINARY[runtime]}.elf"


def _sub(runtime: str) -> str:
    return "" if runtime == "mcugrad" else runtime


def log_path(board: str, runtime: str, model: str, results: Path = RESULTS) -> Path:
    return results / "logs" / "device" / _sub(runtime) / f"{board}_{model}.log"


def size_path(board: str, runtime: str, model: str, results: Path = RESULTS) -> Path:
    return results / "sizes" / _sub(runtime) / f"{board}_{model}.size"


def model_source(runtime: str, model: str) -> Path:
    fw = ROOT / "firmware"
    return {"mcugrad": fw / "generated" / model, "onnx2c": fw / "onnx2c" / "models" / model,
            "tflm": fw / "tflm" / "models" / f"{model}.tflite",
            "tflm_ref": fw / "tflm" / "models" / f"{model}.tflite"}[runtime]


def check_model(runtime: str, model: str) -> None:
    if not model_source(runtime, model).exists():
        raise MeasureError(f"model {model!r} has no source for runtime {runtime}: "
                           f"expected {model_source(runtime, model).relative_to(ROOT)}")


def testset_n(model: str) -> int:
    """TESTSET_N of firmware/generated/<m>/testset.h (every runtime links the same test set)."""
    try:
        text = (ROOT / "firmware" / "generated" / model / "testset.h").read_text()
        return int(text.split("#define TESTSET_N", 1)[1].split()[0])
    except (OSError, IndexError, ValueError):
        return 1000


def default_timeout(n_images: int, runs: int) -> float:
    return max(600, n_images * runs * SEC_PER_IMAGE)


# --- command construction (pure; nothing here executes) ----------------------------------------
def _model_define(runtime: str, model: str) -> str:
    if runtime == "mcugrad":
        return f"-DMCUGRAD_MODEL_DIR={ROOT / 'firmware' / 'generated' / model}"
    return f"-DMCUGRAD_{'ONNX2C' if runtime == 'onnx2c' else 'TFLM'}_MODEL={model}"


def _idf(board_argv: list[str]) -> list[str]:
    """Run an idf.py command line inside the ESP-IDF environment."""
    return ["bash", "-c", '. "$IDF_PATH/export.sh" >/dev/null && ' + shlex.join(board_argv)]


def _idf_base(runtime: str, model: str, board: str = "esp32s3") -> list[str]:
    bdir = build_dir(board, runtime, model)
    return ["idf.py", "-C", str(project_dir(board, runtime)), "-B", str(bdir),
            f"-DSDKCONFIG={bdir}/sdkconfig"]


def build_cmds(board: str, runtime: str, model: str, runs: int | None = None) -> list[list[str]]:
    bdir, proj = build_dir(board, runtime, model), project_dir(board, runtime)
    if board == "esp32s3":
        argv = _idf_base(runtime, model) + [_model_define(runtime, model)]
        if runtime == "tflm_ref":
            argv.append("-DTFLM_KERNELS=reference")
        if runs:
            argv.append(f"-DMCUGRAD_EXTRA_DEFS=BENCH_RUNS={runs}")
        # set-target = fullclean: a stale build dir is a documented risk (DEVICE_RUNBOOK section 6)
        return [_idf(argv + ["set-target", "esp32s3", "build"])]
    c = cfg()
    conf = ["cmake", "-S", str(proj), "-B", str(bdir), _model_define(runtime, model),
            f"-Dpicotool_DIR={c['PICOTOOL_DIR']}"]
    if runtime in ("tflm", "tflm_ref"):
        conf.append(f"-DPICO_TFLMICRO_PATH={c['PICO_TFLMICRO_PATH']}")
    if runtime == "tflm_ref":
        conf.append("-DTFLM_KERNELS=reference")
    if runtime == "onnx2c":
        conf.append(f"-DPICO_SDK_PATH={c['PICO_SDK_PATH']}")
    if runs:
        conf += [f"-DCMAKE_C_FLAGS=-DBENCH_RUNS={runs}", f"-DCMAKE_CXX_FLAGS=-DBENCH_RUNS={runs}"]
    return [conf, ["cmake", "--build", str(bdir), "-j"]]


def size_cmds(board: str, runtime: str, model: str) -> list[list[str]]:
    # relative to ROOT (run_cmd's cwd), like the committed .size files' first line
    elf = os.path.relpath(elf_path(board, runtime, model), ROOT)
    if board == "rp2040":
        return [["arm-none-eabi-size", "-A", elf]]
    return [_idf(["xtensa-esp32s3-elf-size", "-A", elf])]


def flash_cmds(board: str, runtime: str, model: str, port: str | None) -> list[list[str]]:
    if board == "rp2040":
        uf2 = build_dir(board, runtime, model) / f"{BINARY[runtime]}.uf2"
        return [["picotool", "load", "-f", str(uf2)], ["picotool", "reboot"]]
    return [_idf(_idf_base(runtime, model) + ["-p", port or "<PORT>", "flash"])]


def compiler_version_cmd(board: str) -> list[str]:
    return (["arm-none-eabi-gcc", "--version"] if board == "rp2040"
            else _idf(["xtensa-esp32s3-elf-gcc", "--version"]))


# --- subprocess helpers ------------------------------------------------------------------------
def run_cmd(argv: list[str], board: str, capture: bool = False) -> str:
    print(f"$ {shlex.join(argv)}", flush=True)
    try:
        p = subprocess.run(argv, env=tool_env(board), cwd=ROOT, text=True,
                           stdout=subprocess.PIPE if capture else None)
    except FileNotFoundError as e:
        raise MeasureError(f"{argv[0]}: not found on PATH ({e})") from e
    if p.returncode:
        raise MeasureError(f"command failed (exit {p.returncode}): {shlex.join(argv)}")
    return p.stdout or ""


@functools.cache
def git_state() -> tuple[str, bool]:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout
    sha = git("rev-parse", "HEAD").strip() or "unknown"
    return sha, bool(git("status", "--porcelain").strip())


def compiler_version(board: str) -> str:
    try:
        p = subprocess.run(compiler_version_cmd(board), env=tool_env(board), capture_output=True,
                           text=True, timeout=60)
        return (p.stdout.splitlines() or ["unknown"])[0]
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode())
    os.replace(tmp, path)


def write_size(board: str, runtime: str, model: str, results: Path) -> None:
    text = run_cmd(size_cmds(board, runtime, model)[0], board, capture=True)
    dest = size_path(board, runtime, model, results)
    try:
        new = collect_static.parse_size(text)
        # keep the committed file when only path-dependent .debug_* sections changed
        if dest.exists() and collect_static.parse_size(dest.read_text()) == new:
            print(f"size: {dest.relative_to(results.parent)} unchanged (allocated sections equal)")
            return
    except ValueError as e:
        raise MeasureError(f"{dest.name}: {e}") from e
    atomic_write(dest, text)
    print(f"size: wrote {dest} {new}")


# --- serial ------------------------------------------------------------------------------------
def discover_port(port: str | None, wait_s: float, *, patterns: Sequence[str] = PORT_GLOBS,
                  exists: Callable[[str], bool] = os.path.exists,
                  sleep: Callable[[float], None] = time.sleep) -> str:
    """The one serial device to use; polls up to `wait_s` for it to (re)appear."""
    deadline = time.monotonic() + wait_s
    while True:
        found = sorted({p for pat in patterns for p in glob.glob(pat)})
        if port and exists(port):
            return port
        if not port and len(found) == 1:
            return found[0]
        if time.monotonic() >= deadline:
            break
        sleep(0.25)
    if port:
        raise MeasureError(f"port {port} does not exist (candidates: {found or 'none'})")
    if found:
        raise MeasureError(f"{len(found)} candidates: {', '.join(found)}; pass --port")
    raise MeasureError(f"no serial port found (looked for {' '.join(patterns)}); "
                       "plug the board in or pass --port")


def open_serial(*, port: str | None, board: str, wait_s: float) -> Any:
    try:
        import serial
    except ImportError as e:
        raise MeasureError("pyserial is missing: python3 -m pip install pyserial") from e
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = discover_port(port, wait_s), BAUD, 0.5
    if board == "esp32s3":      # keep EN/GPIO0 released on open; pulse_reset() resets on purpose
        ser.dtr = ser.rts = False
    # RP2040 USB CDC only transmits while DTR is asserted, which is pyserial's default on open
    ser.open()
    return ser


def pulse_reset(ser: Any) -> None:
    """Hard reset via RTS->EN so the MCUGRAD_BEGIN header is printed after we are listening."""
    ser.dtr, ser.rts = False, True
    time.sleep(0.1)
    ser.rts = False


def capture(ser: Any, timeout: float, echo: Callable[[str], object] | None = None,
            on_open: Callable[[Any], None] | None = None) -> str:
    """Read lines from `ser` (anything with readline() -> bytes) until MCUGRAD_DONE."""
    echo = echo or sys.stdout.write
    if on_open:
        on_open(ser)
    deadline, lines, pending = time.monotonic() + timeout, [], b""
    while time.monotonic() < deadline:
        chunk = ser.readline()
        if not chunk:
            time.sleep(0.01)
            continue
        pending += chunk
        if not pending.endswith(b"\n"):
            continue                       # partial line (read timeout mid-line)
        line, pending = pending.decode(errors="replace"), b""
        lines.append(line)
        echo(line)
        if "MCUGRAD_ERROR" in line:
            raise MeasureError(f"firmware reported: {line.strip()}")
        if "MCUGRAD_WARN" in line and "stack overflowed" in line:
            raise MeasureError(f"invalid run: {line.strip()}")
        if "MCUGRAD_DONE" in line:
            text = "".join(lines)
            if "MCUGRAD_BEGIN" not in text:
                raise MeasureError("log has no MCUGRAD_BEGIN: the port was opened after boot "
                                   "(header lost); reset the board and retry")
            return text
    last = lines[-1].strip() if lines else "<nothing>"
    raise MeasureError(f"timed out after {timeout:g}s waiting for MCUGRAD_DONE "
                       f"({len(lines)} lines read, last: {last})")


# --- the whole pipeline ------------------------------------------------------------------------
def run_collect(results: Path, extra: Sequence[str] = ()) -> list[str]:
    cmd = [sys.executable, str(ROOT / "bench" / "collect_static.py")]
    if results != RESULTS:
        cmd += ["--results", str(results)]
    cmd += list(extra)
    print(f"$ {shlex.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise MeasureError(f"collect_static.py failed: {p.stderr.strip() or p.stdout.strip()}")
    return [ln for ln in (results / "device.csv").read_text().splitlines() if ln]


def run(board: str, runtime: str, model: str, *, results: Path = RESULTS, port: str | None = None,
        skip_build: bool = False, skip_flash: bool = False, timeout: float | None = None,
        runs: int | None = None, opener: Callable[..., Any] = open_serial,
        collect_extra: Sequence[str] = (), toolchain_version: str | None = None
        ) -> list[dict[str, str]]:
    check_model(runtime, model)
    sha, dirty = git_state()
    t0 = time.monotonic()
    if not skip_build:
        for argv in build_cmds(board, runtime, model, runs):
            run_cmd(argv, board)
        write_size(board, runtime, model, results)
    flashed = not skip_flash
    if flashed:
        if board == "esp32s3":
            port = discover_port(port, 0)       # idf.py needs -p before flashing
        elif not (build_dir(board, runtime, model) / f"{BINARY[runtime]}.uf2").exists():
            raise MeasureError("no .uf2 to flash: run without --skip-build")
        try:
            for argv in flash_cmds(board, runtime, model, port):
                run_cmd(argv, board)
        except MeasureError as e:
            if board == "rp2040":
                raise MeasureError(f"{e}\nfallback: hold BOOTSEL, plug in, copy the .uf2 to "
                                   "/Volumes/RPI-RP2, then rerun with --skip-build "
                                   "--skip-flash") from e
            raise
        if board == "rp2040":
            time.sleep(1.0)        # let the old CDC port vanish before polling for the new one
    wait = (30.0 if flashed else 5.0) if board == "rp2040" else 0.0
    timeout = timeout or default_timeout(testset_n(model), runs or DEFAULT_RUNS)
    print(f"capture: {BAUD} baud, port {port or 'auto'}, timeout {timeout:g}s", flush=True)
    ser = opener(port=port, board=board, wait_s=wait)
    t_cap = time.monotonic()
    try:
        text = capture(ser, timeout, on_open=pulse_reset if board == "esp32s3" else None)
    finally:
        getattr(ser, "close", lambda: None)()
    log = log_path(board, runtime, model, results)
    atomic_write(log, text)
    atomic_write(Path(f"{log}.meta.json"), json.dumps({
        "git_sha": sha, "git_dirty": dirty,
        "utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": " ".join(os.uname()), "port": getattr(ser, "port", None) or port or "unknown",
        "board": board, "runtime": runtime, "model": model,
        "build_dir": os.path.relpath(build_dir(board, runtime, model), ROOT),
        "toolchain_version": toolchain_version or compiler_version(board),
        "bench_runs": int(parse_uart.parse(text).get("runs") or runs or DEFAULT_RUNS),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "capture_s": round(time.monotonic() - t_cap, 1),
    }, indent=2) + "\n")
    print(f"log: wrote {log}")
    lines = run_collect(results, collect_extra)
    cols = lines[0].split(",")
    rows = [dict(zip(cols, ln.split(","), strict=True)) for ln in lines[1:]]
    mine = [r for r in rows if r["board"] == board and r["model"] == model]
    print(f"--- {results / 'device.csv'}: board={board} model={model} ---")
    print("\n".join([lines[0]] + [",".join(r[c] for c in cols) for r in mine]))
    return mine


def dry_run(board: str, runtime: str, model: str, *, port: str | None, skip_build: bool,
            skip_flash: bool, timeout: float | None, runs: int | None) -> None:
    def show(step: str, cmds: list[list[str]]) -> None:
        print(f"# {step}")
        for argv in cmds:
            print(shlex.join(argv))
    print(f"# dry run: {board} / {runtime} / {model}; nothing is executed or written")
    if not skip_build:
        show("build", build_cmds(board, runtime, model, runs))
        show(f"size -> {size_path(board, runtime, model)}", size_cmds(board, runtime, model))
    if not skip_flash:
        show("flash", flash_cmds(board, runtime, model, port))
    t = timeout or default_timeout(testset_n(model), runs or DEFAULT_RUNS)
    print(f"# capture: port {port or 'auto-discovered'}, {BAUD} baud, timeout {t:g}s"
          + (", RTS reset pulse after open" if board == "esp32s3" else ""))
    print(f"# log -> {log_path(board, runtime, model)} (+ .meta.json), "
          "written only on MCUGRAD_DONE")
    show("collect", [["python3", "bench/collect_static.py"]])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", choices=BOARDS, required=True)
    ap.add_argument("--runtime", choices=RUNTIMES, required=True)
    ap.add_argument("--model", required=True, help="e.g. mnist_cnn, cifar_mobilenet")
    ap.add_argument("--port", help="serial device (default: the single /dev/cu.* candidate)")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-flash", action="store_true")
    ap.add_argument("--timeout", type=float,
                    help="capture seconds (default: n_images*runs*2, min 600)")
    ap.add_argument("--runs", type=int, help="BENCH_RUNS build flag (default: firmware's 5)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, touch nothing")
    a = ap.parse_args(argv)
    try:
        if a.dry_run:
            check_model(a.runtime, a.model)
            dry_run(a.board, a.runtime, a.model, port=a.port, skip_build=a.skip_build,
                    skip_flash=a.skip_flash, timeout=a.timeout, runs=a.runs)
        else:
            run(a.board, a.runtime, a.model, port=a.port, skip_build=a.skip_build,
                skip_flash=a.skip_flash, timeout=a.timeout, runs=a.runs)
    except MeasureError as e:
        print(f"measure: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
