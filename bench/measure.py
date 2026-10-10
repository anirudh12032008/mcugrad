#!/usr/bin/env python3
"""Build, flash and capture one on-device benchmark run, then hand the log to collect_static.

    python3 bench/measure.py --board {rp2040,esp32s3} --runtime {mcugrad,tflm,tflm_ref,onnx2c} \
        --model mnist_cnn [--port /dev/cu.X] [--skip-build] [--skip-flash] [--timeout SEC] \
        [--runs N] [--tight-arena] [--dry-run] [--allow-dirty] [--allow-unpinned] [--force] \
        [--force-stale] [--sizes-only]

Steps (docs/DEVICE_RUNBOOK.md has the same commands by hand): build -> `size -A` (staged in memory)
-> flash -> serial capture until MCUGRAD_DONE -> validate the log against the request (board, model,
quant, runtime flavour, harness_version=2, runs, n_images, clock) -> write size + log + meta
together (only on success) -> bench/collect_static.py. A failed capture goes to
results/logs/device/failed/ and nowhere collect_static reads. This script never writes a number into
results/device.csv: the log file is the only evidence and collect_static.py is the only reader.
Environment defaults are the Makefile header's (ARM_TOOLCHAIN, PICO_SDK_PATH, PICO_TFLMICRO_PATH,
PICOTOOL_DIR) plus IDF_PATH.

--sizes-only: build the same image (same BENCH_RUNS and flags), run `size -A`, write only the
results/sizes/ .size file, then collect_static. No port discovery, flash or capture, no log, no
meta.json: it needs no board. Combine with neither --tight-arena nor --skip-build. Tool processes
inherit os.environ, so IDF_COMPONENT_CACHE_PATH and SSL_CERT_FILE pass through to idf.py.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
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
TFLM_RUNTIMES = ("tflm", "tflm_ref")
BAUD = 115200
DEFAULT_RUNS = 5                      # BENCH_RUNS in firmware/common/bench_main.c; always passed
HARNESS_VERSION = "2"
CLOCK_HZ = {"rp2040": 125_000_000, "esp32s3": 240_000_000}
SETTLE_S = 1.0                        # let the old CDC port vanish after a reboot
MIN_TIMEOUT_S = 600.0
NO_ESTIMATE_TIMEOUT_S = 3 * 3600.0    # runtimes with no emulated instruction count (DESIGN 3.4)
PICO_TFLMICRO_PIN = "dfea53b"
ARENA_ALIGN = 16
PORT_GLOBS = ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.wchusbserial*", "/dev/cu.SLAB*",
              "/dev/ttyACM*", "/dev/ttyUSB*")
BINARY = {"mcugrad": "mcugrad_bench", "tflm": "mcugrad_tflm_bench",
          "tflm_ref": "mcugrad_tflm_bench", "onnx2c": "mcugrad_onnx2c_bench"}
# lines that make a log "not a device log" or a crashed one (DESIGN 2.2 / 6.3)
BAD_MARKERS = ("MCUGRAD_ARGMAX", "EMU_CALIB_CCOUNT", "Guru Meditation", "MCUGRAD_ERROR",
               "MCUGRAD_WARN")
ISA = {"rp2040": "armv6m", "esp32s3": "xtensa-lx7"}
EMU_KEY = {"mcugrad": ("mcugrad", "mcugrad"), "tflm_ref": ("tflm", "tflm-reference")}
HOST_LOG = {"mcugrad": "mcugrad_host", "tflm": "tflm_host", "tflm_ref": "tflm_host",
            "onnx2c": "onnx2c_host"}


class MeasureError(RuntimeError):
    """A failed step; main() prints it as one line. `partial` is the captured text, if any."""

    def __init__(self, msg: str, partial: str | None = None):
        super().__init__(msg)
        self.partial = partial


# --- configuration and paths -------------------------------------------------------------------
def cfg() -> dict[str, str]:
    e, home = os.environ, str(Path.home())
    return {
        "ARM_TOOLCHAIN": e.get("ARM_TOOLCHAIN") or
        f"{home}/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi",
        "PICO_SDK_PATH": e.get("PICO_SDK_PATH") or f"{home}/pico-sdk",
        # project-local checkout first (docs/ENVIRONMENT.md), then the documented $HOME one
        "PICO_TFLMICRO_PATH": e.get("PICO_TFLMICRO_PATH") or (
            str(ROOT / ".deps" / "pico-tflmicro") if (ROOT / ".deps" / "pico-tflmicro").is_dir()
            else f"{home}/pico-tflmicro"),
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


def log_path(board: str, runtime: str, model: str, results: Path = RESULTS, *,
             loose: bool = False) -> Path:
    """The evidence log. `loose` is --tight-arena pass 1: a path collect_static never reads."""
    return results / "logs" / "device" / _sub(runtime) / ("loose" if loose else "") / \
        f"{board}_{model}.log"


def size_path(board: str, runtime: str, model: str, results: Path = RESULTS) -> Path:
    return results / "sizes" / _sub(runtime) / f"{board}_{model}.size"


def failed_log_path(board: str, runtime: str, model: str, results: Path = RESULTS) -> Path:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return results / "logs" / "device" / "failed" / f"{ts}_{board}_{runtime}_{model}.log"


def model_source(runtime: str, model: str) -> Path:
    fw = ROOT / "firmware"
    return {"mcugrad": fw / "generated" / model, "onnx2c": fw / "onnx2c" / "models" / model,
            "tflm": fw / "tflm" / "models" / f"{model}.tflite",
            "tflm_ref": fw / "tflm" / "models" / f"{model}.tflite"}[runtime]


def check_model(runtime: str, model: str) -> None:
    if not model_source(runtime, model).exists():
        raise MeasureError(f"model {model!r} has no source for runtime {runtime}: "
                           f"expected {model_source(runtime, model).relative_to(ROOT)}")


def _model_header(runtime: str, model: str) -> Path:
    fw = ROOT / "firmware"
    return {"mcugrad": fw / "generated" / model / "model.h",
            "onnx2c": fw / "onnx2c" / "models" / model / "model.h",
            "tflm": fw / "tflm" / "models" / f"{model}_model.h",
            "tflm_ref": fw / "tflm" / "models" / f"{model}_model.h"}[runtime]


def expected_quant(runtime: str, model: str) -> str:
    """MODEL_QUANT of the header the image is built from (what the board prints as quant=)."""
    hdr = _model_header(runtime, model)
    try:
        m = re.search(r'#define\s+MODEL_QUANT\s+"([^"]+)"', hdr.read_text())
    except OSError as e:
        raise MeasureError(f"cannot read {hdr.relative_to(ROOT)}: {e.strerror}") from e
    if not m:
        raise MeasureError(f"no MODEL_QUANT in {hdr.relative_to(ROOT)}")
    return m.group(1)


def testset_n(model: str) -> int:
    """TESTSET_N of firmware/generated/<m>/testset.h (every runtime links the same test set)."""
    hdr = ROOT / "firmware" / "generated" / model / "testset.h"
    try:
        return int(hdr.read_text().split("#define TESTSET_N", 1)[1].split()[0])
    except (OSError, IndexError, ValueError) as e:
        raise MeasureError(f"cannot read TESTSET_N from {hdr.relative_to(ROOT)}: "
                           "run bench/bench_codegen.py") from e


def _csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def default_timeout(board: str, runtime: str, model: str, runs: int, n_images: int,
                    results: Path = RESULTS) -> float:
    """3 x the IPC<=1 floor from results/emulated.csv (DESIGN 3.4), at least 600 s; 3 h when the
    (board, runtime, model) has no emulated instruction count (tflm optimized, onnx2c)."""
    key = EMU_KEY.get(runtime)
    for r in _csv_rows(results / "emulated.csv") if key else []:
        if (r["isa"], r["runtime"], r["kernels"], r["model"]) == (ISA[board], *key, model):
            floor_s = int(r["instr_median"]) * runs * n_images / CLOCK_HZ[board]
            return max(MIN_TIMEOUT_S, floor_s * 3)
    return NO_ESTIMATE_TIMEOUT_S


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


def build_cmds(board: str, runtime: str, model: str, runs: int = DEFAULT_RUNS,
               arena: int | str | None = None) -> list[list[str]]:
    """BENCH_RUNS is always passed explicitly (never via CMAKE_C_FLAGS); `arena` is the
    --tight-arena pass-2 TFLM arena size in bytes."""
    bdir, proj = build_dir(board, runtime, model), project_dir(board, runtime)
    if board == "esp32s3":
        defs = f"BENCH_RUNS={runs}" + (f";TFLM_ARENA_BYTES={arena}" if arena else "")
        argv = _idf_base(runtime, model) + [_model_define(runtime, model),
                                            f"-DMCUGRAD_EXTRA_DEFS={defs}"]
        if runtime == "tflm_ref":
            argv.append("-DTFLM_KERNELS=reference")
        # set-target = fullclean: a stale build dir is a documented risk (DEVICE_RUNBOOK section 6)
        return [_idf(argv + ["set-target", "esp32s3", "build"])]
    c = cfg()
    conf = ["cmake", "-S", str(proj), "-B", str(bdir), _model_define(runtime, model),
            f"-Dpicotool_DIR={c['PICOTOOL_DIR']}", f"-DBENCH_RUNS={runs}",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]
    if runtime in TFLM_RUNTIMES:
        conf.append(f"-DPICO_TFLMICRO_PATH={c['PICO_TFLMICRO_PATH']}")
        if arena:
            conf.append(f"-DMCUGRAD_TFLM_ARENA_BYTES={arena}")
    if runtime == "tflm_ref":
        conf.append("-DTFLM_KERNELS=reference")
    if runtime == "onnx2c":
        conf.append(f"-DPICO_SDK_PATH={c['PICO_SDK_PATH']}")
    return [conf, ["cmake", "--build", str(bdir), "-j"]]


def size_cmds(board: str, runtime: str, model: str) -> list[list[str]]:
    # relative to ROOT (run_cmd's cwd), like the committed .size files' first line
    elf = os.path.relpath(elf_path(board, runtime, model), ROOT)
    if board == "rp2040":
        return [["arm-none-eabi-size", "-A", elf]]
    return [_idf(["xtensa-esp32s3-elf-size", "-A", elf])]


def flash_cmds(board: str, runtime: str, model: str, port: str | None) -> list[list[str]]:
    if board == "rp2040":      # -x: reboot into the app in the same command
        uf2 = build_dir(board, runtime, model) / f"{BINARY[runtime]}.uf2"
        return [["picotool", "load", "-f", "-x", str(uf2)]]
    return [_idf(_idf_base(runtime, model) + ["-p", port or "<PORT>", "flash"])]


def reboot_cmd() -> list[str]:
    """Reboot the Pico right before the port is opened so the MCUGRAD_BEGIN header is not lost."""
    return ["picotool", "reboot", "-f"]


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


def git_state() -> tuple[str, list[str]]:
    """(HEAD sha or 'unknown' without a repo, `git status --porcelain` lines of the code trees)."""
    def git(*a: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    if head.returncode:
        return "unknown", []
    st = git("status", "--porcelain", "--", "mcugrad", "firmware", "bench").stdout
    return head.stdout.strip(), [ln for ln in st.splitlines() if ln.strip()]


def tflmicro_rev(path: str) -> str:
    p = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def check_pins(board: str, runtime: str, allow_unpinned: bool) -> str | None:
    """RP2040 TFLM builds must come from the pinned pico-tflmicro; returns its HEAD."""
    if board != "rp2040" or runtime not in TFLM_RUNTIMES:
        return None
    path = cfg()["PICO_TFLMICRO_PATH"]
    rev = tflmicro_rev(path)
    if not rev.startswith(PICO_TFLMICRO_PIN) and not allow_unpinned:
        raise MeasureError(f"{path} is at {rev or 'no git checkout'}, the evidence build is pinned "
                           f"to {PICO_TFLMICRO_PIN} (results/MILESTONE_8.md); check it out or "
                           "pass --allow-unpinned (recorded in meta)")
    return rev


def _first_line(argv: list[str], board: str) -> str:
    try:
        p = subprocess.run(argv, env=tool_env(board), capture_output=True, text=True, timeout=60)
        return ((p.stdout or p.stderr).splitlines() or ["unknown"])[0].strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def tool_versions(board: str) -> dict[str, str]:
    """Versions of the tools that produced the evidence (best effort, 'unknown' on failure)."""
    try:
        import serial
        pyserial = str(serial.__version__)
    except (ImportError, AttributeError):
        pyserial = "unknown"
    return {"cmake": _first_line(["cmake", "--version"], board),
            "idf_py": _first_line(_idf(["idf.py", "--version"]), board) if board == "esp32s3"
            else "n/a",
            "picotool": _first_line(["picotool", "version"], board) if board == "rp2040"
            else "n/a", "pyserial": pyserial}


def compiler_version(board: str, cache: dict[str, str] | None = None) -> str:
    cc = (cache or {}).get("CMAKE_C_COMPILER")
    return _first_line([cc, "--version"] if cc else compiler_version_cmd(board), board)


def read_cache(path: Path) -> dict[str, str]:
    """CMakeCache.txt -> {name: value} (the :TYPE suffix dropped)."""
    out: dict[str, str] = {}
    try:
        for ln in path.read_text(errors="replace").splitlines():
            m = re.match(r"^([A-Za-z0-9_.+-]+)(?::[A-Z]+)?=(.*)$", ln)
            if m and not ln.startswith(("//", "#")):
                out[m.group(1)] = m.group(2)
    except OSError:
        pass
    return out


def cache_value(cache: dict[str, str], board: str, var: str) -> str | None:
    if var == "BENCH_RUNS" and board == "esp32s3":      # lives inside MCUGRAD_EXTRA_DEFS
        m = re.search(r"(?:^|;)BENCH_RUNS=(\d+)", cache.get("MCUGRAD_EXTRA_DEFS", ""))
        return m.group(1) if m else None
    return cache.get(var)


def expected_cache(board: str, runtime: str, model: str, runs: int) -> dict[str, str]:
    """The CMake cache entries a build for this request must have."""
    want = {"BENCH_RUNS": str(runs)}
    if runtime == "mcugrad":
        want["MCUGRAD_MODEL_DIR"] = str(ROOT / "firmware" / "generated" / model)
    elif runtime == "onnx2c":
        want["MCUGRAD_ONNX2C_MODEL"] = model
    else:
        want["MCUGRAD_TFLM_MODEL"] = model
        want["TFLM_KERNELS"] = "reference" if runtime == "tflm_ref" else "optimized"
    return want


def input_files(runtime: str, model: str) -> list[Path]:
    """Every source file an image of this (runtime, model) is built from."""
    fw = ROOT / "firmware"
    gen = fw / "generated" / model
    if runtime == "mcugrad":
        fs = [gen / "model.c", gen / "testset.c", gen / "model.h"]
    elif runtime == "onnx2c":
        fs = [*sorted(p for p in (fw / "onnx2c" / "models" / model).rglob("*") if p.is_file()),
              gen / "testset.c"]
    else:
        tm = fw / "tflm" / "models"
        fs = [tm / f"{model}.tflite", tm / f"{model}_model.c", tm / f"{model}_model.h",
              gen / "testset.c"]
    return [f for f in fs if f.exists()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs_sha256(runtime: str, model: str) -> dict[str, str]:
    return {f.name: _sha256(f) for f in input_files(runtime, model)}


def stale_problems(elf: Path, cache: Path, inputs: list[Path], expect: dict[str, str],
                   board: str) -> list[str]:
    """Why an existing build cannot stand in for a build of the request (--skip-build)."""
    probs: list[str] = []
    if not elf.exists():
        probs.append(f"no ELF at {os.path.relpath(elf, ROOT)}")
    else:
        t = elf.stat().st_mtime
        probs += [f"{f.name} is newer than the ELF" for f in inputs if f.stat().st_mtime > t]
    if not cache.exists():
        probs.append(f"no {os.path.relpath(cache, ROOT)} to verify the build flags against")
    else:
        have = read_cache(cache)
        for var, want in expect.items():
            got = cache_value(have, board, var)
            if got != want:
                probs.append(f"{var}: build has {got!r}, request needs {want!r}")
    return probs


def opt_flags(bdir: Path, model: str) -> dict[str, list[str]]:
    """-O level and NDEBUG of model.c, testset.c and one TFLM kernel TU, from compile_commands."""
    try:
        entries = json.loads((bdir / "compile_commands.json").read_text())
    except (OSError, ValueError):
        return {}
    out: dict[str, list[str]] = {}
    for e in entries:
        f = e.get("file", "")
        name = Path(f).name
        key = ("model.c" if name in ("model.c", f"{model}_model.c") else
               "testset.c" if name == "testset.c" else
               "tflm_kernel" if name == "conv.cc" and "/kernels/" in f else None)
        if key and key not in out:
            argv = e.get("arguments") or shlex.split(e.get("command", ""))
            out[key] = [a for a in argv if a.startswith("-O") or a == "-DNDEBUG"]
    return out


def atomic_write_all(items: Sequence[tuple[Path, str]]) -> None:
    """Stage every file as .tmp, then rename them one after the other."""
    staged = []
    for path, text in items:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(text.encode())
        staged.append((tmp, path))
    for tmp, path in staged:
        os.replace(tmp, path)


def stage_size(board: str, runtime: str, model: str, results: Path,
               runner: Callable[..., str], written: str = "with the log"
               ) -> tuple[Path, str | None]:
    """`size -A` of the fresh ELF, parsed now, written later with the log (None = keep the file)."""
    text = runner(size_cmds(board, runtime, model)[0], board, capture=True)
    dest = size_path(board, runtime, model, results)
    try:
        new = collect_static.parse_size(text)
        # keep the committed file when only path-dependent .debug_* sections changed
        if dest.exists() and collect_static.parse_size(dest.read_text()) == new:
            print(f"size: {dest.relative_to(results.parent)} unchanged (allocated sections equal)")
            return dest, None
    except ValueError as e:
        raise MeasureError(f"{dest.name}: {e}") from e
    print(f"size: {dest.name} {new} (written {written})")
    return dest, text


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


def port_hint(board: str, port: str) -> str:
    """ESP32-S3 devkits have two USB connectors; usbmodem is the native USB-JTAG one."""
    if board == "esp32s3" and "usbmodem" in port:
        return (f"{port} looks like the native USB-JTAG port; the benchmark prints on the UART "
                "connector (cu.usbserial*/cu.wchusbserial*/cu.SLAB*): plug that one in and pass "
                "--port if nothing arrives")
    return ""


def open_serial(*, port: str | None, board: str, wait_s: float) -> Any:
    try:
        import serial
    except ImportError as e:
        raise MeasureError("pyserial is missing: python3 -m pip install pyserial") from e
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = discover_port(port, wait_s), BAUD, 0.5
    if hint := (port_hint(board, ser.port) if not port else ""):
        print(f"measure: note: {hint}", file=sys.stderr)
    if board == "esp32s3":      # keep EN/GPIO0 released on open; pulse_reset() resets on purpose
        ser.dtr = ser.rts = False
    # RP2040 USB CDC only transmits while DTR is asserted, which is pyserial's default on open
    try:
        ser.open()
    except OSError as e:        # serial.SerialException is an OSError
        raise MeasureError(f"cannot open {ser.port}: {e}") from e
    return ser


def pulse_reset(ser: Any) -> None:
    """Hard reset via RTS->EN so the MCUGRAD_BEGIN header is printed after we are listening."""
    ser.dtr, ser.rts = False, True
    time.sleep(0.1)
    ser.rts = False


def prepare_port(ser: Any, board: str) -> None:
    """After open: ESP32-S3 resets the chip first; both boards then drop whatever was buffered."""
    if board == "esp32s3":
        pulse_reset(ser)
    flush = getattr(ser, "reset_input_buffer", None)
    if flush:
        flush()


def bad_marker(line: str) -> str | None:
    for m in BAD_MARKERS:
        if m in line:
            return m
    return "panic" if "panic" in line.lower() else None


def capture(ser: Any, timeout: float, echo: Callable[[str], object] | None = None,
            on_open: Callable[[Any], None] | None = None) -> str:
    """Read lines from `ser` (anything with readline() -> bytes) until MCUGRAD_DONE."""
    echo = echo or sys.stdout.write
    if on_open:
        on_open(ser)
    deadline, lines, pending = time.monotonic() + timeout, [], b""
    while time.monotonic() < deadline:
        try:
            chunk = ser.readline()
        except OSError as e:               # serial.SerialException: unplugged, port stolen
            raise MeasureError(f"serial read failed: {e}", "".join(lines)) from e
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
            raise MeasureError(f"firmware reported: {line.strip()}", "".join(lines))
        if "MCUGRAD_WARN" in line and "stack overflowed" in line:
            raise MeasureError(f"invalid run: {line.strip()}", "".join(lines))
        if (m := bad_marker(line)) and m not in ("MCUGRAD_WARN",):
            raise MeasureError(f"invalid run: {m}: {line.strip()[:100]}", "".join(lines))
        if "MCUGRAD_DONE" in line:
            text = "".join(lines)
            if "MCUGRAD_BEGIN" not in text:
                raise MeasureError("log has no MCUGRAD_BEGIN: the port was opened after boot "
                                   "(header lost); reset the board and retry", text)
            return text
    last = lines[-1].strip() if lines else "<nothing>"
    raise MeasureError(f"timed out after {timeout:g}s waiting for MCUGRAD_DONE "
                       f"({len(lines)} lines read, last: {last})", "".join(lines))


# --- validation (H2) and result checks ------------------------------------------------------------
def validate_log(text: str, board: str, runtime: str, model: str, runs: int,
                 n_images: int) -> tuple[str, dict[str, str], int]:
    """The captured text must be a complete, valid run of exactly what was requested.
    Returns (text from the last MCUGRAD_BEGIN, parsed keys, number of BEGINs seen)."""
    for line in text.splitlines():
        if m := bad_marker(line):
            raise MeasureError(f"invalid run: {m}: {line.strip()[:100]}")
    begins = text.count("MCUGRAD_BEGIN")
    if not begins:
        raise MeasureError("log has no MCUGRAD_BEGIN")
    if begins > 1:                                  # a reset mid-run left an earlier header
        text = text[text.rindex("MCUGRAD_BEGIN"):]
    if "MCUGRAD_DONE" not in text:
        raise MeasureError("no MCUGRAD_DONE after the last MCUGRAD_BEGIN")
    kv = parse_uart.parse(text)
    tflm = runtime in TFLM_RUNTIMES
    if "harness_version" not in kv or (tflm and "tflm_kernels" not in kv):
        raise MeasureError("harness_version/tflm_kernels missing: rebuild with the frozen harness")
    if kv["harness_version"] != HARNESS_VERSION:
        raise MeasureError(f"harness_version={kv['harness_version']}, need {HARNESS_VERSION}: "
                           "rebuild with the frozen harness")
    need = [k for _, k in parse_uart.COLS if not (k == "cycles_median" and board == "rp2040")]
    need += ["runs", "correct", "clock_hz", "us_run_medians", "out_hash", "out_hash_runs_equal",
             "stack_infer_bytes", "clock_measured_khz", "marker_pin"]
    need += ["arena_capacity_bytes"] * tflm
    if missing := [k for k in dict.fromkeys(need) if k not in kv]:
        raise MeasureError(f"log missing keys: {', '.join(missing)}")
    if tflm:
        want_k = "reference" if runtime == "tflm_ref" else "optimized"
        if kv.get("runtime") != "tflm":
            raise MeasureError(f"runtime={kv.get('runtime')!r} in a {runtime} log, need 'tflm'")
        if kv["tflm_kernels"] != want_k:
            raise MeasureError(f"tflm_kernels={kv['tflm_kernels']} but {runtime} needs {want_k}: "
                               "wrong kernels in the flashed image")
    elif "runtime" in kv:
        raise MeasureError(f"runtime={kv['runtime']} in a {runtime} log: wrong image flashed")
    for key, want in (("board", board), ("model", model), ("quant", expected_quant(runtime, model)),
                      ("runs", str(runs)), ("n_images", str(n_images)),
                      ("clock_hz", str(CLOCK_HZ[board]))):
        if kv[key] != want:
            raise MeasureError(f"{key}={kv[key]} but {want} expected")
    return text, kv, begins


def _reference_correct(kv: dict[str, str], runtime: str, model: str, results: Path
                       ) -> tuple[int, str] | None:
    n = int(kv["n_images"])
    key = EMU_KEY.get(runtime) or (("tflm", "tflm-reference") if runtime == "tflm" else None)
    for r in _csv_rows(results / "emulated.csv") if key else []:
        if (r["runtime"], r["kernels"], r["model"]) == (*key, model) and int(r["n"]) == n:
            return int(r["correct"]), "emulated.csv"
    if runtime == "mcugrad":      # codegen.csv is over `n` images; only equal to the flash set if n == testset_n
        for r in _csv_rows(results / "codegen.csv"):
            if r["model"] == model and int(r["n"]) == int(r["testset_n"]) == n:
                return round(float(r["int8_acc"]) * n), "codegen.csv"
    return None


def result_checks(kv: dict[str, str], board: str, runtime: str, model: str,
                  results: Path = RESULTS) -> dict[str, dict[str, str]]:
    """pass|fail|warn|skip per check; recorded in meta.checks, never gating (SPEC 3.6)."""
    def res(status: str, detail: str) -> dict[str, str]:
        return {"status": status, "detail": detail}
    out: dict[str, dict[str, str]] = {}
    ref = _reference_correct(kv, runtime, model, results)
    out["correct_vs_host"] = (res("skip", "no host count for this runtime/model/n") if not ref else
                              res("pass" if int(kv["correct"]) == ref[0] else "fail",
                                  f"device correct={kv['correct']}, host {ref[0]} ({ref[1]})"))
    host = results / "logs" / "host" / f"{HOST_LOG[runtime]}_{model}.log"
    hkv = dict(parse_uart.LINE.findall(host.read_text(errors="replace"))) if host.exists() else {}
    out["out_hash_vs_host"] = (res("skip", "no out_hash in a host log") if "out_hash" not in hkv else
                               res("pass" if kv["out_hash"] == hkv["out_hash"] else "fail",
                                   f"device {kv['out_hash']}, host {hkv['out_hash']}"))
    out["out_hash_runs_equal"] = res("pass" if kv["out_hash_runs_equal"] == "1" else "fail",
                                     f"out_hash_runs_equal={kv['out_hash_runs_equal']}")
    meds = [int(x) for x in kv["us_run_medians"].split(",") if x.strip().isdigit()]
    mid = statistics.median(meds) if meds else 0
    spread = (max(meds) - min(meds)) / mid if mid else float("inf")
    out["run_spread"] = res("pass" if spread < 0.02 else "warn", f"(max-min)/median = {spread:.4f}")
    want_khz = CLOCK_HZ[board] / 1000
    got = int(kv["clock_measured_khz"]) if kv["clock_measured_khz"].isdigit() else 0
    out["clock_measured"] = res("pass" if abs(got - want_khz) <= 0.01 * want_khz else "fail",
                                f"clock_measured_khz={kv['clock_measured_khz']}, {want_khz:g} expected")
    return out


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


def _capture_pass(board: str, runtime: str, model: str, *, runs: int, arena: int | None, n: int,
                  results: Path, port: str | None, skip_build: bool, skip_flash: bool,
                  timeout: float | None, opener: Callable[..., Any], runner: Callable[..., str],
                  force_stale: bool) -> dict[str, Any]:
    """Build (or verify the existing build), flash, capture and validate once."""
    size: tuple[Path, str | None] | None = None
    stale: list[str] = []
    bdir = build_dir(board, runtime, model)
    if not skip_build:
        for argv in build_cmds(board, runtime, model, runs, arena):
            runner(argv, board)
        size = stage_size(board, runtime, model, results, runner)
    else:
        stale = stale_problems(elf_path(board, runtime, model), bdir / "CMakeCache.txt",
                               input_files(runtime, model),
                               expected_cache(board, runtime, model, runs), board)
        if stale and not force_stale:
            raise MeasureError("stale build: " + "; ".join(stale) +
                               " (rebuild, or --force-stale to record it and go on)")
    if not skip_flash:
        if board == "esp32s3":
            port = discover_port(port, 0)       # idf.py needs -p before flashing
        elif not (bdir / f"{BINARY[runtime]}.uf2").exists():
            raise MeasureError("no .uf2 to flash: run without --skip-build")
        try:
            for argv in flash_cmds(board, runtime, model, port):
                runner(argv, board)
        except MeasureError as e:
            if board == "rp2040":
                raise MeasureError(f"{e}\nfallback: hold BOOTSEL, plug in, copy the .uf2 to "
                                   "/Volumes/RPI-RP2, then rerun with --skip-build "
                                   "--skip-flash") from e
            raise
    if board == "rp2040":
        runner(reboot_cmd(), board)             # also after --skip-flash: a fresh header
        time.sleep(SETTLE_S)
    timeout = timeout or default_timeout(board, runtime, model, runs, n, results)
    print(f"capture: {BAUD} baud, port {port or 'auto'}, timeout {timeout:g}s", flush=True)
    ser = opener(port=port, board=board, wait_s=30.0 if board == "rp2040" else 0.0)
    t_cap = time.monotonic()
    try:
        raw = capture(ser, timeout, on_open=lambda s: prepare_port(s, board))
    finally:
        getattr(ser, "close", lambda: None)()
    try:
        text, kv, begins = validate_log(raw, board, runtime, model, runs, n)
    except MeasureError as e:
        e.partial = raw
        raise
    return {"text": text, "kv": kv, "begins": begins, "size": size, "stale": stale,
            "port": getattr(ser, "port", None) or port or "unknown",
            "capture_s": round(time.monotonic() - t_cap, 1), "cache": read_cache(bdir / "CMakeCache.txt")}


def check_sizes_only(sizes_only: bool, tight_arena: bool, skip_build: bool) -> None:
    if sizes_only and tight_arena:
        raise MeasureError("--sizes-only has no capture to read the arena from: "
                           "drop --tight-arena")
    if sizes_only and skip_build:
        raise MeasureError("--sizes-only exists to build and size the image: drop --skip-build")


def run_sizes_only(board: str, runtime: str, model: str, *, results: Path, runs: int,
                   runner: Callable[..., str], collect_extra: Sequence[str]
                   ) -> list[dict[str, str]]:
    """Build + `size -A` -> the .size file only; the board is never touched."""
    for argv in build_cmds(board, runtime, model, runs):
        runner(argv, board)
    dest, text = stage_size(board, runtime, model, results, runner, written="now")
    if text is not None:
        atomic_write_all([(dest, text)])
        print(f"size: wrote {dest}")
    lines = run_collect(results, collect_extra)
    cols = lines[0].split(",")
    rows = [dict(zip(cols, ln.split(","), strict=True)) for ln in lines[1:]]
    return [r for r in rows if r["board"] == board and r["model"] == model]


def run(board: str, runtime: str, model: str, *, results: Path = RESULTS, port: str | None = None,
        skip_build: bool = False, skip_flash: bool = False, timeout: float | None = None,
        runs: int | None = None, opener: Callable[..., Any] = open_serial,
        collect_extra: Sequence[str] = (), toolchain_version: str | None = None,
        runner: Callable[..., str] = run_cmd, allow_dirty: bool = False,
        allow_unpinned: bool = False, force: bool = False, force_stale: bool = False,
        tight_arena: bool = False, sizes_only: bool = False) -> list[dict[str, str]]:
    check_model(runtime, model)
    check_sizes_only(sizes_only, tight_arena, skip_build)
    runs = runs or DEFAULT_RUNS
    if sizes_only:
        sha, dirty = git_state()
        if dirty and not allow_dirty:
            raise MeasureError(f"uncommitted changes in mcugrad/firmware/bench ({len(dirty)} "
                               f"paths, e.g. {dirty[0].strip()}): commit them or pass --allow-dirty")
        check_pins(board, runtime, allow_unpinned)
        return run_sizes_only(board, runtime, model, results=results, runs=runs, runner=runner,
                              collect_extra=collect_extra)
    n = testset_n(model)
    if tight_arena and runtime not in TFLM_RUNTIMES:
        raise MeasureError("--tight-arena applies to the tflm and tflm_ref runtimes only")
    if tight_arena and skip_build:
        raise MeasureError("--tight-arena rebuilds the image: drop --skip-build")
    sha, dirty = git_state()
    if dirty and not allow_dirty:
        raise MeasureError(f"uncommitted changes in mcugrad/firmware/bench ({len(dirty)} paths, "
                           f"e.g. {dirty[0].strip()}): commit them or pass --allow-dirty "
                           "(recorded in meta)")
    tflmicro = check_pins(board, runtime, allow_unpinned)
    t0 = time.monotonic()
    common: dict[str, Any] = dict(
        runs=runs, n=n, results=results, port=port, skip_build=skip_build, skip_flash=skip_flash,
        timeout=timeout, opener=opener, runner=runner, force_stale=force_stale)
    pass1: dict[str, Any] | None = None
    try:
        if tight_arena:
            pass1 = _capture_pass(board, runtime, model, arena=None, **common)
            loose = log_path(board, runtime, model, results, loose=True)
            atomic_write_all([(loose, pass1["text"])])
            used = int(pass1["kv"]["arena_bytes"])
            arena = -(-used // ARENA_ALIGN) * ARENA_ALIGN
            print(f"tight arena: pass 1 used {used} B -> rebuilding with {arena} B")
            p = _capture_pass(board, runtime, model, arena=arena, **common)
            cap, got = p["kv"]["arena_capacity_bytes"], p["kv"]["arena_bytes"]
            if (cap, got) != (str(arena), str(used)):
                raise MeasureError(
                    f"tight arena: pass 2 reports arena_capacity_bytes={cap}, arena_bytes={got}; "
                    f"expected {arena} and {used} (pass 1)", p["text"])
        else:
            p = _capture_pass(board, runtime, model, arena=None, **common)
    except MeasureError as e:
        if e.partial:
            dest = failed_log_path(board, runtime, model, results)
            atomic_write_all([(dest, e.partial)])
            raise MeasureError(f"{e} [partial log: {dest}]") from e
        raise
    text, kv = p["text"], p["kv"]
    bdir = build_dir(board, runtime, model)
    elf = elf_path(board, runtime, model)
    lock = project_dir(board, runtime) / "dependencies.lock"
    log = log_path(board, runtime, model, results)
    compiler = toolchain_version or compiler_version(board, p["cache"])
    meta = {
        "git_sha": sha, "git_dirty": bool(dirty), "dirty_paths": dirty,
        "allow_dirty": allow_dirty, "allow_unpinned": allow_unpinned,
        "force_stale": force_stale, "stale_problems": p["stale"],
        "utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": " ".join(os.uname()), "port": p["port"],
        "console": {"port": p["port"], "baud": BAUD,
                    "stdio": "usb-cdc" if board == "rp2040" else "uart"},
        "board": board, "runtime": runtime, "model": model,
        "build_dir": os.path.relpath(bdir, ROOT),
        "toolchain_version": compiler, "compiler": compiler,
        "tool_versions": tool_versions(board),
        "pico_tflmicro_rev": tflmicro,
        "dependencies_lock_sha256": (_sha256(lock) if board == "esp32s3"
                                     and runtime in TFLM_RUNTIMES and lock.exists() else None),
        "opt_flags": opt_flags(bdir, model),
        "inputs_sha256": inputs_sha256(runtime, model),
        "elf_sha256": _sha256(elf) if elf.exists() else None,
        "log_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "bench_runs": int(kv["runs"]), "begin_count": p["begins"],
        "checks": result_checks(kv, board, runtime, model, results),
        "tight_arena": None if pass1 is None else {
            "pass1_arena_bytes": int(pass1["kv"]["arena_bytes"]),
            "pass1_arena_capacity_bytes": int(pass1["kv"]["arena_capacity_bytes"]),
            "final_arena_bytes": int(kv["arena_capacity_bytes"]), "rebuilt": True,
            "pass1_log": os.path.relpath(log_path(board, runtime, model, results, loose=True),
                                         results.parent)},
        "elapsed_s": round(time.monotonic() - t0, 1), "capture_s": p["capture_s"],
    }
    items = [(Path(f"{log}.meta.json"), json.dumps(meta, indent=2) + "\n"), (log, text)]
    if p["size"] and p["size"][1] is not None:
        items.insert(0, (p["size"][0], p["size"][1]))
    if log.exists() and not force:
        shutil.copy2(log, f"{log}.prev")
    atomic_write_all(items)                       # size + meta + log, only after a valid capture
    print(f"log: wrote {log}")
    for name, c in meta["checks"].items():
        print(f"check {name}: {c['status']} ({c['detail']})")
    lines = run_collect(results, collect_extra)
    cols = lines[0].split(",")
    rows = [dict(zip(cols, ln.split(","), strict=True)) for ln in lines[1:]]
    mine = [r for r in rows if r["board"] == board and r["model"] == model]
    print(f"--- {results / 'device.csv'}: board={board} model={model} ---")
    print("\n".join([lines[0]] + [",".join(r[c] for c in cols) for r in mine]))
    return mine


def dry_run(board: str, runtime: str, model: str, *, port: str | None, skip_build: bool,
            skip_flash: bool, timeout: float | None, runs: int | None,
            tight_arena: bool = False, sizes_only: bool = False) -> None:
    runs = runs or DEFAULT_RUNS

    def show(step: str, cmds: list[list[str]]) -> None:
        print(f"# {step}")
        for argv in cmds:
            print(shlex.join(argv))

    def one(label: str, arena: int | str | None, loose: bool) -> None:
        print(f"## {label}")
        if not skip_build:
            show("build", build_cmds(board, runtime, model, runs, arena))
            show(f"size -> {size_path(board, runtime, model)}"
                 + ("" if not loose else " (discarded: pass 1 is not evidence)"),
                 size_cmds(board, runtime, model))
        if not skip_flash:
            show("flash", flash_cmds(board, runtime, model, port))
        if board == "rp2040":
            show("reboot, so the header is not lost", [reboot_cmd()])
        t = timeout or default_timeout(board, runtime, model, runs, testset_n(model))
        print(f"# capture: port {port or 'auto-discovered'}, {BAUD} baud, timeout {t:g}s"
              + (", RTS reset pulse after open, then input flush" if board == "esp32s3"
                 else ", then input flush"))
        dest = log_path(board, runtime, model, loose=loose)
        print(f"# log -> {dest} (+ .meta.json), written only after validation"
              + (" (collect_static never reads loose/)" if loose else ""))

    print(f"# dry run: {board} / {runtime} / {model}; nothing is executed or written")
    if sizes_only:
        show("build", build_cmds(board, runtime, model, runs))
        show(f"size -> {size_path(board, runtime, model)}", size_cmds(board, runtime, model))
        print("# sizes only: the board is never touched")
    elif tight_arena:
        one("pass 1 (default arena, loose)", None, True)
        one("pass 2 (arena = pass-1 arena_bytes rounded up to 16)",
            "<arena_bytes rounded up to 16>", False)
    else:
        one("single pass", None, False)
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
                    help="capture seconds (default: 3x the emulated floor, min 600; 3 h when "
                         "results/emulated.csv has no row)")
    ap.add_argument("--runs", type=int, help=f"BENCH_RUNS (default {DEFAULT_RUNS}, always passed)")
    ap.add_argument("--tight-arena", action="store_true",
                    help="tflm/tflm_ref: capture, rebuild with the used arena rounded up to 16, "
                         "recapture; only the second pass is evidence")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="record evidence although mcugrad/ firmware/ bench/ have uncommitted changes")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="allow a pico-tflmicro checkout other than the pinned dfea53b")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing log without keeping <log>.prev")
    ap.add_argument("--force-stale", action="store_true",
                    help="with --skip-build: use an ELF older than its sources / other flags")
    ap.add_argument("--sizes-only", action="store_true",
                    help="build + size -A + collect_static; writes only the .size file, needs no "
                         "board (not with --tight-arena or --skip-build)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, touch nothing")
    a = ap.parse_args(argv)
    try:
        check_sizes_only(a.sizes_only, a.tight_arena, a.skip_build)
        if a.dry_run:
            check_model(a.runtime, a.model)
            if a.tight_arena and a.runtime not in TFLM_RUNTIMES:
                raise MeasureError("--tight-arena applies to the tflm and tflm_ref runtimes only")
            dry_run(a.board, a.runtime, a.model, port=a.port, skip_build=a.skip_build,
                    skip_flash=a.skip_flash, timeout=a.timeout, runs=a.runs,
                    tight_arena=a.tight_arena, sizes_only=a.sizes_only)
        else:
            run(a.board, a.runtime, a.model, port=a.port, skip_build=a.skip_build,
                skip_flash=a.skip_flash, timeout=a.timeout, runs=a.runs,
                allow_dirty=a.allow_dirty, allow_unpinned=a.allow_unpinned, force=a.force,
                force_stale=a.force_stale, tight_arena=a.tight_arena,
                sizes_only=a.sizes_only)
    except MeasureError as e:
        print(f"measure: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
