#!/usr/bin/env python3
"""Build, flash and capture the mcugrad MNIST benchmark on an attached ESP8266 board.

Needs arduino-cli with the esp8266:esp8266 core (firmware/README.md, "ESP8266") and pyserial:
    python3 bench/device_run_esp8266.py --port /dev/cu.usbserial-XXXX [--mhz 160] [--only mnist_cnn]

Per model: `arduino-cli compile` of firmware/esp8266/mcugrad_bench into
firmware/esp8266/build-<model>-<mhz>mhz (+ .txt: compile+upload output),
`arduino-cli upload`, then a hardware reset over RTS
(NodeMCU auto-reset: RTS -> EN, DTR -> GPIO0) and a UART capture from boot to MCUGRAD_DONE into
results/logs/device/esp8266/esp8266_<model>.log (80 MHz, the chip default) or
results/logs/device/esp8266/clock160/ (160 MHz). --reps 2 adds a <same>.rep2.log reset+capture.
--dry-run prints the commands and paths without building, flashing or opening the port.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FW = ROOT / "firmware"
SKETCH = FW / "esp8266" / "mcugrad_bench"
LOGS = ROOT / "results" / "logs" / "device" / "esp8266"
MODELS = ["mnist_cnn", "mnist_cnn_nofuse"]
CRASH = (b"Exception (", b"Soft WDT reset", b"CUT HERE FOR EXCEPTION DECODER")
# The ROM prints "rst cause" at 74880 baud on every boot (garbled at 115200), so it only
# counts as a crash once the benchmark has started.


def fqbn(board: str, mhz: int) -> str:
    # DIO flash on both (nodemcuv2 has it fixed, generic defaults to DOUT)
    mode = ",FlashMode=dio" if board == "generic" else ""
    return f"esp8266:esp8266:{board}:xtal={mhz},eesz=4M{mode},baud=460800"


def run(cmd: list[str], log: Path | None, dry: bool) -> None:
    print("$", " ".join(cmd), flush=True)
    if dry:
        return
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"{cmd[1]} failed, see {log}")


def capture(port: str, out: Path, timeout_s: float) -> bool:
    """Reset via EN (RTS) with GPIO0 (DTR) released, read until MCUGRAD_DONE or a crash/timeout."""
    import serial  # pyserial; imported here so --dry-run works without it

    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, 115200, 0.5
    s.dtr = s.rts = False          # set before open so opening the port does not reset/boot-mode
    with s, out.open("wb") as f:
        s.open()
        s.rts = True
        time.sleep(0.15)
        s.reset_input_buffer()
        s.rts = False
        t0, buf, begun = time.monotonic(), b"", False
        while time.monotonic() - t0 < timeout_s:
            chunk = s.read(4096)
            if not chunk:
                continue
            f.write(chunk)
            f.flush()
            buf = (buf + chunk)[-8192:]
            begun = begun or b"MCUGRAD_BEGIN" in buf
            if b"MCUGRAD_DONE" in buf:
                time.sleep(0.5)
                f.write(s.read(s.in_waiting or 1))
                return True
            if any(m in buf for m in CRASH) or (begun and b"rst cause" in buf):
                time.sleep(2)
                f.write(s.read(s.in_waiting or 1))
                return False
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port (required unless --build-only/--dry-run)")
    ap.add_argument("--only", nargs="*", choices=MODELS, help="models to run (default: all)")
    ap.add_argument("--mhz", type=int, choices=(80, 160), default=80)
    ap.add_argument("--board", choices=("generic", "nodemcuv2"), default="generic",
                    help="arduino board id; both are ESP-12 class, 4 MB flash")
    ap.add_argument("--reps", type=int, choices=(1, 2), default=2, help="captures per image (2 adds .rep2)")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per capture")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not (a.port or a.build_only or a.dry_run):
        ap.error("--port is required to flash")
    logs = LOGS if a.mhz == 80 else LOGS / f"clock{a.mhz}"
    status = []
    for model in a.only or MODELS:
        tag = f"esp8266/{model}@{a.mhz}MHz"
        bdir = FW / "esp8266" / f"build-{model}-{a.mhz}mhz{'' if a.board == 'generic' else '-' + a.board}"
        inc = f"-I{FW / 'common'} -I{FW / 'generated' / model}"
        out = logs / f"esp8266_{model}.log"
        buildlog = bdir.with_suffix(".txt")   # compile + upload output (arduino-cli may wipe bdir)
        if not a.dry_run:
            buildlog.write_text("")
        try:
            if not a.no_build:
                run(["arduino-cli", "compile", "--fqbn", fqbn(a.board, a.mhz), "--warnings", "all",
                     "--build-property", f"compiler.c.extra_flags={inc}",
                     "--build-property", f"compiler.cpp.extra_flags={inc}",
                     "--build-path", str(bdir), str(SKETCH)], buildlog, a.dry_run)
            if a.build_only:
                status.append((tag, True))
                continue
            run(["arduino-cli", "upload", "--fqbn", fqbn(a.board, a.mhz), "-p", a.port or "<PORT>",
                 "--input-dir", str(bdir), str(SKETCH)], buildlog, a.dry_run)
            for suffix in ("", ".rep2")[:a.reps]:
                o = out.with_name(out.stem + suffix + ".log")
                if a.dry_run:
                    print(f"capture {a.port or '<PORT>'} @115200 -> {o}")
                    continue
                logs.mkdir(parents=True, exist_ok=True)
                ok = capture(a.port, o, a.timeout)
                print(f"[{time.strftime('%H:%M:%S')}] {tag}{suffix}: {'DONE' if ok else 'FAILED/TIMEOUT'} -> {o}", flush=True)
                status.append((tag + suffix, ok))
        except RuntimeError as e:
            print(f"[{time.strftime('%H:%M:%S')}] {tag}: {e}", flush=True)
            status.append((tag, False))
    print("\nSUMMARY")
    for t, ok in status:
        print(f"  {'ok  ' if ok else 'FAIL'} {t}")
    return 0 if all(ok for _, ok in status) else 1


if __name__ == "__main__":
    sys.exit(main())
