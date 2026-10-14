#!/usr/bin/env python3
"""Flash and capture every RP2040 benchmark image on an attached Raspberry Pi Pico / Pico W.

Needs pyserial; run it with the ESP-IDF python (no IDF export needed):
    ~/.espressif/python_env/idf5.5_py3.14_env/bin/python bench/device_run_rp2040.py [--only mnist_cnn]
    ... --dry-run          # plan + runtime estimate, no board touched

Per image: `cmake --build` (incremental, existing build dir), `picotool load -f -v -x <uf2>`, then
open the board's USB CDC port (VID:PID 2e8a:000a) and capture from boot to MCUGRAD_DONE into
results/logs/device/<sub>/rp2040_<stem>.log (the path bench/collect_static.py reads). --reps 2 adds
a `picotool reboot -f` + second capture to <same>.rep2.log (collect_static ignores it).

USB CDC timing: the firmware waits up to 3 s for the host to assert DTR, then 2 s more, then prints
MCUGRAD_BEGIN; output before the port is opened is dropped, so the script opens the port as soon as
it enumerates and fails a capture that lacks MCUGRAD_BEGIN. The same text also goes to UART0
(GP0 TX / GP1 RX, 115200 8N1) if a 3.3 V USB-UART adapter is wired there; not needed by this script.

First flash: `-f` reboots a board that is already running a pico-sdk USB-stdio image (all of ours) into
BOOTSEL through its reset interface. A board fresh from the box (Pico W ships blank or with
MicroPython) does not expose it: hold BOOTSEL while plugging it in once; after that it is unattended.
A hard fault on the M0+ hangs silently, so a crash shows up as a timeout (or as the port vanishing).
"""
import argparse
import csv
import glob
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FW = ROOT / "firmware"
LOGS = ROOT / "results" / "logs" / "device"
PICOTOOL = "picotool"
CLOCK_HZ = 125_000_000   # set_sys_clock_khz(125000) in firmware/rp2040/main.c
BENCH_RUNS = 5

# (project dir, build dir suffix, log subdir, log stem, emulated.csv (runtime, kernels) or None)
IMAGES = [
    ("rp2040", "mnist_cnn", "", "mnist_cnn", ("mcugrad", "mcugrad")),
    ("rp2040", "mnist_cnn_nofuse", "", "mnist_cnn_nofuse", ("mcugrad", "mcugrad")),
    ("rp2040", "cifar_mobilenet", "", "cifar_mobilenet", ("mcugrad", "mcugrad")),
    ("rp2040", "cifar_mobilenet_nofuse", "", "cifar_mobilenet_nofuse", ("mcugrad", "mcugrad")),
    ("rp2040", "cifar_mobilenet_randinit", "", "cifar_mobilenet_randinit", ("mcugrad", "mcugrad")),
    ("tflm/rp2040", "mnist_cnn", "tflm", "mnist_cnn", None),            # CMSIS-NN: no armv6m emu row
    ("tflm/rp2040", "cifar_mobilenet", "tflm", "cifar_mobilenet", None),
    ("tflm/rp2040", "mnist_cnn-ref", "tflm_ref", "mnist_cnn", ("tflm", "tflm-reference")),
    ("tflm/rp2040", "cifar_mobilenet-ref", "tflm_ref", "cifar_mobilenet", ("tflm", "tflm-reference")),
    ("onnx2c/rp2040", "mnist_cnn", "onnx2c", "mnist_cnn", None),
    ("onnx2c/rp2040", "cifar_mobilenet", "onnx2c", "cifar_mobilenet", None),
]


def estimate_s(stem: str, emu: tuple[str, str] | None) -> tuple[float, float] | None:
    """ESTIMATE only: armv6m QEMU instruction count x (runs*n + warm-up) at CPI 1.2..2.0, 125 MHz."""
    if emu is None:
        return None
    model = stem.removesuffix("_randinit")   # same graph, different weights
    with (ROOT / "results" / "emulated.csv").open() as f:
        instr = next((float(r["instr_median"]) for r in csv.DictReader(f) if r["isa"] == "armv6m"
                      and (r["runtime"], r["kernels"], r["model"]) == (*emu, model)), None)
    if instr is None:
        return None
    n = int(next(ln.split()[-1] for ln in (FW / "generated" / stem / "testset.h").open()
                 if ln.startswith("#define TESTSET_N ")))
    cyc = instr * (BENCH_RUNS * n + 1)
    return cyc * 1.2 / CLOCK_HZ, cyc * 2.0 / CLOCK_HZ


def run(cmd: list[str], log: Path, cwd: Path = ROOT) -> None:
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"`{' '.join(cmd)}` failed (rc={r.returncode}), see {log}"
                           + ("; first flash of a blank board: hold BOOTSEL while plugging in"
                              if cmd[0] == PICOTOOL else ""))


def pico_port() -> str | None:
    from serial.tools import list_ports
    return next((p.device for p in list_ports.comports() if (p.vid, p.pid) == (0x2E8A, 0x000A)), None)


def capture(out: Path, timeout_s: float) -> str:
    """Open the Pico's CDC port the moment it enumerates (DTR on open), read to MCUGRAD_DONE."""
    import serial
    t0 = time.monotonic()
    while (port := pico_port()) is None:
        if time.monotonic() - t0 > 15:
            return "NO PORT"
        time.sleep(0.05)
    buf = b""
    with out.open("wb") as f:
        try:
            for _ in range(40):   # the node can exist a moment before it opens
                try:
                    s = serial.Serial(port, 115200, timeout=0.5)
                    break
                except serial.SerialException:
                    time.sleep(0.05)
            else:
                return f"CANNOT OPEN {port}"
            with s:
                while time.monotonic() - t0 < timeout_s:
                    chunk = s.read(4096)
                    if chunk:
                        f.write(chunk)
                        f.flush()
                        buf = (buf + chunk)[-65536:]
                        if b"MCUGRAD_DONE" in buf:
                            return "DONE" if b"MCUGRAD_BEGIN" in buf else "MISSED BEGIN (port opened late)"
        except (serial.SerialException, OSError) as e:   # board reset/vanished mid-run
            return f"PORT LOST ({e})"
    return "TIMEOUT (hang/hard fault?)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="build-dir suffix (all projects) or tag, e.g. mnist_cnn, onnx2c/mnist_cnn")
    ap.add_argument("--timeout", type=float, default=10800,   # onnx2c is float (soft-float) on M0+
                    help="seconds per capture")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--reps", type=int, choices=(1, 2), default=2, help="captures per image (2 adds .rep2)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan + runtime estimate, touch nothing")
    a = ap.parse_args()
    status, lo_tot, hi_tot = [], 0.0, 0.0
    for proj, bsuf, sub, stem, emu in IMAGES:
        tag, bdir = f"{sub or 'mcugrad'}/{bsuf}", FW / proj / f"build-{bsuf}"
        if a.only and bsuf not in a.only and tag not in a.only:
            continue
        uf2 = next(iter(glob.glob(str(bdir / "*.uf2"))), None)
        out = LOGS / sub / f"rp2040_{stem}.log"
        if a.dry_run:
            est = estimate_s(stem, emu)
            if est:
                lo_tot, hi_tot = lo_tot + est[0] * a.reps, hi_tot + est[1] * a.reps
            e = f"~{est[0] / 60:.1f}-{est[1] / 60:.1f} min/capture (estimate)" if est else "no armv6m emu row"
            print(f"{tag:34s} {Path(uf2).relative_to(ROOT) if uf2 else 'NO .uf2'} -> "
                  f"{out.relative_to(ROOT)}{' (+.rep2)' if a.reps == 2 else ''}  [{e}]")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        buildlog = out.with_suffix(".build.txt")
        buildlog.write_text("")
        try:
            if not a.no_build:
                run(["cmake", "--build", str(bdir), "-j8"], buildlog)
                uf2 = next(iter(glob.glob(str(bdir / "*.uf2"))), None)
            if not uf2:
                raise RuntimeError(f"no .uf2 in {bdir}")
            try:
                run([PICOTOOL, "load", "-f", "-v", "-x", uf2], buildlog)
            except RuntimeError:   # macOS: -f's reboot re-enumerates slower than picotool waits
                t0 = time.monotonic()
                while time.monotonic() - t0 < 15 and subprocess.run(
                        [PICOTOOL, "info"], capture_output=True).returncode:
                    time.sleep(0.5)
                run([PICOTOOL, "load", "-v", "-x", uf2], buildlog)
            for i, suffix in enumerate(("", ".rep2")[:a.reps]):
                if i:
                    run([PICOTOOL, "reboot", "-f"], buildlog)
                    t0 = time.monotonic()   # don't grab the old CDC node before it goes away
                    while pico_port() and time.monotonic() - t0 < 3:
                        time.sleep(0.05)
                o = out.with_name(f"rp2040_{stem}{suffix}.log")
                st = capture(o, a.timeout)
                print(f"[{time.strftime('%H:%M:%S')}] {tag}{suffix}: {st} -> {o.relative_to(ROOT)}", flush=True)
                status.append((tag + suffix, st == "DONE"))
        except RuntimeError as e:
            print(f"[{time.strftime('%H:%M:%S')}] {tag}: {e}", flush=True)
            status.append((tag, False))
    if a.dry_run:
        print(f"\nESTIMATE (not a measurement) for the rows with an armv6m emu count, x{a.reps} reps: "
              f"{lo_tot / 60:.0f}-{hi_tot / 60:.0f} min + ~20 s flash/boot per capture")
        return 0
    print("\nSUMMARY")
    for t, ok in status:
        print(f"  {'ok  ' if ok else 'FAIL'} {t}")
    return 0 if status and all(ok for _, ok in status) else 1


if __name__ == "__main__":
    sys.exit(main())
