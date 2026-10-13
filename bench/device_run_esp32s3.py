#!/usr/bin/env python3
"""Build, flash and capture every ESP32-S3 benchmark image on an attached board.

Run inside the ESP-IDF env (`. ~/esp/esp-idf/export.sh`):
    python3 bench/device_run_esp32s3.py --port /dev/cu.usbserial-XXXX [--only mnist_cnn]

Per image: `idf.py build` (incremental, against the build dir's cached config), `idf.py flash`,
then a hardware reset over RTS and a UART capture from boot to MCUGRAD_DONE into
results/logs/device/<sub>/esp32s3_<name>.log (the path bench/collect_static.py reads). A second
reset + capture goes to <same>.rep2.log for boot-to-boot repeatability; collect_static ignores it.

--dump builds build-<name>-dump with BENCH_RUNS=1 + the per-image logits dump, logs under
results/logs/device/dump/ (compared image by image against results/logs/emu/host_*.log).
--chip esp32 targets the original ESP32 (WROVER/WROOM) from the same projects (build-esp32-*,
logs results/logs/device/<sub>/esp32_<name>.log); tracked dependencies.lock is restored after.
--mhz 80|160 builds a sibling dir build-<name>-<mhz>mhz (same cached CMake vars, sdkconfig with the
CPU clock swapped) and logs under results/logs/device/clock<mhz>/, leaving the 240 MHz evidence alone.
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import serial  # pyserial ships in the IDF python env

ROOT = Path(__file__).resolve().parent.parent
FW = ROOT / "firmware"
LOGS = ROOT / "results" / "logs" / "device"

# (project dir, build dir suffix, log subdir, log stem)
IMAGES = [
    ("esp32s3", "mnist_cnn", "", "mnist_cnn"),
    ("esp32s3", "mnist_cnn_nofuse", "", "mnist_cnn_nofuse"),
    ("esp32s3", "cifar_mobilenet", "", "cifar_mobilenet"),
    ("esp32s3", "cifar_mobilenet_nofuse", "", "cifar_mobilenet_nofuse"),
    ("esp32s3", "cifar_mobilenet_randinit", "", "cifar_mobilenet_randinit"),
    ("tflm/esp32s3", "mnist_cnn", "tflm", "mnist_cnn"),
    ("tflm/esp32s3", "cifar_mobilenet", "tflm", "cifar_mobilenet"),
    ("tflm/esp32s3", "mnist_cnn-ref", "tflm_ref", "mnist_cnn"),
    ("tflm/esp32s3", "cifar_mobilenet-ref", "tflm_ref", "cifar_mobilenet"),
    ("onnx2c/esp32s3", "mnist_cnn", "onnx2c", "mnist_cnn"),
    ("onnx2c/esp32s3", "cifar_mobilenet", "onnx2c", "cifar_mobilenet"),
]


def idf(proj: Path, bdir: str, *args: str, log: Path, defs: list[str] = []) -> None:
    cmd = ["idf.py", "-B", bdir, f"-DSDKCONFIG={bdir}/sdkconfig", *defs, *args]
    lock = proj / "dependencies.lock"  # tracked, target-specific: an esp32 build must not rewrite it
    saved = lock.read_bytes() if lock.exists() else None
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=proj, stdout=f, stderr=subprocess.STDOUT)
    if saved is not None and lock.read_bytes() != saved:
        lock.write_bytes(saved)
    if r.returncode:
        raise RuntimeError(f"{' '.join(args)} failed in {proj}/{bdir}, see {log}")


def variant(p: Path, base: str, mhz: int = 240, dump: bool = False) -> tuple[str, list[str]]:
    """Fresh build dir for `base` at `mhz` (and/or with the per-image dump): edited sdkconfig +
    the base dir's cached model vars."""
    bdir = p / (f"{base}-{mhz}mhz" if not dump else f"{base}-dump")
    bdir.mkdir(exist_ok=True)
    cfg = (p / base / "sdkconfig").read_text()
    cfg = re.sub(r"^(CONFIG_ESP(32S3)?_DEFAULT_CPU_FREQ_(MHZ_)?)(80|160|240)=y$",
                 lambda m: f"{m[1]}{m[4]}=y" if m[4] == str(mhz) else f"# {m[1]}{m[4]} is not set", cfg, flags=re.M)
    cfg = re.sub(r"^# (CONFIG_ESP(32S3)?_DEFAULT_CPU_FREQ_(MHZ_)?)" + str(mhz) + " is not set$", r"\g<1>" + f"{mhz}=y", cfg, flags=re.M)
    cfg = re.sub(r"^(CONFIG_ESP(32S3)?_DEFAULT_CPU_FREQ_MHZ)=240$", rf"\g<1>={mhz}", cfg, flags=re.M)
    (bdir / "sdkconfig").write_text(cfg)
    cache = (p / base / "CMakeCache.txt").read_text()
    defs = [f"-D{k}={v}" for k, v in re.findall(r"^((?:MCUGRAD|TFLM)_\w+):\w+=(.*)$", cache, re.M)]
    if dump:  # one pass, per-image argmax + raw int8 logits (what bench/run_emulated.py compares)
        defs.append("-DMCUGRAD_EXTRA_DEFS=BENCH_RUNS=1;BENCH_DUMP_ARGMAX;TFLM_DUMP_ARGMAX")
    return bdir.name, defs


def esp32_variant(p: Path, base: str) -> tuple[str, list[str]]:
    """Build dir for the original ESP32 (e.g. a WROVER): the project's sdkconfig.defaults with the
    target swapped, the S3 build dir's cached model vars, IDF_TARGET=esp32."""
    bdir = p / base.replace("build-", "build-esp32-", 1)
    bdir.mkdir(exist_ok=True)
    defaults = bdir / "sdkconfig.defaults.esp32"
    defaults.write_text((p / "sdkconfig.defaults").read_text().replace(
        'CONFIG_IDF_TARGET="esp32s3"', 'CONFIG_IDF_TARGET="esp32"'))
    cache = (p / base / "CMakeCache.txt").read_text()
    defs = [f"-D{k}={v}" for k, v in re.findall(r"^((?:MCUGRAD|TFLM)_\w+):\w+=(.*)$", cache, re.M)]
    return bdir.name, ["-DIDF_TARGET=esp32", f"-DSDKCONFIG_DEFAULTS={defaults}", *defs]


def capture(port: str, out: Path, timeout_s: float) -> bool:
    """Reset via EN (RTS) with IO0 (DTR) released, read until MCUGRAD_DONE or a crash/timeout."""
    with serial.Serial(port, 115200, timeout=0.5) as s, out.open("wb") as f:
        s.dtr = False
        s.rts = True
        time.sleep(0.15)
        s.reset_input_buffer()
        s.rts = False
        t0, buf = time.monotonic(), b""
        while time.monotonic() - t0 < timeout_s:
            chunk = s.read(4096)
            if chunk:
                f.write(chunk)
                f.flush()
                buf = (buf + chunk)[-8192:]
                if b"MCUGRAD_DONE" in buf:
                    time.sleep(0.5)
                    f.write(s.read(s.in_waiting or 1))
                    return True
                if b"Guru Meditation" in buf or b"abort()" in buf:
                    time.sleep(2)
                    f.write(s.read(s.in_waiting or 1))
                    return False
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--only", nargs="*", help="build-dir suffixes to run")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per capture")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--reps", type=int, choices=(1, 2), default=2, help="captures per image (2 adds .rep2)")
    ap.add_argument("--mhz", type=int, choices=(80, 160), help="CPU clock variant (default: as built, 240)")
    ap.add_argument("--dump", action="store_true", help="per-image logits dump build, logs under dump/")
    ap.add_argument("--chip", choices=("esp32s3", "esp32"), default="esp32s3",
                    help="esp32 = original ESP32 (WROVER/WROOM): build-esp32-* dirs, esp32_<stem>.log")
    a = ap.parse_args()
    status = []
    for proj, bsuf, sub, stem in IMAGES:
        tag = f"{sub or 'mcugrad'}/{bsuf}"
        if a.only and bsuf not in a.only:
            continue
        p, bdir, defs, logs = FW / proj, f"build-{bsuf}", [], LOGS
        if a.chip == "esp32":
            bdir, defs = esp32_variant(p, bdir)
            tag = f"{tag}[esp32]"
        elif a.dump:
            bdir, defs = variant(p, bdir, dump=True)
            logs, tag = LOGS / "dump", f"{tag}+dump"
        elif a.mhz:
            bdir, defs = variant(p, bdir, a.mhz)
            logs, tag = LOGS / f"clock{a.mhz}", f"{tag}@{a.mhz}MHz"
        (logs / sub).mkdir(parents=True, exist_ok=True)
        buildlog = logs / sub / f"{a.chip}_{stem}.build.txt"
        buildlog.write_text("")
        try:
            if not a.no_build:
                idf(p, bdir, "build", log=buildlog, defs=defs)
            if a.build_only:
                print(f"[{time.strftime('%H:%M:%S')}] {tag}: built", flush=True)
                status.append((tag, True))
                continue
            idf(p, bdir, "-p", a.port, "flash", log=buildlog, defs=defs)
            for suffix in ("", ".rep2")[:a.reps]:
                out = logs / sub / f"{a.chip}_{stem}{suffix}.log"
                ok = capture(a.port, out, a.timeout)
                print(f"[{time.strftime('%H:%M:%S')}] {tag}{suffix}: {'DONE' if ok else 'FAILED/TIMEOUT'} -> {out}", flush=True)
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
