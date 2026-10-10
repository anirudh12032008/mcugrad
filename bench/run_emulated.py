#!/usr/bin/env python3
"""Run the cross-compiled benchmark firmware under QEMU: target-ISA correctness + instruction counts.

    python3 bench/run_emulated.py [--isa armv6m xtensa] [--models mnist_cnn ...] [--runtime mcugrad tflm] [--jobs N]

For each (ISA, runtime, model) this builds the benchmark firmware for the real target ISA, runs it
under QEMU with BENCH_RUNS=1 and a per-image dump (MCUGRAD_ARGMAX <i> <pred> <label> <logits>),
and compares every image's int8 logits against the HOST build of the same generated model.c over
the same testset.c. Writes results/emulated.csv (merging by isa/runtime/model), raw logs under
results/logs/emu/. Schema and fidelity limits: results/notes/emulation.md.

  armv6m  SAME bench_main.c / tflm_main.cc + generated C, -mcpu=cortex-m0plus -mthumb -O3, bare
          metal (firmware/qemu/armv6m) on qemu-system-arm -M microbit (Cortex-M0 CPU model; flash
          and SRAM enlarged to the Pico's 2 MB / 264 KB). Instruction counts are exact, from the
          TCG plugin firmware/qemu/insn_count.c (self-checked on a known loop before every run).
  xtensa  the ACTUAL firmware/esp32s3 and firmware/tflm/esp32s3 ESP-IDF app images, run with
          `idf.py qemu` (Espressif's qemu-system-xtensa -M esp32s3) under -icount; the counter is
          the app's own CCOUNT read, whose meaning under -icount is derived in the notes.

These are emulator measurements of real binaries. They are NOT device latency and never go in
results/device.csv. Stdlib only.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FW = ROOT / "firmware"
GEN = FW / "generated"
LOGS = ROOT / "results" / "logs" / "emu"
CSV_PATH = ROOT / "results" / "emulated.csv"
TMP = Path(os.environ.get("TMPDIR", "/tmp"))
BUILD = Path(os.environ.get("EMU_BUILD", TMP / "mcugrad-emu"))
ARM_BIN = Path(os.environ.get("ARM_TOOLCHAIN", Path.home() / ".arm-toolchain"
                              / "arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi")) / "bin"
IDF_PATH = Path(os.environ.get("IDF_PATH", Path.home() / "esp" / "esp-idf"))
PICO_TFLM = Path(os.environ.get("PICO_TFLMICRO_PATH", TMP / "pico-tflmicro"))

MCUGRAD_MODELS = ["mnist_cnn", "mnist_cnn_nofuse", "cifar_mobilenet", "cifar_mobilenet_nofuse"]
TFLM_MODELS = ["mnist_cnn", "cifar_mobilenet"]

COLUMNS = ["isa", "emulator", "machine", "cpu", "runtime", "kernels", "model", "fusion", "n",
           "correct", "acc", "argmax_agree_vs_host", "logits_identical_vs_host", "instr_median",
           "instr_mean", "instr_min", "instr_max", "instr_unit", "stack_bytes", "qemu_version",
           "toolchain", "log"]
KEY = ("isa", "runtime", "model")
RUNTIMES = {"mcugrad", "tflm"}   # --runtime

RESULT = re.compile(r"MCUGRAD_RESULT\s+(\w+)=(\S+)")
ARGMAX = re.compile(r"^MCUGRAD_ARGMAX (\d+) (-?\d+) (-?\d+)((?: -?\d+)+)\s*$", re.M)
CALIB = re.compile(r"EMU_CALIB (.*)")
CCOUNT_CALIB = re.compile(r"EMU_CALIB_CCOUNT n=(\d+) insns=(\d+) ccount=(\d+)")

# ARMv6-M build: the RP2040 Release flags (firmware/rp2040, pico-sdk CMAKE_BUILD_TYPE=Release)
ARM_ARCH = ["-mcpu=cortex-m0plus", "-mthumb"]
ARM_CFLAGS = [*ARM_ARCH, "-O3", "-DNDEBUG", "-ffunction-sections", "-fdata-sections"]
ARM_CXXFLAGS = [*ARM_CFLAGS, "-std=gnu++17", "-fno-exceptions", "-fno-unwind-tables", "-fno-rtti",
                "-fno-use-cxa-atexit"]
# pico-tflmicro's PUBLIC compile definitions (its CMakeLists.txt), minus the pico-sdk LIB_PICO_*
TFLM_DEFS = ["-DTF_LITE_DISABLE_X86_NEON=1", "-DTF_LITE_STATIC_MEMORY=1", "-DTF_LITE_USE_CTIME=1",
             "-DCMSIS_NN=1", "-DARDUINO=1", "-DTFLITE_USE_CTIME=1"]
# pico-tflmicro sources that #include pico-sdk headers (timer, stdio init, RP2040 SIO). Board glue
# the benchmark never calls (no MicroProfiler, no InitializeTarget, no CMSIS-NN kernel); a stray
# reference would fail the link rather than silently change what is measured.
PICO_SDK_GLUE = ("micro/micro_time.cpp", "micro/system_setup.cpp", "arm_nn_mat_mult_nt_t_s8.c")
TFLM_INC = ["src", "src/third_party/ruy", "src/third_party/gemmlowp", "src/third_party/kissfft",
            "src/third_party/flatbuffers", "src/third_party/cmsis/CMSIS/Core/Include",
            "src/third_party/flatbuffers/include", "src/third_party/cmsis_nn/Include"]
ARM_LDFLAGS = [*ARM_ARCH, "-T", str(FW / "qemu" / "armv6m" / "link.ld"), "-nostartfiles",
               "--specs=nano.specs", "--specs=nosys.specs", "-Wl,--gc-sections"]
# QEMU microbit = nRF51 (Cortex-M0); flash/SRAM enlarged to the Raspberry Pi Pico's 2 MB / 264 KB
MICROBIT = ["-M", "microbit", "-global", "nrf51-soc.flash-size=0x200000",
            "-global", "nrf51-soc.sram-size=0x42000"]
ESP_ICOUNT_SHIFT = 0
# the per-image dump, one pass, the CCOUNT self-check, and no esp_image_verify() (QEMU segfaults)
ESP_DEFS = ["BENCH_RUNS=1", "BENCH_DUMP_ARGMAX", "TFLM_DUMP_ARGMAX", "BENCH_EMU_CALIBRATE",
            "BENCH_SKIP_IMAGE_VERIFY"]


# ---------------------------------------------------------------- parsing / CSV (unit-tested)

def parse_log(text: str) -> tuple[dict[str, str], dict[int, tuple[int, int, tuple[int, ...]]]]:
    """MCUGRAD_RESULT key=value pairs and the per-image MCUGRAD_ARGMAX dump of one run."""
    if "MCUGRAD_DONE" not in text:
        raise ValueError("no MCUGRAD_DONE in log (run incomplete, crashed or timed out)")
    kv = dict(RESULT.findall(text))
    dump = {int(i): (int(p), int(lab), tuple(int(v) for v in lg.split()))
            for i, p, lab, lg in ARGMAX.findall(text)}
    return kv, dump


def compare_dumps(emu: dict, host: dict) -> dict[str, int]:
    """Image-by-image agreement of an emulated run with the host run of the same test set."""
    if set(emu) != set(host):
        raise ValueError(f"image sets differ: emu {len(emu)} vs host {len(host)} images")
    return {"n": len(host),
            "argmax_agree": sum(emu[i][0] == host[i][0] for i in host),
            "identical": sum(emu[i][2] == host[i][2] for i in host),
            "labels_agree": sum(emu[i][1] == host[i][1] for i in host)}


def parse_calib(text: str) -> dict[str, int]:
    m = CALIB.search(text)
    if not m:
        raise ValueError("no EMU_CALIB line")
    return {k: int(v) for k, v in (f.split("=") for f in m.group(1).split())}


def ccount_factor(text: str) -> tuple[int, int]:
    """(instructions per CCOUNT tick, largest excess in instructions) from the esp32s3 self-check
    (firmware/esp32s3/main/main.c, BENCH_EMU_CALIBRATE): loops of exactly 2n instructions with
    interrupts masked on core 0. Under -icount the virtual clock advances with the instructions
    of BOTH cores, so a sample may read high by whatever core 1 ran meanwhile (its FreeRTOS tick
    ISR), never low. The factor must be an integer that one sample matches to within one tick."""
    samples = [(int(i), int(c)) for _, i, c in CCOUNT_CALIB.findall(text)]
    if len(samples) < 2:
        raise ValueError("no EMU_CALIB_CCOUNT lines")
    factor = min(round(i / c) for i, c in samples)
    err = [c * factor - i for i, c in samples]
    if min(abs(e) for e in err) > factor or min(err) < -factor:
        raise ValueError(f"CCOUNT is not {factor} instructions/tick: {samples}")
    return factor, max(err)


def make_row(meta: dict[str, str], kv: dict[str, str], cmp: dict[str, int]) -> dict[str, str]:
    n = cmp["n"]
    if int(kv["n_images"]) != n:
        raise ValueError(f"log reports n_images={kv['n_images']} but dumped {n} images")
    row = {**meta,
           "n": str(n), "correct": kv["correct"], "acc": kv["accuracy"],
           "argmax_agree_vs_host": f"{cmp['argmax_agree']}/{n}",
           "logits_identical_vs_host": f"{cmp['identical']}/{n}",
           "instr_median": kv["cycles_median"], "instr_mean": kv["cycles_mean"],
           "instr_min": kv["cycles_min"], "instr_max": kv["cycles_max"],
           "stack_bytes": kv.get("stack_high_water_bytes", "")}
    missing = [c for c in COLUMNS if c not in row]
    if missing:
        raise ValueError(f"row missing {missing}")
    return {c: row[c] for c in COLUMNS}


def merge_rows(old: list[dict[str, str]], new: list[dict[str, str]]) -> list[dict[str, str]]:
    """new rows replace old rows with the same (isa, runtime, model); order is stable."""
    keyed = {tuple(r[k] for k in KEY): r for r in old}
    for r in new:
        keyed[tuple(r[k] for k in KEY)] = r
    return sorted(keyed.values(), key=lambda r: tuple(r[k] for k in KEY))


def write_csv(rows: list[dict[str, str]], path: Path = CSV_PATH) -> None:
    old = []
    if path.exists():
        with open(path, newline="") as f:
            old = [r for r in csv.DictReader(f) if r.get("isa")]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(merge_rows(old, rows))


# ---------------------------------------------------------------- helpers

def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    kw.setdefault("check", True)
    return subprocess.run([str(c) for c in cmd], **kw)


def out(cmd: list[str], **kw) -> str:
    return run(cmd, capture_output=True, text=True, **kw).stdout


def fusion(model: str) -> str:
    return "nofuse" if model.endswith("_nofuse") else "fused"


def log_write(name: str, text: str, header: str) -> Path:
    LOGS.mkdir(parents=True, exist_ok=True)
    p = LOGS / name
    p.write_text(header + text)
    return p


def host_dump(model: str) -> dict:
    """The host build of the same generated C (the int8-simulator-exact reference, M6)."""
    exe = BUILD / "host" / f"bench_{model}"
    exe.parent.mkdir(parents=True, exist_ok=True)
    g = GEN / model
    run(["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", "-D_POSIX_C_SOURCE=199309L",
         '-DBENCH_BOARD="host"', "-DBENCH_RUNS=1", "-DBENCH_DUMP_ARGMAX", f"-I{FW / 'common'}",
         f"-I{g}", FW / "common" / "host_main.c", FW / "common" / "bench_main.c", g / "model.c",
         g / "testset.c", "-o", exe])
    text = out([exe])
    log_write(f"host_{model}.log", text, f"# host build: cc -O2 -std=c99 ({out(['cc', '--version']).splitlines()[0]})\n")
    return parse_log(text)[1]


def run_until_done(cmd: list[str], timeout: float, **kw) -> tuple[str, float]:
    """Run an emulator, return its stdout once it prints MCUGRAD_DONE (then kill it) or exits."""
    t0 = time.monotonic()
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, text=True, errors="replace",
                         start_new_session=True, **kw)
    lines = []
    try:
        for line in p.stdout:
            lines.append(line)
            if line.startswith(("MCUGRAD_DONE", "MCUGRAD_ERROR")) or time.monotonic() - t0 > timeout:
                break
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):   # already exited (macOS: EPERM on a zombie)
            pass
        p.wait()
    return "".join(lines), time.monotonic() - t0


# ---------------------------------------------------------------- ARMv6-M (qemu-system-arm)

def arm_tools() -> dict[str, str]:
    qemu = shutil.which("qemu-system-arm")
    if not qemu:
        raise SystemExit("qemu-system-arm not found (brew install qemu)")
    gcc = ARM_BIN / "arm-none-eabi-gcc"
    return {"qemu": qemu,
            "qemu_version": out([qemu, "--version"]).split("\n")[0].split("version ")[1],
            "toolchain": out([gcc, "--version"]).split("\n")[0].replace(",", ";"),
            "include": str(Path(qemu).resolve().parent.parent / "include")}


def build_plugin(include: str) -> Path:
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib = BUILD / f"libinsn_count.{ext}"
    lib.parent.mkdir(parents=True, exist_ok=True)
    glib = out(["pkg-config", "--cflags", "glib-2.0"]).split()
    flags = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []
    run(["cc", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", *flags, *glib, f"-I{include}",
         FW / "qemu" / "insn_count.c", "-o", lib])
    return lib


def arm_link(objs_or_srcs: list, extra: list, elf: Path, cxx: bool = False) -> Path:
    elf.parent.mkdir(parents=True, exist_ok=True)
    drv = ARM_BIN / ("arm-none-eabi-g++" if cxx else "arm-none-eabi-gcc")
    run([drv, *extra, *objs_or_srcs, *ARM_LDFLAGS, "-o", elf])
    return elf


def build_mcugrad_arm(model: str, calibrate: bool = False) -> Path:
    g = FW / "common" / "stub" if calibrate else GEN / model
    defs = ["-DEMU_CALIBRATE"] if calibrate else ["-DBENCH_RUNS=1", "-DBENCH_DUMP_ARGMAX"]
    return arm_link([FW / "qemu" / "armv6m" / "startup.c", FW / "common" / "bench_main.c",
                     g / "model.c", g / "testset.c"],
                    [*ARM_CFLAGS, "-std=c99", "-Wall", "-Wextra", "-pedantic", *defs,
                     '-DBENCH_BOARD="qemu-armv6m"', f"-I{FW / 'common'}", f"-I{g}"],
                    BUILD / "armv6m" / f"mcugrad_{'calibrate' if calibrate else model}.elf")


def reference_kernels() -> list[Path]:
    """TFLM's reference conv/depthwise_conv/fully_connected/pooling, pinned exactly as
    firmware/tflm/rp2040/CMakeLists.txt pins them (commit + SHA-256 parsed from that file)."""
    cm = (FW / "tflm" / "rp2040" / "CMakeLists.txt").read_text()
    commit = re.search(r"set\(_ref_commit (\w+)\)", cm).group(1)
    d = BUILD / "tflm_reference_kernels"
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for name, sha in re.findall(r"^\s+(\w+):([0-9a-f]{64})", cm, re.M):
        p = d / f"{name}.cc"
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            url = (f"https://raw.githubusercontent.com/tensorflow/tflite-micro/{commit}/"
                   f"tensorflow/lite/micro/kernels/{name}.cc")
            run(["curl", "-fsSL", "-o", p, url])
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{p}: SHA-256 mismatch against firmware/tflm/rp2040/CMakeLists.txt")
        files.append(p)
    return files


def build_tflm_lib_arm(jobs: int) -> Path:
    """pico-tflmicro's source list (its CMakeLists.txt), filtered exactly like the RP2040
    TFLM_KERNELS=reference build: no detection_postprocess, no kernels/cmsis_nn/, plus the four
    pinned reference kernels, minus PICO_SDK_GLUE. RP2040 Release flags for cortex-m0plus."""
    cm = (PICO_TFLM / "CMakeLists.txt").read_text()
    block = cm[cm.index("target_sources(pico-tflmicro"):]
    block = block[: block.index("\n)")]
    srcs = [PICO_TFLM / s for s in re.findall(r"\$\{CMAKE_CURRENT_LIST_DIR\}/(\S+\.(?:c|cc|cpp))$",
                                              block, re.M)
            if "detection_postprocess" not in s and "/kernels/cmsis_nn/" not in s
            and not s.endswith(PICO_SDK_GLUE)]
    srcs += reference_kernels()
    inc = [f"-I{PICO_TFLM / i}" for i in TFLM_INC]
    lib = BUILD / "armv6m" / "libtflm_ref.a"
    stamp = lib.with_suffix(".flags")
    sig = " ".join([*ARM_CXXFLAGS, *TFLM_DEFS, str(PICO_TFLM), str(len(srcs))])
    if lib.exists() and stamp.exists() and stamp.read_text() == sig:
        return lib
    objdir = BUILD / "armv6m" / "tflm-obj"
    objdir.mkdir(parents=True, exist_ok=True)
    gxx, gcc = ARM_BIN / "arm-none-eabi-g++", ARM_BIN / "arm-none-eabi-gcc"

    def compile_one(i_src: tuple[int, Path]) -> Path:
        i, src = i_src
        o = objdir / f"{i:03d}_{src.stem}.o"
        flags = ([*ARM_CFLAGS, "-std=gnu11"] if src.suffix == ".c" else ARM_CXXFLAGS)
        run([gcc if src.suffix == ".c" else gxx, *flags, *TFLM_DEFS, *inc, "-c", src, "-o", o])
        return o

    with cf.ThreadPoolExecutor(jobs) as ex:
        objs = list(ex.map(compile_one, enumerate(srcs)))
    lib.unlink(missing_ok=True)
    run([ARM_BIN / "arm-none-eabi-ar", "rcs", lib, *objs])
    stamp.write_text(sig)
    return lib


def build_tflm_arm(model: str, lib: Path) -> Path:
    inc = [f"-I{PICO_TFLM / i}" for i in TFLM_INC]
    g, m = GEN / model, FW / "tflm" / "models"
    common = [f"-I{FW / 'common'}", f"-I{m}", f"-I{g}", '-DBENCH_BOARD="qemu-armv6m"']
    objdir = BUILD / "armv6m" / f"tflm_{model}"
    objdir.mkdir(parents=True, exist_ok=True)
    objs = []
    for src, flags in [(FW / "qemu" / "armv6m" / "startup.c", [*ARM_CFLAGS, "-std=gnu11"]),
                       (m / f"{model}_model.c", [*ARM_CFLAGS, "-std=gnu11"]),
                       (g / "testset.c", [*ARM_CFLAGS, "-std=gnu11"]),
                       (FW / "tflm" / "common" / "tflm_main.cc",
                        [*ARM_CXXFLAGS, *TFLM_DEFS, *inc, f'-DTFLM_MODEL_H="{model}_model.h"',
                         "-DBENCH_RUNS=1", "-DTFLM_DUMP_ARGMAX"])]:
        o = objdir / f"{src.stem}.o"
        drv = "arm-none-eabi-g++" if src.suffix == ".cc" else "arm-none-eabi-gcc"
        run([ARM_BIN / drv, *flags, "-Wall", "-Wextra", *common, "-c", src, "-o", o])
        objs.append(o)
    return arm_link([*objs, lib], [], BUILD / "armv6m" / f"tflm_{model}.elf", cxx=True)


def run_arm(elf: Path, plugin: Path, qemu: str, timeout: float = 3600) -> tuple[str, float]:
    nm = out([ARM_BIN / "arm-none-eabi-nm", elf])
    addr = int(re.search(r"^([0-9a-f]+) T emu_icount$", nm, re.M).group(1), 16)
    return run_until_done([qemu, *MICROBIT, "-display", "none", "-monitor", "none",
                           "-serial", "null", "-chardev", "stdio,id=semi",
                           "-semihosting-config", "enable=on,target=native,chardev=semi",
                           "-plugin", f"{plugin},pc={addr + 2:#x}", "-kernel", elf], timeout)


def armv6m(models: set[str] | None, jobs: int, hosts: dict) -> list[dict[str, str]]:
    t = arm_tools()
    plugin = build_plugin(t["include"])
    # 1. the counter self-check: must pass before any number is recorded
    text, _ = run_arm(build_mcugrad_arm("", calibrate=True), plugin, t["qemu"], 60)
    cal = parse_calib(text)
    log_write("armv6m_calibration.log", text, f"# {t['qemu']} {' '.join(MICROBIT)}\n")
    if cal.get("ok") != 1:
        raise SystemExit(f"instruction-counter self-check FAILED: {text}")
    print(f"armv6m: counter self-check ok ({cal})")
    # 2. build everything (sequential cross-compiles, TFLM lib in parallel), 3. run in parallel
    targets = [("mcugrad", m) for m in MCUGRAD_MODELS if not models or m in models]
    targets += [("tflm", m) for m in TFLM_MODELS if not models or m in models]
    targets = [t for t in targets if t[0] in RUNTIMES]
    lib = build_tflm_lib_arm(jobs) if any(r == "tflm" for r, _ in targets) else None
    elfs = {(r, m): build_mcugrad_arm(m) if r == "mcugrad" else build_tflm_arm(m, lib)
            for r, m in targets}
    rows = []
    with cf.ThreadPoolExecutor(jobs) as ex:
        futs = {ex.submit(run_arm, elfs[k], plugin, t["qemu"]): k for k in targets}
        for fut in cf.as_completed(futs):
            runtime, model = futs[fut]
            text, wall = fut.result()
            name = f"armv6m_{runtime}_{model}.log"
            log_write(name, text, f"# qemu-system-arm {t['qemu_version']} {' '.join(MICROBIT)} "
                                  f"plugin insn_count; {t['toolchain']}; wall {wall:.1f} s\n")
            kv, dump = parse_log(text)
            cmp = compare_dumps(dump, hosts[model])
            meta = {"isa": "armv6m", "emulator": "qemu-system-arm", "machine": "microbit+2MB/264KB",
                    "cpu": "cortex-m0", "runtime": runtime,
                    "kernels": "mcugrad" if runtime == "mcugrad" else "tflm-reference",
                    "model": model, "fusion": fusion(model), "instr_unit": "insn",
                    "qemu_version": t["qemu_version"], "toolchain": t["toolchain"],
                    "log": f"results/logs/emu/{name}"}
            rows.append(make_row(meta, kv, cmp))
            print(f"armv6m {runtime:8s} {model:24s} identical {cmp['identical']}/{cmp['n']} "
                  f"instr_median {kv['cycles_median']} wall {wall:.0f} s")
    return rows


# ---------------------------------------------------------------- Xtensa LX7 (Espressif QEMU)

def idf_env() -> dict[str, str]:
    py = next((IDF_PATH.parent.parent / ".espressif" / "python_env").glob("idf*_env/bin/python"),
              None) if not os.environ.get("IDF_PYTHON_ENV_PATH") else \
        Path(os.environ["IDF_PYTHON_ENV_PATH"]) / "bin" / "python"
    env = {**os.environ, "IDF_PATH": str(IDF_PATH)}
    exported = out([py, IDF_PATH / "tools" / "idf_tools.py", "export", "--format", "key-value"],
                   env=env)
    for line in exported.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v.replace("$PATH", os.environ["PATH"])
    env["_IDF_PY"] = str(py)
    return env


def esp_project(runtime: str) -> Path:
    return FW / "esp32s3" if runtime == "mcugrad" else FW / "tflm" / "esp32s3"


ASSERT_RE = re.compile(r"^CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_(\w+)=y", re.M)


def _assert_setting(path: Path) -> str | None:
    m = ASSERT_RE.search(path.read_text()) if path.exists() else None
    return m.group(1) if m else None


def quarantine_stale_sdkconfig(proj: Path, bdir: Path) -> Path | None:
    """The build reuses <bdir>/sdkconfig (no set-target), so an old one would silently override a
    changed sdkconfig.defaults. If its ASSERTIONS_* choice differs, move it aside and regenerate."""
    cfg = bdir / "sdkconfig"
    if not cfg.exists() or _assert_setting(cfg) == _assert_setting(proj / "sdkconfig.defaults"):
        return None
    moved = cfg.with_name(f"sdkconfig.stale-{time.strftime('%Y%m%d-%H%M%S')}")
    cfg.rename(moved)
    print(f"stale sdkconfig (assertions {_assert_setting(moved)} != defaults): moved to {moved}")
    return moved


def check_assertions_disabled(cfg: Path) -> None:
    if _assert_setting(cfg) != "DISABLE":
        raise SystemExit(f"{cfg}: need CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y (got "
                         f"ASSERTIONS_{_assert_setting(cfg)}); counts would not be like-for-like "
                         "with the -DNDEBUG RP2040 build")


def model_o_flag(bdir: Path) -> str:
    """The -O level the generated model.c was compiled with (build's compile_commands.json)."""
    try:
        for e in json.loads((bdir / "compile_commands.json").read_text()):
            if e["file"].endswith("/model.c"):
                flags = re.findall(r"(?<!\S)-O[0-9sgz]", e.get("command") or " ".join(e["arguments"]))
                return flags[-1] if flags else "none"
    except (OSError, ValueError, KeyError):
        pass
    return "unknown"


def build_esp(runtime: str, model: str, env: dict) -> Path:
    proj = esp_project(runtime)
    bdir = f"build-emu-{model}"
    quarantine_stale_sdkconfig(proj, proj / bdir)
    defs = [f"-DSDKCONFIG={proj / bdir / 'sdkconfig'}", "-DMCUGRAD_EXTRA_DEFS=" + ";".join(ESP_DEFS)]
    defs += ([f"-DMCUGRAD_MODEL_DIR={GEN / model}"] if runtime == "mcugrad"
             else [f"-DMCUGRAD_TFLM_MODEL={model}", "-DTFLM_KERNELS=reference"])
    # no `set-target` (it forces a full clean): IDF_TARGET + sdkconfig.defaults select esp32s3
    run([env["_IDF_PY"], IDF_PATH / "tools" / "idf.py", "-B", bdir, "-DIDF_TARGET=esp32s3", *defs,
         "build"], cwd=proj, env=env, stdout=subprocess.DEVNULL)
    check_assertions_disabled(proj / bdir / "sdkconfig")
    return proj / bdir


def run_esp(runtime: str, bdir: Path, env: dict, timeout: float = 7200) -> tuple[str, float]:
    return run_until_done([env["_IDF_PY"], IDF_PATH / "tools" / "idf.py", "-B", bdir.name, "qemu",
                           "--qemu-extra-args", f"-icount shift={ESP_ICOUNT_SHIFT}"],
                          timeout, cwd=esp_project(runtime), env=env)


def xtensa(models: set[str] | None, jobs: int, hosts: dict) -> list[dict[str, str]]:
    env = idf_env()
    qemu = shutil.which("qemu-system-xtensa", path=env["PATH"])
    if not qemu:
        raise SystemExit("qemu-system-xtensa not found (idf_tools.py install qemu-xtensa)")
    qv = out([qemu, "--version"]).split("\n")[0].split("version ")[1]
    if "esp32s3" not in out([qemu, "-M", "help"]):
        raise SystemExit(f"{qemu} ({qv}) has no esp32s3 machine")
    gcc = shutil.which("xtensa-esp32s3-elf-gcc", path=env["PATH"])
    tc = out([gcc, "--version"]).split("\n")[0].replace(",", ";")
    targets = [("mcugrad", m) for m in MCUGRAD_MODELS if not models or m in models]
    targets += [("tflm", m) for m in TFLM_MODELS if not models or m in models]
    targets = [t for t in targets if t[0] in RUNTIMES]
    bdirs = {k: build_esp(*k, env) for k in targets}
    rows = []
    with cf.ThreadPoolExecutor(jobs) as ex:
        futs = {ex.submit(run_esp, k[0], bdirs[k], env): k for k in targets}
        for fut in cf.as_completed(futs):
            runtime, model = futs[fut]
            text, wall = fut.result()
            name = f"xtensa_{runtime}_{model}.log"
            log_write(name, text, f"# idf.py qemu ({qv}) -M esp32s3 -icount shift="
                                  f"{ESP_ICOUNT_SHIFT}; {tc}; wall {wall:.1f} s; assertions_disabled=1; "
                                  f"model.c {model_o_flag(bdirs[(runtime, model)])}\n")
            kv, dump = parse_log(text)
            k, excess = ccount_factor(text)
            cmp = compare_dumps(dump, hosts[model])
            meta = {"isa": "xtensa-lx7", "emulator": "qemu-system-xtensa (espressif)",
                    "machine": "esp32s3", "cpu": "esp32s3 (LX7)", "runtime": runtime,
                    "kernels": "mcugrad" if runtime == "mcugrad" else "tflm-reference",
                    "model": model, "fusion": fusion(model),
                    "instr_unit": f"insn={k}xCCOUNT@icount{ESP_ICOUNT_SHIFT}",
                    "qemu_version": qv, "toolchain": tc, "log": f"results/logs/emu/{name}"}
            kv = {**kv, **{f"cycles_{s}": str(int(kv[f"cycles_{s}"]) * k)
                           for s in ("median", "mean", "min", "max")}}
            rows.append(make_row(meta, kv, cmp))
            print(f"xtensa {runtime:8s} {model:24s} identical {cmp['identical']}/{cmp['n']} "
                  f"insn(={k}xCCOUNT) median {kv['cycles_median']} (calib excess {excess}) wall {wall:.0f} s")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--isa", nargs="+", choices=["armv6m", "xtensa"], default=["armv6m", "xtensa"])
    ap.add_argument("--models", nargs="+", help="subset of models (default: all)")
    ap.add_argument("--runtime", nargs="+", choices=["mcugrad", "tflm"], default=["mcugrad", "tflm"],
                    help="re-run only these runtimes; the other rows of the CSV are kept (merge by key)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    RUNTIMES.intersection_update(a.runtime)
    models = set(a.models) if a.models else None
    needed = [m for m in MCUGRAD_MODELS if not models or m in models]
    hosts = {m: host_dump(m) for m in needed}
    rows = []
    for isa, fn in (("armv6m", armv6m), ("xtensa", xtensa)):
        if isa in a.isa:
            rows += fn(models, a.jobs, hosts)
            write_csv(rows)   # after each ISA, so a later failure keeps what already ran
    bad = [r for r in rows if r["logits_identical_vs_host"] != f"{r['n']}/{r['n']}"]
    print(f"wrote {CSV_PATH.relative_to(ROOT)} ({len(rows)} rows)")
    if bad:
        raise SystemExit(f"logits differ from host: {[(r['isa'], r['runtime'], r['model']) for r in bad]}")


if __name__ == "__main__":
    main()
