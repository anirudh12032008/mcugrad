#!/usr/bin/env python3
"""Build results/device.csv from cross-compiler `size -A` output (+ UART logs when present).

Both runtimes land in the one file, told apart by the `runtime` column (results/schema.md):

    runtime=mcugrad   firmware/generated/<model>/       results/sizes/<board>_<model>.size
                                                        results/logs/device/<board>_<model>.log
    runtime=tflm      firmware/tflm/models/<model>.tflite  results/sizes/tflm/<board>_<model>.size
                                                        results/logs/device/tflm/<board>_<model>.log
    runtime=tflm_ref  same .tflite, TFLM reference     results/sizes/tflm_ref/<board>_<model>.size
                      kernels (TFLM_KERNELS=reference) results/logs/device/tflm_ref/<board>_<model>.log
    runtime=onnx2c    firmware/onnx2c/models/<model>/      results/sizes/onnx2c/<board>_<model>.size
                                                        results/logs/device/onnx2c/<board>_<model>.log

A `firmware/generated/<model>_nofuse/` directory is the same model emitted with
`ir.passes.fuse` removed: it becomes a `model=<model>, fusion=off` row, and its evidence files
keep the directory name (`results/sizes/<board>_<model>_nofuse.size`, likewise the log) --
`size_stem(row)` is the one place that mapping lives, and tests/test_bench.py re-derives every
static cell through it.

Static cells come from section-level (sysv) `<prefix>size -A <elf>` captured verbatim into
`results/sizes/<board>_<model>.size`:

    arm-none-eabi-size -A firmware/rp2040/build-mnist_cnn/mcugrad_bench.elf \
        > results/sizes/rp2040_mnist_cnn.size

    flash_bytes      = FLASH sections + the flash-resident init image of .data
    static_ram_bytes = .data + .bss (and the bss-like RAM sections beside them)

results/schema.md states these as `.text + .rodata` and `.data + .bss`; that is the shape of
the definition, not the whole section list. The extra RP2040 sections are not padding:
`.boot2` (256 B) and `.binary_info` (44 B) are flashed with the image and `.ram_vector_table`
(192 B) is live RAM at run time, so leaving any of them out would under-report the figure the
board actually pays. The per-section arithmetic is written out in results/MILESTONE_7.md.

Berkeley-format `size` is NOT used: on the pico-sdk link it folds .data into `text` and
reports data=0, which would under-report static RAM by the size of .data.

Every section with a non-zero load address must be named in FLASH/RAM/RESERVED below;
an unknown one is an error rather than a silently wrong total.

Device cells come from `results/logs/device/<board>_<model>.log` (a captured UART session)
parsed with firmware/parse_uart.py. Anything neither file provides is `PENDING DEVICE`. Only the
exact `<stem>.log` names are read: `loose/` (--tight-arena pass 1), `failed/`, `*.prev` and
`*.meta.json` beside them are never evidence.

    python3 bench/collect_static.py            # rewrite results/device.csv
    python3 bench/collect_static.py --selftest
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "firmware"))
import parse_uart  # noqa: E402  (repo-local, stdlib only)

PENDING = "PENDING DEVICE"
BOARDS = ("rp2040", "esp32s3", "esp32")   # esp32: original ESP32 (WROVER), no .size files; sizes from the board log
APP_MODELS = ("fall_cnn",)  # firmware/falldetect's model (results/falldetect*.csv), not a benchmark row
NOFUSE = "_nofuse"       # firmware/generated/<model>_nofuse -> model=<model>, fusion=off
COLS = ["board", "runtime", "model", "quant", "fusion", "planner", "n", "acc",
        "cycles_median", "us_median", "arena_bytes", "static_ram_bytes",
        "flash_bytes", "stack_bytes", "clock_hz",
        # harness_version=2 additions (PENDING DEVICE for a log from an older image)
        "correct", "us_run_medians", "out_hash", "stack_infer_bytes", "clock_measured_khz",
        "harness_version"]
# log key -> csv column (static_ram/flash deliberately absent: the size file wins)
FROM_LOG = {"n": "n_images", "acc": "accuracy", "cycles_median": "cycles_median",
            "us_median": "us_median", "stack_bytes": "stack_high_water_bytes",
            "clock_hz": "clock_hz", "correct": "correct", "us_run_medians": "us_run_medians",
            "out_hash": "out_hash", "stack_infer_bytes": "stack_infer_bytes",
            "clock_measured_khz": "clock_measured_khz", "harness_version": "harness_version"}
SECTION = re.compile(r"^(\.\S+)\s+(\d+)\s+(\d+)\s*$", re.M)
# `size -A` cannot distinguish .data from .bss by anything but its name, so classify by name.
# Only sections this repo has actually linked are listed. A new target's sections are an
# error naming the section, so they get classified deliberately instead of guessed at.
# rp2040 / bare-metal ARM
FLASH = {".boot2", ".text", ".rodata", ".binary_info"}
RAM = {".data", ".bss", ".ram_vector_table", ".uninitialized_data",
       ".tdata", ".tbss", ".scratch_x", ".scratch_y"}
INIT_IN_FLASH = {".data"}                  # counted in BOTH totals: image in flash, live in RAM
RESERVED = {".heap", ".stack_dummy", ".stack1_dummy"}   # RAM the link reserves; not
                                           # .data/.bss, excluded. .stack1_dummy is the
                                           # core1 stack the firmware/tflm link pulls in.
# esp32s3 / ESP-IDF v5.5 (results/sizes/README.md): with these sets flash_bytes equals
# `idf.py size` "Total image size" to the byte, and static_ram_bytes equals the ELF's
# (_data_end-_data_start)+(_bss_end-_bss_start) that main.c prints on the board. The *_dummy
# sections are linker address-space placeholders (.ext_ram.dummy alone is ~1 MB), not content.
# IRAM (.iram0.*) is real SRAM but code, so it is flash-side here, not static RAM.
FLASH |= {".rtc.text", ".rtc.force_fast", ".rtc.force_slow", ".iram0.vectors", ".iram0.text",
          ".flash.text", ".flash.appdesc", ".flash.rodata"}
RAM |= {".dram0.data", ".dram0.bss", ".noinit", ".rtc_noinit"}
INIT_IN_FLASH |= {".dram0.data"}
RESERVED |= {".dram0.dummy", ".flash_rodata_dummy", ".ext_ram.dummy", ".rtc_reserved",
             ".iram0.text_end", ".dram0.heap_start",
             ".iram0.data", ".iram0.bss"}   # IRAM-resident data: 0 B in every link here


def parse_size(text: str) -> dict[str, int]:
    """`size -A` (sysv) output -> {'flash_bytes':..., 'static_ram_bytes':...}."""
    flash = ram = 0
    seen = False
    for name, size_s, addr_s in SECTION.findall(text):
        size, addr = int(size_s), int(addr_s)
        if addr == 0:
            continue          # .debug_*, .comment, .ARM.attributes: not loaded
        seen = True
        if name in RESERVED:
            continue
        if name not in FLASH and name not in RAM:
            raise ValueError(f"unclassified allocated section {name!r}: add it to FLASH/RAM/RESERVED")
        if name in FLASH or name in INIT_IN_FLASH:
            flash += size
        if name in RAM:
            ram += size
    if not seen:
        raise ValueError("no allocated sections found: is this `size -A` (sysv) output?")
    return {"flash_bytes": flash, "static_ram_bytes": ram}


def split_fusion(dirname: str) -> tuple[str, str]:
    """`firmware/generated/` subdirectory name -> (model, fusion)."""
    return (dirname[:-len(NOFUSE)], "off") if dirname.endswith(NOFUSE) else (dirname, "on")


def size_stem(r: dict[str, str]) -> str:
    """Row -> the `<board>_<name>` stem of its .size / .log evidence files."""
    return f"{r['board']}_{r['model']}" + (NOFUSE if r["fusion"] == "off" else "")


def arena_bytes(model_dir: Path) -> str:
    m = re.search(r"#define\s+MODEL_ARENA_BYTES\s+(\d+)", (model_dir / "model.h").read_text())
    return m.group(1) if m else PENDING


def row(board: str, name: str, results: Path, generated: Path, runtime: str = "mcugrad") -> dict[str, str]:
    """`name` is the firmware/generated/ subdirectory (or the .tflite stem for tflm). For onnx2c
    it is the firmware/onnx2c/models/ subdirectory and `generated` is firmware/onnx2c/models."""
    sub = "" if runtime == "mcugrad" else runtime      # tflm inputs live one level down
    model, fusion = split_fusion(name) if runtime == "mcugrad" else (name, "on")
    r = dict.fromkeys(COLS, PENDING)
    # onnx2c compiles the same int8 graph as QDQ: int8 weights and activations, float32
    # arithmetic between Quantize/DequantizeLinear (bench/export_onnx.py)
    r.update(board=board, runtime=runtime, model=model,
             quant="int8_qdq" if runtime == "onnx2c" else "int8", fusion=fusion, planner="on")
    # mcugrad's arena is a #define in the generated header, onnx2c's (the sum of its static
    # tensor unions) likewise in its model.h shim; TFLM's is only knowable at run time
    # (interpreter.arena_used_bytes()), so its cell stays PENDING until a board has run.
    if runtime in ("mcugrad", "onnx2c"):
        r["arena_bytes"] = arena_bytes(generated / name)
    size_file = results / "sizes" / sub / f"{size_stem(r)}.size"
    if size_file.exists():
        r.update({k: str(v) for k, v in parse_size(size_file.read_text()).items()})
    log_file = results / "logs" / "device" / sub / f"{size_stem(r)}.log"
    if log_file.exists():
        kv = parse_uart.parse(log_file.read_text(errors="replace"))
        r.update({col: kv[key] for col, key in FROM_LOG.items() if key in kv})
        r["us_run_medians"] = r["us_run_medians"].replace(",", ";")   # one CSV cell
        if runtime != "mcugrad" and "arena_bytes" in kv:
            r["arena_bytes"] = kv["arena_bytes"]
        for col, key in (("static_ram_bytes", "static_ram_bytes"), ("flash_bytes", "flash_bytes")):
            if r[col] == PENDING and kv.get(key, "").isdigit():
                r[col] = kv[key]   # no size file: fall back to the linker symbols the board printed
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results",
                    help="results/ tree holding sizes/ and logs/device/ (default: %(default)s)")
    ap.add_argument("--generated", type=Path, default=ROOT / "firmware" / "generated",
                    help="codegen output; one row pair per subdir with a model.h "
                         "(default: %(default)s)")
    ap.add_argument("--tflm-models", type=Path, default=ROOT / "firmware" / "tflm" / "models",
                    help="bench/export_tflite.py output; one runtime=tflm and one tflm_ref row pair per .tflite "
                         "(default: %(default)s)")
    ap.add_argument("--onnx2c-models", type=Path, default=ROOT / "firmware" / "onnx2c" / "models",
                    help="bench/export_onnx.py output; one runtime=onnx2c row pair per subdir "
                         "with a model.h (default: %(default)s)")
    ap.add_argument("--out", type=Path, help="CSV to write (default: <results>/device.csv)")
    ap.add_argument("--selftest", action="store_true", help="check the section classifier and exit")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    models = sorted(p.name for p in a.generated.iterdir()
                    if (p / "model.h").exists() and p.name not in APP_MODELS)
    tflm_models = sorted(p.stem for p in a.tflm_models.glob("*.tflite")) if a.tflm_models.is_dir() else []
    rows = [row(b, m, a.results, a.generated) for b in BOARDS for m in models]
    rows += [row(b, m, a.results, a.generated, rt)
             for rt in ("tflm", "tflm_ref") for b in BOARDS for m in tflm_models]
    onnx2c_models = sorted(p.name for p in a.onnx2c_models.iterdir()
                           if (p / "model.h").exists()) if a.onnx2c_models.is_dir() else []
    rows += [row(b, m, a.results, a.onnx2c_models, "onnx2c") for b in BOARDS for m in onnx2c_models]
    out = a.out or a.results / "device.csv"
    lines = [",".join(COLS)] + [",".join(r[c] for c in COLS) for r in rows]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")
    print("\n".join(lines))


def selftest() -> None:
    sample = """bench.elf  :
section              size        addr
.boot2                256   268435456
.text               36404   268435712
.rodata            796800   268472120
.ram_vector_table     192   536870912
.data                3944   536871104
.bss                19704   536875056
.heap                2048   536894760
.stack_dummy         4096   537137152
.debug_info        215326           0
Total             1078770
"""
    got = parse_size(sample)
    assert got == {"flash_bytes": 256 + 36404 + 796800 + 3944,        # .data image included
                   "static_ram_bytes": 192 + 3944 + 19704}, got       # .heap/.stack excluded
    # the firmware/tflm link adds a core1 stack reservation; it must not land in static RAM
    assert parse_size(sample.replace(".stack_dummy", ".stack1_dummy")) == got
    try:
        parse_size(sample.replace(".bss ", ".weird"))
    except ValueError as e:
        assert "unclassified" in str(e), e
    else:
        raise AssertionError("unknown allocated section should be rejected")
    try:
        parse_size("text data bss\n 1 2 3\n")
    except ValueError:
        pass
    else:
        raise AssertionError("Berkeley-format output should be rejected")
    print("ok")


if __name__ == "__main__":
    main()
