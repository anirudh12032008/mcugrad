#!/usr/bin/env python3
"""Re-check the cheap M4 like-for-like invariants between the mcugrad, TFLM and onnx2c images.

    python3 bench/check_like_for_like.py        # one PASS/FAIL line per check; exit 1 on drift

Static text checks only (no toolchain): the compiler-flag evidence that needs a build tree is in
docs/VERIFY_M2_M4.md. Stdlib + the repo's own collect_static / parse_uart (for the key list).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "firmware")]
import collect_static  # noqa: E402
import parse_uart  # noqa: E402

FW = "firmware"
RP = [f"{FW}/rp2040", f"{FW}/tflm/rp2040", f"{FW}/onnx2c/rp2040"]
ESP = [f"{FW}/esp32s3", f"{FW}/tflm/esp32s3", f"{FW}/onnx2c/esp32s3"]
BENCH, TFLM = f"{FW}/common/bench_main.c", f"{FW}/tflm/common/tflm_main.cc"
# every file read below (tests/test_like_for_like.py copies exactly these into a temp tree)
INPUTS = ([f"{d}/CMakeLists.txt" for d in RP + ESP] + [f"{d}/main/CMakeLists.txt" for d in ESP]
          + [f"{d}/sdkconfig.defaults" for d in ESP] + [BENCH, TFLM])


def read(root: Path, rel: str) -> str:
    p = root / rel
    return p.read_text() if p.is_file() else ""


def agree(vals: dict[str, object]) -> tuple[bool, str]:
    """All values equal and none empty/missing -> (ok, the shared value or the per-image values)."""
    uniq = {repr(v) for v in vals.values()}
    ok = len(uniq) == 1 and all(vals.values())
    return ok, (next(iter(vals.values())) if ok else vals)


def check_rp2040(root: Path) -> tuple[bool, str]:
    t = {d: read(root, f"{d}/CMakeLists.txt") for d in RP}
    bt = {d: re.findall(r"if\(NOT CMAKE_BUILD_TYPE\)\s*set\(CMAKE_BUILD_TYPE (\w+)\)", s) for d, s in t.items()}
    ss = {d: re.findall(r"PICO_STACK_SIZE=(0x[0-9a-fA-F]+)", s) for d, s in t.items()}
    ok1, v1 = agree({d: tuple(v) for d, v in bt.items()})
    ok2, v2 = agree({d: tuple(v) for d, v in ss.items()})
    return ok1 and ok2, f"CMAKE_BUILD_TYPE default {v1}, PICO_STACK_SIZE {v2}"


def check_testset(root: Path) -> tuple[bool, str]:
    bad = []
    for d in RP + ESP:
        text = read(root, f"{d}/CMakeLists.txt") + read(root, f"{d}/main/CMakeLists.txt")
        refs = re.findall(r"\$\{(\w+)\}/testset\.c", text)
        if not refs:
            bad.append(f"{d}: no <dir>/testset.c in sources")
            continue
        if d in (f"{FW}/rp2040", f"{FW}/esp32s3"):   # mcugrad: model.c and testset.c share one dir var
            if f"${{{refs[0]}}}/model.c" not in text:
                bad.append(f"{d}: model.c and testset.c come from different dirs")
            continue
        dflt = re.search(rf'set\({refs[0]}\s+"([^"]*)"', text)   # baselines: dir var defaults to generated/<model>
        if not dflt or "generated/" not in dflt.group(1):
            bad.append(f"{d}: {refs[0]} does not default to firmware/generated/<model>")
    return not bad, "; ".join(bad) or f"{len(RP + ESP)} images compile <generated dir>/testset.c"


def check_sdkconfig(root: Path) -> tuple[bool, str]:
    pat = re.compile(r"^(CONFIG_COMPILER_OPTIMIZATION_\w+|CONFIG_ESP_MAIN_TASK_STACK_SIZE|"
                     r"CONFIG_ESP_CONSOLE_UART_BAUDRATE|CONFIG_ESPTOOLPY_FLASHSIZE)=(.*)$", re.M)
    cfg = {d: tuple(sorted(pat.findall(read(root, f"{d}/sdkconfig.defaults")))) for d in ESP}
    ok, v = agree(cfg)
    if not ok:
        return False, str(v)
    if ("CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE", "y") not in v:   # SPEC 3.4: NDEBUG
        return False, "CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y missing"
    return True, f"{len(v)} keys identical ({', '.join(k for k, _ in v)})"


def check_esp_o3(root: Path) -> tuple[bool, str]:
    """mcugrad and onnx2c main components add -O3 after IDF's -O2 (esp-tflite-micro forces -O3)."""
    pat = re.compile(r"target_compile_options\(\$\{COMPONENT_LIB\}\s+PRIVATE[^)]*\s-O3[\s)]")
    bad = [d for d in (f"{FW}/esp32s3", f"{FW}/onnx2c/esp32s3")
           if not pat.search(re.sub(r"#.*", "", read(root, f"{d}/CMakeLists.txt")
                                    + read(root, f"{d}/main/CMakeLists.txt")))]
    return not bad, f"no -O3 on the main component: {bad}" if bad else "-O3 on both main components"


def check_runs(root: Path) -> tuple[bool, str]:
    pat = r"#ifndef BENCH_RUNS\s*#define BENCH_RUNS\s+(\d+)"
    ok, v = agree({f: re.findall(pat, read(root, f)) for f in (BENCH, TFLM)})
    return ok, f"BENCH_RUNS default {v}"


def keys(text: str) -> set[str]:
    """MCUGRAD_RESULT keys a file prints; `%s_x` (stats()) expands over its two callers."""
    out = set()
    for pre, k in re.findall(r"MCUGRAD_RESULT (%s_)?(\w+)=", re.sub(r"/\*.*?\*/", "", text, flags=re.S)):
        out |= {f"{s}_{k}" for s in ("cycles", "us")} if pre else {k}
    return out


def check_keys(root: Path) -> tuple[bool, str]:
    a, b = keys(read(root, BENCH)), keys(read(root, TFLM))
    needed = set(collect_static.FROM_LOG.values()) | {k for _, k in parse_uart.COLS}
    missing = sorted(needed - (a & b))
    only_a, only_b = sorted(a - b), sorted(b - a)
    msg = f"bench-only {only_a}, tflm-only {only_b}"
    if missing:
        msg += f"; consumed by parse_uart/collect_static but not printed by both: {missing}"
    return not missing and not only_a, msg


CHECKS = [("a rp2040 build type + stack", check_rp2040), ("b shared testset.c", check_testset),
          ("c esp32s3 sdkconfig", check_sdkconfig), ("d BENCH_RUNS", check_runs),
          ("e MCUGRAD_RESULT keys", check_keys), ("f esp32s3 -O3", check_esp_o3)]


def run(root: Path = ROOT) -> list[tuple[str, bool, str]]:
    return [(name, *fn(root)) for name, fn in CHECKS]


def main() -> int:
    res = run()
    for name, ok, msg in res:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}")
    return 0 if all(ok for _, ok, _ in res) else 1


if __name__ == "__main__":
    sys.exit(main())
