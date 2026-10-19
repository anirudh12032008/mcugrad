"""A captured UART log (results/logs/device/...) must turn into the timing/accuracy cells of
device.csv through bench/collect_static.py + firmware/parse_uart.py, and anything absent must stay
PENDING DEVICE. The synthetic log is built from the printf formats of firmware/common/bench_main.c
(one line per bench_print) so the test breaks if the parser and the firmware drift apart."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
collect_static = importlib.import_module("collect_static")
PENDING = collect_static.PENDING


CLOCK_HZ = {"rp2040": 125000000, "esp32s3": 240000000}
QUANT = {"mcugrad": "int8_pc", "tflm": "int8_pc", "tflm_ref": "int8_pc", "onnx2c": "int8_qdq"}


def synthetic_log(board: str, model: str, runs: int = 5, n: int = 4, correct: int = 3, *,
                  runtime: str = "mcugrad", overrides: dict | None = None,
                  drop: tuple[str, ...] = ()) -> str:
    """Mirror of mcugrad_bench_run() at harness_version=2: 'MCUGRAD_RESULT %s=%s\\n' lines,
    run_medians as 'a,b,c'. The harness-v1 keys keep their order; the v2 additions come last
    (before MCUGRAD_DONE). `overrides` replaces a value, `drop` removes a key."""
    acc = correct * 10000 // n
    kv = [("board", board), ("model", model), ("quant", QUANT[runtime]),
          ("clock_hz", CLOCK_HZ[board]),
          ("runs", runs), ("n_images", n), ("correct", correct),
          ("accuracy", f"{acc // 10000}.{acc % 10000:04d}"),
          ("cycles_min", 100), ("cycles_mean", 110), ("cycles_max", 125),
          ("cycles_run_medians", ",".join(["1000"] * runs)), ("cycles_median", 1000),
          ("us_min", 8), ("us_mean", 8), ("us_max", 9),
          ("us_run_medians", ",".join(["8"] * runs)), ("us_median", 8),
          ("arena_bytes", 7840), ("stack_high_water_bytes", 560), ("static_ram_bytes", 23880),
          ("flash_bytes", "SEE_IDF_SIZE"),
          # harness_version=2 additions
          # real formats: firmware prints marker_pin=GP15|GPIO4 and out_hash=%08lx (no 0x)
          ("harness_version", 2), ("marker_pin", "GP15" if board == "rp2040" else "GPIO4"),
          ("out_hash", "1b2c3d4e"), ("out_hash_runs_equal", 1),
          ("stack_infer_bytes", 412), ("clock_measured_khz", CLOCK_HZ[board] // 1000)]
    if runtime in ("tflm", "tflm_ref"):
        kv += [("runtime", "tflm"), ("tflm_kernels", "reference" if runtime == "tflm_ref"
                                     else "optimized"), ("arena_capacity_bytes", 8192)]
    body = "".join(f"MCUGRAD_RESULT {k}={(overrides or {}).get(k, v)}\n"
                   for k, v in kv if k not in drop)
    return "noise before reset\nMCUGRAD_BEGIN\n" + body + "MCUGRAD_DONE\n"


def make_tree(tmp_path: Path, board: str, model: str, log: str | None) -> tuple[Path, Path]:
    gen = tmp_path / "generated"
    (gen / model).mkdir(parents=True)
    (gen / model / "model.h").write_text("#define MODEL_ARENA_BYTES 7840\n")
    res = tmp_path / "results"
    (res / "logs" / "device").mkdir(parents=True)
    if log is not None:
        (res / "logs" / "device" / f"{board}_{model}.log").write_text(log)
    return res, gen


def test_log_fills_timing_and_accuracy_cells(tmp_path):
    res, gen = make_tree(tmp_path, "rp2040", "mnist_cnn", synthetic_log("rp2040", "mnist_cnn"))
    r = collect_static.row("rp2040", "mnist_cnn", res, gen)
    assert (r["n"], r["acc"], r["cycles_median"], r["us_median"]) == ("4", "0.7500", "1000", "8")
    assert (r["stack_bytes"], r["clock_hz"], r["arena_bytes"]) == ("560", "125000000", "7840")
    # no .size file: static RAM falls back to the board's linker symbols, flash stays PENDING
    # because the log says SEE_IDF_SIZE (not a number)
    assert r["static_ram_bytes"] == "23880" and r["flash_bytes"] == PENDING
    # harness_version=2 columns, appended after clock_hz; run medians are joined with ';'
    assert (r["correct"], r["us_run_medians"]) == ("3", "8;8;8;8;8")
    assert (r["out_hash"], r["stack_infer_bytes"]) == ("1b2c3d4e", "412")
    assert (r["clock_measured_khz"], r["harness_version"]) == ("125000", "2")
    assert collect_static.COLS[-6:] == ["correct", "us_run_medians", "out_hash",
                                        "stack_infer_bytes", "clock_measured_khz",
                                        "harness_version"]


def test_missing_log_stays_pending(tmp_path):
    res, gen = make_tree(tmp_path, "rp2040", "mnist_cnn", None)
    r = collect_static.row("rp2040", "mnist_cnn", res, gen)
    for col in ("n", "acc", "cycles_median", "us_median", "stack_bytes", "clock_hz",
                "correct", "us_run_medians", "out_hash", "stack_infer_bytes",
                "clock_measured_khz", "harness_version"):
        assert r[col] == PENDING, col


def test_old_harness_log_leaves_new_columns_pending(tmp_path):
    log = synthetic_log("rp2040", "mnist_cnn", drop=("harness_version", "out_hash",
                                                      "stack_infer_bytes", "clock_measured_khz"))
    res, gen = make_tree(tmp_path, "rp2040", "mnist_cnn", log)
    r = collect_static.row("rp2040", "mnist_cnn", res, gen)
    assert r["us_median"] == "8"
    for col in ("out_hash", "stack_infer_bytes", "clock_measured_khz", "harness_version"):
        assert r[col] == PENDING, col


def test_loose_pass_log_is_never_read(tmp_path):
    """--tight-arena pass 1 lands in logs/device/<rt>/loose/; only the canonical path is evidence."""
    res, gen = make_tree(tmp_path, "rp2040", "mnist_cnn", None)
    loose = res / "logs" / "device" / "tflm" / "loose"
    loose.mkdir(parents=True)
    (loose / "rp2040_mnist_cnn.log").write_text(synthetic_log("rp2040", "mnist_cnn",
                                                              runtime="tflm"))
    r = collect_static.row("rp2040", "mnist_cnn", res, gen, "tflm")
    assert r["us_median"] == PENDING and r["arena_bytes"] == PENDING
