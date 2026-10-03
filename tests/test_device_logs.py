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


def synthetic_log(board: str, model: str, runs: int = 5, n: int = 4, correct: int = 3) -> str:
    """Mirror of mcugrad_bench_run(): 'MCUGRAD_RESULT %s=%s\\n' lines, run_medians as 'a,b,c'."""
    acc = correct * 10000 // n
    kv = [("board", board), ("model", model), ("quant", "int8"), ("clock_hz", "125000000"),
          ("runs", runs), ("n_images", n), ("correct", correct),
          ("accuracy", f"{acc // 10000}.{acc % 10000:04d}"),
          ("cycles_min", 100), ("cycles_mean", 110), ("cycles_max", 125),
          ("cycles_run_medians", ",".join(["1000"] * runs)), ("cycles_median", 1000),
          ("us_min", 8), ("us_mean", 8), ("us_max", 9),
          ("us_run_medians", ",".join(["8"] * runs)), ("us_median", 8),
          ("arena_bytes", 7840), ("stack_high_water_bytes", 560), ("static_ram_bytes", 23880),
          ("flash_bytes", "SEE_IDF_SIZE")]
    body = "".join(f"MCUGRAD_RESULT {k}={v}\n" for k, v in kv)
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


def test_missing_log_stays_pending(tmp_path):
    res, gen = make_tree(tmp_path, "rp2040", "mnist_cnn", None)
    r = collect_static.row("rp2040", "mnist_cnn", res, gen)
    for col in ("n", "acc", "cycles_median", "us_median", "stack_bytes", "clock_hz"):
        assert r[col] == PENDING, col
