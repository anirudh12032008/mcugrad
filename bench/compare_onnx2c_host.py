#!/usr/bin/env python3
"""onnx2c baseline: per-image host cross-check of onnx2c's C against mcugrad's generated C.

    python3 bench/compare_onnx2c_host.py [model ...]

Both sides read the images parsed out of `firmware/generated/<model>/testset.c` (the file every
firmware build compiles; bench/compare_tflm_host.load_testset):

  onnx2c side   firmware/onnx2c/models/<model>/model.c (which #includes onnx2c.c), built with
                `cc -O2 -std=c99 -shared -fPIC ... -lm` and called through ctypes.
  mcugrad side  firmware/generated/<model>/host_build/libmodel (bit-exact with the int8
                simulator, results/host_bitexact.csv), exactly as bench/compare_tflm_host.py.

Reports argmax agreement, images with identical int8 logit vectors, differing logit elements
and top-1 correct counts into results/logs/host/onnx2c_vs_mcugrad_<model>.log. Unlike the TFLM
check this is NOT expected to be bit-exact: the QDQ graph onnx2c compiles requantises in float32
(bench/export_onnx.py), so the exit status is 0 whatever the logit agreement.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.compare_tflm_host import GEN, LOGS, load_testset  # noqa: E402
from mcugrad.codegen.hosttest import compile_and_load, run_c  # noqa: E402

MODELS = ROOT / "firmware" / "onnx2c" / "models"
CFLAGS = ["-O2", "-std=c99", "-Wall", "-Wextra", "-pedantic", "-shared", "-fPIC"]


def onnx2c_lib(model: str):
    out = Path(os.environ.get("TMPDIR", "/tmp")) / f"libonnx2c_{model}.so"
    subprocess.run(["cc", *CFLAGS, "model.c", "-o", str(out), "-lm"], cwd=MODELS / model,
                   check=True)
    lib = ctypes.CDLL(str(out))
    lib.model_run.restype = None
    lib.model_run.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8)]
    h = (MODELS / model / "model.h").read_text()   # hosttest.run_c reads these two
    lib.model_input_bytes, lib.model_output_bytes = (
        int(re.search(rf"#define\s+MODEL_{k}_BYTES\s+(\d+)", h).group(1)) for k in ("INPUT", "OUTPUT"))
    return lib


def compare(model: str) -> dict[str, int | str]:
    imgs, labels = load_testset(model)
    d = GEN / model
    mc = compile_and_load({f: (d / f).read_text() for f in ("model.h", "model.c")},
                          str(d / "host_build"))
    ox = onnx2c_lib(model)
    agree = same = mc_ok = ox_ok = diff = max_abs = 0
    for x, lab in zip(imgs, labels):
        a, b = list(run_c(mc, x)), list(run_c(ox, x))
        pa, pb = (max(range(len(y)), key=y.__getitem__) for y in (a, b))
        agree += pa == pb
        same += a == b
        mc_ok += pa == lab
        ox_ok += pb == lab
        for u, v in zip(a, b):
            if u != v:
                diff += 1
                max_abs = max(max_abs, abs(u - v))
    n, w = len(imgs), len(a)
    return {"model": model, "n": n, "argmax_agree": f"{agree}/{n}",
            "identical_images": f"{same}/{n}", "differing_elements": f"{diff}/{n * w}",
            "max_abs_diff": max_abs, "mcugrad_correct": mc_ok, "onnx2c_correct": ox_ok}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=["mnist_cnn", "cifar_mobilenet"])
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    for model in a.models:
        line = " ".join(f"{k}={v}" for k, v in compare(model).items())
        print(line)
        (LOGS / f"onnx2c_vs_mcugrad_{model}.log").write_text(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
