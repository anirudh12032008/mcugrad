#!/usr/bin/env python3
"""M8: per-image host cross-check of TFLite Micro against mcugrad's generated C.

    TFLM_ROOT=~/tflite-micro python3 bench/compare_tflm_host.py [model ...]

Both runtimes read the *same* file — `firmware/generated/<model>/testset.c`, the quantised
int8 images `mcugrad.codegen.emit_testset` wrote — so agreement is over identical input by
construction:

  TFLM side     firmware/tflm/build_host.sh <model> -DTFLM_DUMP_ARGMAX, run; each image prints
                `MCUGRAD_ARGMAX <i> <pred> <label> <logits...>`.
  mcugrad side  firmware/generated/<model>/host_build/libmodel.{dylib,so} (the M6 host build,
                `cc -O2 -std=c99 -Wall -Wextra -pedantic -Werror`) called through ctypes on
                the images parsed out of that same testset.c.

Reports argmax agreement, images with byte-identical int8 logit vectors, and differing logit
elements. Writes results/logs/host/tflm_vs_mcugrad_<model>.log. Stdlib only (plus this repo).
Exit status is non-zero if any logit element differs.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcugrad.codegen.hosttest import compile_and_load, run_c  # noqa: E402

GEN = ROOT / "firmware" / "generated"
LOGS = ROOT / "results" / "logs" / "host"
ARGMAX = re.compile(r"^MCUGRAD_ARGMAX (\d+) (-?\d+) (-?\d+)((?: -?\d+)+)$", re.M)
INT = re.compile(r"-?\d+")


def load_testset(model: str) -> tuple[list[array], list[int]]:
    """The exact int8 images/labels the firmware compiles, parsed from the generated C."""
    d = GEN / model
    n = int(re.search(r"#define\s+TESTSET_N\s+(\d+)", (d / "testset.h").read_text()).group(1))
    w = int(re.search(r"#define\s+MODEL_INPUT_BYTES\s+(\d+)", (d / "model.h").read_text()).group(1))
    text = (d / "testset.c").read_text()

    def body(start: str, end: int | None = None) -> str:
        """the {...} initialiser of `start`, without the type names around it (`int8_t` has a digit)"""
        seg = text[text.index(start) : end]
        return seg[seg.index("{") : seg.rindex("}")]

    labels_at = text.index("testset_labels")
    flat = [int(v) for v in INT.findall(body("testset_images", labels_at))]
    if len(flat) != n * w:
        raise ValueError(f"{d}/testset.c: {len(flat)} values, expected {n}*{w}")
    labels = [int(v) for v in INT.findall(body("testset_labels"))]
    if len(labels) != n:
        raise ValueError(f"{d}/testset.c: {len(labels)} labels, expected {n}")
    return [array("b", flat[i * w : (i + 1) * w]) for i in range(n)], labels


def tflm_log(model: str, tflm_root: str, rebuild: bool = True) -> str:
    """Build (with -DTFLM_DUMP_ARGMAX) and run the host TFLM benchmark; return its stdout."""
    out = os.environ.get("TMPDIR", "/tmp")
    binary = Path(out) / f"bench_tflm_{model}"
    if rebuild:
        subprocess.run([str(ROOT / "firmware" / "tflm" / "build_host.sh"), model,
                        "-DTFLM_DUMP_ARGMAX"],
                       cwd=ROOT, check=True,
                       env={**os.environ, "TFLM_ROOT": tflm_root, "OUT": out})
    return subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout


def parse_argmax(log: str) -> dict[int, tuple[int, int, list[int]]]:
    return {int(i): (int(pred), int(lab), [int(v) for v in logits.split()])
            for i, pred, lab, logits in ARGMAX.findall(log)}


def compare(model: str, tflm_root: str, rebuild: bool = True) -> dict[str, int | str]:
    imgs, labels = load_testset(model)
    d = GEN / model
    lib = compile_and_load({f: (d / f).read_text() for f in ("model.h", "model.c")},
                           str(d / "host_build"))
    tflm = parse_argmax(tflm_log(model, tflm_root, rebuild))
    if sorted(tflm) != list(range(len(imgs))):
        raise ValueError(f"{model}: TFLM dumped {len(tflm)} images, test set has {len(imgs)}")

    agree = same = mc_correct = tf_correct = 0
    diff_elems = 0
    max_abs = 0
    details: list[str] = []
    for i, (x, lab) in enumerate(zip(imgs, labels)):
        y = list(run_c(lib, x))
        pred = max(range(len(y)), key=y.__getitem__)
        tf_pred, tf_lab, tf_y = tflm[i]
        if tf_lab != lab:
            raise ValueError(f"{model} image {i}: label {tf_lab} (TFLM) != {lab} (testset.c)")
        agree += pred == tf_pred
        same += y == tf_y
        mc_correct += pred == lab
        tf_correct += tf_pred == lab
        for k, (a, b) in enumerate(zip(y, tf_y)):
            if a != b:
                diff_elems += 1
                max_abs = max(max_abs, abs(a - b))
                if len(details) < 40:
                    details.append(f"  img={i} logit={k} mcugrad={a} tflm={b}")
    n, w = len(imgs), len(y)
    return {"model": model, "n": n, "argmax_agree": f"{agree}/{n}",
            "identical_images": f"{same}/{n}", "differing_elements": f"{diff_elems}/{n * w}",
            "max_abs_diff": max_abs, "mcugrad_correct": mc_correct, "tflm_correct": tf_correct,
            "_details": "\n".join(details)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=["mnist_cnn", "cifar_mobilenet"],
                    help="generated model directories to compare (default: %(default)s)")
    ap.add_argument("--tflm-root", default=os.environ.get("TFLM_ROOT", str(Path.home() / "tflite-micro")),
                    help="tflite-micro checkout with microlite built (default: %(default)s)")
    ap.add_argument("--no-rebuild", action="store_true",
                    help="reuse $TMPDIR/bench_tflm_<model> instead of rebuilding it")
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    bad = 0
    for model in a.models:
        r = compare(model, a.tflm_root, rebuild=not a.no_rebuild)
        details = r.pop("_details")
        line = " ".join(f"{k}={v}" for k, v in r.items())
        print(line)
        if details:
            print(details)
        (LOGS / f"tflm_vs_mcugrad_{model}.log").write_text(
            line + ("\n" + details if details else "") + "\n")
        bad += int(str(r["differing_elements"]).split("/")[0])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
