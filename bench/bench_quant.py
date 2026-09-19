"""M5: post-training int8 quantization of the trained MNIST CNN, measured on the real test set.

Run: python3 bench/bench_quant.py [--n 10000] [--calib 512] [--procs N]
Writes results/quant.csv (schema: results/schema.md#quantcsv).

fp32 accuracy goes through the pure-Python IR interpreter (~60 ms/image on one core), so the
fp32 evaluations (baseline + one per layer per scheme) are sharded over a multiprocessing
pool. int8 accuracy goes through the bit-exact simulator with the C kernels when they build,
else the Python mirror (identical bytes, ~10x slower).
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import sys
import time
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcugrad import io, models  # noqa: E402
from mcugrad.data import mnist, to_float_batches  # noqa: E402
from mcugrad.ir import interp  # noqa: E402
from mcugrad.ir.nodes import prod  # noqa: E402
from mcugrad.ir.passes import optimize  # noqa: E402
from mcugrad.ir.trace import trace  # noqa: E402
from mcugrad.quant import (  # noqa: E402
    collect_ranges,
    int8ops,
    layer_sensitivity,
    quantize,
    quantize_input,
    run_int8,
)
from mcugrad.tensor import Tensor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "results" / "weights" / "mnist-sgd-s0.mcg"
CSV_PATH = ROOT / "results" / "quant.csv"
NORM = (0.1307, 0.3081)  # same as bench/train.py NORM["mnist"]
COLUMNS = ["model", "dataset", "scheme", "calib_n", "fp32_acc", "int8_acc", "layer", "per_layer_acc_drop"]


def argmax_hits(flat, n: int, c: int, labels) -> int:
    return sum(max(range(c), key=lambda j: flat[r * c + j]) == lab for r, lab in enumerate(labels))


def _fp32_chunk(args) -> int:
    g, batch = args
    flat, shape, labels = batch
    out, oshape = interp.run(g, {g.inputs[0]: (flat, shape)})[g.outputs[0]]
    return argmax_hits(out, oshape[0], oshape[1], labels)


def fp32_acc(g, batches, pool) -> float:
    hits = sum(pool.imap_unordered(_fp32_chunk, ((g, b) for b in batches)))
    return hits / sum(len(b[2]) for b in batches)


def int8_acc(gq, batches, ops) -> float:
    q = gq.values[gq.inputs[0]].quant
    scale, zp = q["scale"][0], q["zero_point"][0]
    x, y = gq.inputs[0], gq.outputs[0]
    xshape = tuple(gq.values[x].shape)  # sim runs the graph's static batch-1 shapes: one image per call
    k, c = prod(xshape), gq.values[y].shape[-1]
    hits = 0
    for flat, _, labels in batches:
        for r, lab in enumerate(labels):
            xq = quantize_input(flat[r * k:(r + 1) * k], scale, zp)
            out = run_int8(gq, {x: (xq, xshape)}, ops=ops)[y]
            hits += argmax_hits(out, 1, c, [lab])
    return hits / sum(len(b[2]) for b in batches)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000, help="test images (max 10000)")
    p.add_argument("--calib", type=int, default=512, help="calibration images from the train split")
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--procs", type=int, default=None, help="fp32 interpreter workers (default: cpu count)")
    a = p.parse_args(argv)
    t0 = time.monotonic()

    m = models.mnist_cnn()
    meta = io.load_module(str(WEIGHTS), models.State(m))
    g = optimize(trace(m, Tensor(array("f", [0.0] * 784), (1, 1, 28, 28), layout="NCHW")))
    print(f"weights={WEIGHTS.name} git={meta['git'][:7]} val_acc(train log)={meta['val_acc']} "
          f"nodes={[n.op for n in g.nodes]}")

    tr_images, tr_labels = mnist(split="train")
    te_images, te_labels = mnist(split="test")
    calib = to_float_batches(tr_images[:a.calib], tr_labels[:a.calib], 64, "NCHW", NORM)
    ranges = collect_ranges(g, ({"x": (f, s)} for f, s, _ in calib), a.calib)
    test = list(to_float_batches(te_images[:a.n], te_labels[:a.n], a.batch, "NCHW", NORM))
    n = sum(len(b[2]) for b in test)
    print(f"calibrated on {a.calib} train images in {time.monotonic() - t0:.0f}s; test n={n}")

    try:
        ops = int8ops.load_c()
        print("int8: C kernels")
    except Exception as e:  # noqa: BLE001 - fall back to the bit-identical Python mirror
        ops = int8ops
        print(f"int8: Python mirror (C build failed: {e})")

    rows = []
    with mp.Pool(a.procs) as pool:
        base = fp32_acc(g, test, pool)
        print(f"fp32 acc={base:.4f} ({time.monotonic() - t0:.0f}s)")
        for scheme, pc in (("per_channel", True), ("per_tensor", False)):
            gq = quantize(g, ranges, per_channel=pc)
            acc8 = int8_acc(gq, test, ops)
            print(f"{scheme}: int8 acc={acc8:.4f} ({time.monotonic() - t0:.0f}s)")
            rows.append([scheme, base, acc8, "all", base - acc8])
            sens = layer_sensitivity(g, ranges, lambda gg: fp32_acc(gg, test, pool), per_channel=pc)
            for layer, acc in sens.items():
                print(f"  {layer}: only-this-layer acc={acc:.4f} drop={base - acc:+.4f}")
                rows.append([scheme, base, acc8, layer, base - acc])

    with open(CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for scheme, fp, i8, layer, drop in rows:
            w.writerow(["mnist_cnn", "mnist", scheme, a.calib, f"{fp:.4f}", f"{i8:.4f}", layer, f"{drop:.4f}"])
    print(f"wrote {CSV_PATH} (n={n}) in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
