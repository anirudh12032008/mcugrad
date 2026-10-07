"""M5: post-training int8 quantization of a trained model, measured on the real test set.

Run: python3 bench/bench_quant.py [--model mnist_cnn|cifar_mobilenet|fall_cnn] [--n N] [--calib 512] [--procs N]
Writes/merges results/quant.csv (schema: results/schema.md#quantcsv): rows for the model being
run are replaced, rows for every other model are carried over untouched. The test-set size is
not a CSV column (schema is fixed); it is recorded per model in results/MILESTONE_5.md.

fp32 accuracy goes through the IR interpreter on the fp32 C kernels (`use_c=True`, ~8 ms/image
vs ~320 ms/image in pure Python), still sharded over a multiprocessing pool because there are
1 + 2*14 fp32 passes over the test set. Opting in is safe for this script: the C and Python
interpreter paths differ only in f32 rounding order (max |diff| 7.6e-6 on logits reaching 30)
and no argmax moves on the 1000-image check, so every number here is accuracy, not bit-identity.
int8 accuracy goes through the bit-exact simulator with the C kernels when they build,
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
from mcugrad.data import cifar10, mnist, to_float_batches  # noqa: E402
from mcugrad.data import sisfall as sf  # noqa: E402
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
CSV_PATH = ROOT / "results" / "quant.csv"
COLUMNS = ["model", "dataset", "scheme", "calib_n", "fp32_acc", "int8_acc", "layer", "per_layer_acc_drop"]

# NORM values are the same as bench/train.py NORM[dataset]; shape is the batch-1 trace input.
MODELS = {
    "mnist_cnn": {"dataset": "mnist", "load": mnist, "build": models.mnist_cnn, "layout": "NCHW",
                  "norm": (0.1307, 0.3081), "shape": (1, 1, 28, 28), "weights": "mnist-sgd-s0.mcg"},
    "cifar_mobilenet": {"dataset": "cifar10", "load": cifar10, "build": models.cifar_mobilenet,
                        "layout": "NHWC", "norm": (0.4734, 0.2516), "shape": (1, 32, 32, 3),
                        "weights": "cifar10-sgd-s0.mcg"},
    "fall_cnn": {"dataset": "sisfall", "load": sf.sisfall, "build": models.fall_cnn,
                 "layout": "NHWC", "norm": sf.NORM, "shape": (1, 1, sf.WINDOW, 3),
                 "weights": "fall_cnn-sgd-s0.mcg"},
}


def argmax_hits(flat, n: int, c: int, labels) -> int:
    return sum(max(range(c), key=lambda j: flat[r * c + j]) == lab for r, lab in enumerate(labels))


def _fp32_chunk(args) -> int:
    g, batch = args
    flat, shape, labels = batch
    out, oshape = interp.run(g, {g.inputs[0]: (flat, shape)}, use_c=True)[g.outputs[0]]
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


def merge_csv(path: Path, model: str, new_rows: list[list]) -> None:
    """Rewrite `path` from (existing rows of other models) + `new_rows`. Other models' rows are
    carried through verbatim, so a cifar run never perturbs the mnist numbers."""
    keep = []
    if path.exists():
        with path.open(newline="") as f:
            keep = [r for r in csv.DictReader(f) if r["model"] != model]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in keep:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
        w.writerows(new_rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=sorted(MODELS), default="mnist_cnn")
    p.add_argument("--n", type=int, default=10000, help="test images")
    p.add_argument("--calib", type=int, default=512, help="calibration images from the train split")
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--procs", type=int, default=None, help="fp32 interpreter workers (default: cpu count)")
    p.add_argument("--skip-sensitivity", action="store_true",
                   help="only the layer=all rows (no per-layer weight-only sweep); per-layer rows of "
                        "this model already in the CSV are dropped, so re-run without it to restore them")
    a = p.parse_args(argv)
    t0 = time.monotonic()
    cfg = MODELS[a.model]
    layout, norm = cfg["layout"], cfg["norm"]
    weights = ROOT / "results" / "weights" / cfg["weights"]

    m = cfg["build"](layout=layout)
    meta = io.load_module(str(weights), models.State(m))
    m.eval()
    x0 = Tensor(array("f", [0.0] * prod(cfg["shape"])), cfg["shape"], layout=layout)
    g = optimize(trace(m, x0))
    print(f"model={a.model} weights={weights.name} git={meta['git'][:7]} "
          f"val_acc(train log)={meta['val_acc']} nodes={[n.op for n in g.nodes]}")

    tr_images, tr_labels = cfg["load"](split="train")
    te_images, te_labels = cfg["load"](split="test")
    calib = to_float_batches(tr_images[:a.calib], tr_labels[:a.calib], 64, layout, norm)
    ranges = collect_ranges(g, ({g.inputs[0]: (f, s)} for f, s, _ in calib), a.calib, use_c=True)
    test = list(to_float_batches(te_images[:a.n], te_labels[:a.n], a.batch, layout, norm))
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
            if a.skip_sensitivity:
                continue
            sens = layer_sensitivity(g, ranges, lambda gg: fp32_acc(gg, test, pool), per_channel=pc)
            for layer, acc in sens.items():
                print(f"  {layer}: only-this-layer acc={acc:.4f} drop={base - acc:+.4f} "
                      f"({time.monotonic() - t0:.0f}s)")
                rows.append([scheme, base, acc8, layer, base - acc])

    merge_csv(CSV_PATH, a.model, [
        {"model": a.model, "dataset": cfg["dataset"], "scheme": scheme, "calib_n": a.calib,
         "fp32_acc": f"{fp:.4f}", "int8_acc": f"{i8:.4f}", "layer": layer,
         "per_layer_acc_drop": f"{drop:.4f}"}
        for scheme, fp, i8, layer, drop in rows])
    print(f"wrote {CSV_PATH} (n={n}) in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
