#!/usr/bin/env python3
"""M6: emit C99 for the trained int8 mnist_cnn and cifar_mobilenet (+ a random-init cifar_mobilenet
for kernel coverage), prove host bit-exactness.

    python3 bench/bench_codegen.py [--n 1000] [--calib 512] [--emit-n 400] [--fusion both]

Pipeline per model: load .mcg -> trace -> optimize -> collect_ranges -> quantize(per_channel)
-> emit model.[ch] + testset.[ch] into firmware/generated/<name>/ -> cc -Werror -> compare every
image byte-for-byte against mcugrad.quant.sim.run_int8. Writes results/host_bitexact.csv and
results/codegen.csv.
numpy is used only via mcugrad.data (raw uint8 images), as allowed under bench/.

`--fusion` picks which pipeline to emit: `on` (the default `passes.PIPELINE`), `off` (the same
pipeline with `ir.passes.fuse` removed, emitted into `firmware/generated/<model>_nofuse/`), or
`both`. The fusion-off graph keeps bare `conv2d`/`matmul` plus `bias_add`/`relu`, which quantize
turns into conv/matmul with a zero int32 bias and per-channel `affine` nodes -- one extra requant
per unfused node, whose accuracy cost is printed as `int8_acc` on the same images as the fused
model (mcugrad/quant/QUANT.md, results/ABLATIONS.md).

`--n` (host verification) and `--emit-n` (images baked into testset.c, i.e. flash) are separate
because cifar_mobilenet's test set does not fit either board: 1000 x 3072 B = 3,072,000 B of
`const` overflows the RP2040's 2 MB flash (`region 'FLASH' overflowed by 1071796 bytes`,
results/MILESTONE_7.md) and the ESP32-S3's 1,536,000 B single-app-large partition
(`app partition is too small for binary`, results/notes/esp32s3_build.md). 400 x 3072 B =
1,228,800 B fits both. Verification is unaffected: it runs over all `--n` images in memory.
mnist_cnn's 1000 x 784 B has always fitted and stays at 1000.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mcugrad  # noqa: E402
from mcugrad import io, models  # noqa: E402
from mcugrad.codegen import emit, emit_testset, plan_graph  # noqa: E402
from mcugrad.codegen.hosttest import compile_and_load, run_c, write_bitexact_csv  # noqa: E402
from mcugrad.data import cifar10, mnist, to_float_batches  # noqa: E402
from mcugrad.data import sisfall as sf  # noqa: E402
from mcugrad.ir.passes import PIPELINE, fuse, optimize  # noqa: E402
from mcugrad.ir.trace import trace  # noqa: E402
from mcugrad.planner import lower_bound  # noqa: E402
from mcugrad.quant import collect_ranges, quantize, quantize_input, run_int8  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "firmware", "generated")
CSV = os.path.join(ROOT, "results", "host_bitexact.csv")
CODEGEN_CSV = os.path.join(ROOT, "results", "codegen.csv")
CODEGEN_COLS = ["model", "fusion", "n", "testset_n", "mismatches", "int8_acc", "arena",
                "lower_bound", "model_c_bytes", "weight_bytes", "n_ops"]
NORM = {"mnist": (0.1307, 0.3081), "cifar10": (0.4734, 0.2516), "sisfall": sf.NORM}  # = train.py
LOADERS = {"mnist": mnist, "cifar10": cifar10, "sisfall": sf.sisfall}


NO_FUSE = [p for p in PIPELINE if p is not fuse.run]


def build(name: str, dataset: str, layout: str, weights: str | None, n: int, calib: int, out_dir: str,
          emit_n: int | None = None, no_fuse: bool = False) -> dict:
    load = LOADERS[dataset]
    tr_images, tr_labels = load(split="train")
    te_images, te_labels = load(split="test")
    norm = NORM[dataset]

    model = models.MODELS[dataset][1](layout=layout)
    if weights:
        io.load_module(weights, models.State(model))
    model.eval()
    flat, shape, _ = next(to_float_batches(te_images[:1], te_labels[:1], 1, layout, norm))
    g = optimize(trace(model, Tensor(flat, shape, layout=layout)), NO_FUSE if no_fuse else None)
    in_name = g.inputs[0]

    calib_batches = ({in_name: (x, s)} for x, s, _ in to_float_batches(tr_images[:calib], tr_labels[:calib], 64, layout, norm))
    gq = quantize(g, collect_ranges(g, calib_batches, calib), per_channel=True)
    q = gq.values[in_name].quant
    scale, zp = q["scale"][0], q["zero_point"][0]

    xs = [quantize_input(x, scale, zp) for x, _, _ in to_float_batches(te_images[:n], te_labels[:n], 1, layout, norm)]
    labels = te_labels[:n].tolist()

    files = emit(gq, model_name=name, quant_name="int8_pc")
    files.update(emit_testset(xs, labels, min(emit_n or n, n)))   # flash test set; verification uses all n
    os.makedirs(out_dir, exist_ok=True)
    for fname, text in files.items():
        with open(os.path.join(out_dir, fname), "w") as f:
            f.write(text)
    lib = compile_and_load({k: files[k] for k in ("model.h", "model.c")}, os.path.join(out_dir, "host_build"))

    in_shape = gq.values[in_name].shape
    mism = hits = 0
    for x, lab in zip(xs, labels):
        yc = run_c(lib, x)
        if yc != run_int8(gq, {in_name: (x, in_shape)})[gq.outputs[0]]:
            mism += 1
        hits += max(range(len(yc)), key=yc.__getitem__) == lab
    write_bitexact_csv(name, n, mism, CSV)

    bufs, plan, _ = plan_graph(gq)
    weight_bytes = sum(len(c.data) * c.data.itemsize for c in gq.consts.values())
    return {"model": name, "fusion": "off" if no_fuse else "on", "n": n,
            "testset_n": min(emit_n or n, n), "mismatches": mism, "int8_acc": hits / n, "arena": plan.peak,
            "lower_bound": lower_bound(bufs) if bufs else 0, "model_c_bytes": len(files["model.c"]),
            "weight_bytes": weight_bytes, "n_ops": len([x for x in gq.nodes if x.op not in ("reshape", "flatten")])}


def write_codegen_csv(rows: list[dict]) -> None:
    """One row per emitted model (results/schema.md): what this script measured about the C it
    just wrote. Rows of models this run did not build are carried through verbatim."""
    built = {r["model"] for r in rows}
    old = []
    if os.path.exists(CODEGEN_CSV):
        with open(CODEGEN_CSV, newline="") as f:
            old = [r for r in csv.DictReader(f) if r["model"] not in built]
    with open(CODEGEN_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, CODEGEN_COLS)
        w.writeheader()
        for r in old + rows:
            w.writerow({c: f"{float(r[c]):.4f}" if c == "int8_acc" else r[c] for c in CODEGEN_COLS})


def keep_other_rows(models_built: set[str]) -> None:
    """Truncate results/host_bitexact.csv, carrying through the models this run does not rebuild
    (so `--fusion off` cannot drop the committed fusion-on rows, and vice versa)."""
    keep = []
    if os.path.exists(CSV):
        with open(CSV, newline="") as f:
            keep = [r for r in list(csv.reader(f))[1:] if r and r[0] not in models_built]
        os.remove(CSV)
    for r in keep:
        write_bitexact_csv(r[0], int(r[1]), int(r[2]), CSV)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--emit-n", type=int, default=400,
                    help="images baked into cifar_mobilenet's testset.c (default: %(default)s). "
                         "1000 CIFAR images overflow both boards' flash; 400 fits both. Host "
                         "verification still covers --n images. mnist_cnn always emits --n.")
    ap.add_argument("--models", nargs="+", default=None,
                    help="emit only these output names (e.g. fall_cnn); other models' CSV rows "
                         "are carried through. Default: all.")
    ap.add_argument("--fusion", choices=("on", "off", "both"), default="both",
                    help="which pipeline to emit (default: %(default)s). `off` removes "
                         "ir.passes.fuse and writes firmware/generated/<model>_nofuse/.")
    a = ap.parse_args()
    mcugrad.seed(0)
    random.seed(0)
    mnist_w = os.path.join(ROOT, "results", "weights", "mnist-sgd-s0.mcg")
    cifar_w = os.path.join(ROOT, "results", "weights", "cifar10-sgd-s0.mcg")
    fall_w = os.path.join(ROOT, "results", "weights", "fall_cnn-sgd-s0.mcg")
    specs = []
    if a.fusion in ("on", "both"):
        specs += [
            dict(name="mnist_cnn", dataset="mnist", layout="NCHW", weights=mnist_w,
                 n=a.n, calib=a.calib),
            # ponytail: random-init weights, so calibration/verify sets are small (Python fp32
            # interp is ~1 s/img on this net); it only exercises the depthwise/avgpool kernels,
            # not accuracy. Kept alongside the trained build: the kernel-coverage case.
            dict(name="cifar_mobilenet_randinit", dataset="cifar10", layout="NHWC", weights=None,
                 n=min(a.n, 200), calib=min(a.calib, 64)),
            dict(name="cifar_mobilenet", dataset="cifar10", layout="NHWC", weights=cifar_w,
                 n=a.n, calib=a.calib, emit_n=a.emit_n),
            # Fall detector (apps/falldetect): 1000 x 384 B test windows fit both boards.
            dict(name="fall_cnn", dataset="sisfall", layout="NHWC", weights=fall_w,
                 n=a.n, calib=a.calib),
        ]
    if a.fusion in ("off", "both"):
        # Same weights, same calibration images, same test images as the fused pair above, so
        # the int8_acc delta is the fusion knob alone (results/ABLATIONS.md).
        specs += [
            dict(name="mnist_cnn", dataset="mnist", layout="NCHW", weights=mnist_w,
                 n=a.n, calib=a.calib, no_fuse=True),
            dict(name="cifar_mobilenet", dataset="cifar10", layout="NHWC", weights=cifar_w,
                 n=a.n, calib=a.calib, emit_n=a.emit_n, no_fuse=True),
        ]
    for s in specs:
        if s.get("no_fuse"):
            s["name"] += "_nofuse"
    if a.models:
        specs = [s for s in specs if s["name"] in a.models]
    for s in specs:
        s["out_dir"] = os.path.join(GEN, s["name"])
    keep_other_rows({s["name"] for s in specs})
    rows = [build(**s) for s in specs]
    for r in rows:
        print(" ".join(f"{k}={v}" for k, v in r.items()))
    write_codegen_csv(rows)
    acc = {r["model"]: r["int8_acc"] for r in rows}
    for m, v in sorted(acc.items()):
        if m + "_nofuse" in acc:
            print(f"fusion delta {m}: on={v:.4f} off={acc[m + '_nofuse']:.4f} "
                  f"({acc[m + '_nofuse'] - v:+.4f})")
    return 0 if all(r["mismatches"] == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
