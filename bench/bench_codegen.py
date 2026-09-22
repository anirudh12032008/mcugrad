#!/usr/bin/env python3
"""M6: emit C99 for the trained int8 mnist_cnn and cifar_mobilenet (+ a random-init cifar_mobilenet
for kernel coverage), prove host bit-exactness.

    python3 bench/bench_codegen.py [--n 1000] [--calib 512] [--emit-n 400]

Pipeline per model: load .mcg -> trace -> optimize -> collect_ranges -> quantize(per_channel)
-> emit model.[ch] + testset.[ch] into firmware/generated/<name>/ -> cc -Werror -> compare every
image byte-for-byte against mcugrad.quant.sim.run_int8. Writes results/host_bitexact.csv.
numpy is used only via mcugrad.data (raw uint8 images), as allowed under bench/.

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
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mcugrad  # noqa: E402
from mcugrad import io, models  # noqa: E402
from mcugrad.codegen import emit, emit_testset, plan_graph  # noqa: E402
from mcugrad.codegen.hosttest import compile_and_load, run_c, write_bitexact_csv  # noqa: E402
from mcugrad.data import cifar10, mnist, to_float_batches  # noqa: E402
from mcugrad.ir.passes import optimize  # noqa: E402
from mcugrad.ir.trace import trace  # noqa: E402
from mcugrad.planner import lower_bound  # noqa: E402
from mcugrad.quant import collect_ranges, quantize, quantize_input, run_int8  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "firmware", "generated")
CSV = os.path.join(ROOT, "results", "host_bitexact.csv")
NORM = {"mnist": (0.1307, 0.3081), "cifar10": (0.4734, 0.2516)}  # same as bench/train.py


def build(name: str, dataset: str, layout: str, weights: str | None, n: int, calib: int, out_dir: str,
          emit_n: int | None = None) -> dict:
    load = mnist if dataset == "mnist" else cifar10
    tr_images, tr_labels = load(split="train")
    te_images, te_labels = load(split="test")
    norm = NORM[dataset]

    model = models.MODELS[dataset][1](layout=layout)
    if weights:
        io.load_module(weights, models.State(model))
    model.eval()
    flat, shape, _ = next(to_float_batches(te_images[:1], te_labels[:1], 1, layout, norm))
    g = optimize(trace(model, Tensor(flat, shape, layout=layout)))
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
    return {"model": name, "n": n, "testset_n": min(emit_n or n, n), "mismatches": mism,
            "int8_acc": hits / n, "arena": plan.peak,
            "lower_bound": lower_bound(bufs) if bufs else 0, "model_c_bytes": len(files["model.c"]),
            "weight_bytes": weight_bytes, "n_ops": len([x for x in gq.nodes if x.op not in ("reshape", "flatten")])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--emit-n", type=int, default=400,
                    help="images baked into cifar_mobilenet's testset.c (default: %(default)s). "
                         "1000 CIFAR images overflow both boards' flash; 400 fits both. Host "
                         "verification still covers --n images. mnist_cnn always emits --n.")
    a = ap.parse_args()
    mcugrad.seed(0)
    random.seed(0)
    if os.path.exists(CSV):
        os.remove(CSV)
    rows = [
        build("mnist_cnn", "mnist", "NCHW", os.path.join(ROOT, "results", "weights", "mnist-sgd-s0.mcg"),
              a.n, a.calib, os.path.join(GEN, "mnist_cnn")),
        # ponytail: random-init weights, so calibration/verify sets are small (Python fp32 interp
        # is ~1 s/img on this net); it only exercises the depthwise/avgpool kernels, not accuracy.
        # Kept alongside the trained build: it is the kernel-coverage case, labelled `randinit`.
        build("cifar_mobilenet_randinit", "cifar10", "NHWC", None, min(a.n, 200), min(a.calib, 64),
              os.path.join(GEN, "cifar_mobilenet_randinit")),
        build("cifar_mobilenet", "cifar10", "NHWC", os.path.join(ROOT, "results", "weights", "cifar10-sgd-s0.mcg"),
              a.n, a.calib, os.path.join(GEN, "cifar_mobilenet"), emit_n=a.emit_n),
    ]
    for r in rows:
        print(" ".join(f"{k}={v}" for k, v in r.items()))
    return 0 if all(r["mismatches"] == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
