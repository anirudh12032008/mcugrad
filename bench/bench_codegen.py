#!/usr/bin/env python3
"""M6: emit C99 for the trained int8 MNIST model (+ random-init cifar_mobilenet), prove host bit-exactness.

    python3 bench/bench_codegen.py [--n 1000] [--calib 512]

Pipeline per model: load .mcg -> trace -> optimize -> collect_ranges -> quantize(per_channel)
-> emit model.[ch] + testset.[ch] into firmware/generated/<name>/ -> cc -Werror -> compare every
image byte-for-byte against mcugrad.quant.sim.run_int8. Writes results/host_bitexact.csv.
numpy is used only via mcugrad.data (raw uint8 images), as allowed under bench/.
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


def build(name: str, dataset: str, layout: str, weights: str | None, n: int, calib: int, out_dir: str) -> dict:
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
    files.update(emit_testset(xs, labels, n))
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
    return {"model": name, "n": n, "mismatches": mism, "int8_acc": hits / n, "arena": plan.peak,
            "lower_bound": lower_bound(bufs) if bufs else 0, "model_c_bytes": len(files["model.c"]),
            "weight_bytes": weight_bytes, "n_ops": len([x for x in gq.nodes if x.op not in ("reshape", "flatten")])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--calib", type=int, default=512)
    a = ap.parse_args()
    mcugrad.seed(0)
    random.seed(0)
    if os.path.exists(CSV):
        os.remove(CSV)
    rows = [
        build("mnist_cnn", "mnist", "NCHW", os.path.join(ROOT, "results", "weights", "mnist-sgd-s0.mcg"),
              a.n, a.calib, os.path.join(GEN, "mnist_cnn")),
        # ponytail: random-init weights, so calibration/verify sets are small (Python fp32 interp
        # is ~2 s/img on this net); it only exercises the depthwise/avgpool kernels, not accuracy.
        build("cifar_mobilenet_randinit", "cifar10", "NHWC", None, min(a.n, 200), min(a.calib, 64),
              os.path.join(GEN, "cifar_mobilenet_randinit")),
    ]
    for r in rows:
        print(" ".join(f"{k}={v}" for k, v in r.items()))
    return 0 if all(r["mismatches"] == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
