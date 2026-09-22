#!/usr/bin/env python3
"""M3: trace the trained models into the IR, run the passes, verify against eager fp32.

    python3 bench/bench_ir.py [--n 1000] [--n-cifar 100]

Writes results/ir.csv (schema in results/schema.md). Eager runs with the pure-Python kernels
(USE_C off) because the C kernels accumulate in f32 and are not bit-identical to interp.
Models: trained mnist_cnn, trained cifar_mobilenet (results/weights/cifar10-sgd-s0.mcg, real
CIFAR-10 test images) and the random-init cifar_mobilenet kept for numerics coverage.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mcugrad
from mcugrad import io, models, ops
from mcugrad.data import cifar10, mnist, to_float_batches
from mcugrad.ir import interp
from mcugrad.ir.nodes import Graph
from mcugrad.ir.passes import PIPELINE
from mcugrad.ir.trace import trace
from mcugrad.ir.verify import verify_bit_identical, verify_close
from mcugrad.tensor import Tensor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "ir.csv")
COLS = ["model", "stage", "n_nodes", "n_consts", "bitexact_mismatches", "max_rel_err", "argmax_agree", "n_images"]
NORM = {"mnist": (0.1307, 0.3081), "cifar10": (0.4734, 0.2516)}  # same as bench/train.py


def argmax_rows(data, c):
    return [max(range(c), key=lambda j: data[r * c + j]) for r in range(len(data) // c)]


def stages(g: Graph) -> list[tuple[str, Graph]]:
    """Snapshot after every pass: [("traced", g0), ("fold_const", g1), ..., ("dce", g5)]."""
    out = [("traced", Graph.from_json(g.to_json()))]
    for p in PIPELINE:
        g = p(g)
        out.append((p.__module__.rsplit(".", 1)[1], Graph.from_json(g.to_json())))
    return out


def compare(model, graphs, batches, labels):
    """Per stage: (mismatches, max_rel_err, argmax_agree). Also eager accuracy if labels."""
    model.eval()
    stats = {s: [0, 0.0, 0] for s, _ in graphs}
    hits = 0
    for flat, shape, labs in batches:
        eager = model(Tensor(flat, shape, layout=graphs[0][1].values["x"].layout)).data
        c = shape and len(eager) // shape[0]
        ea = argmax_rows(eager, c)
        if labels:
            hits += sum(a == lab for a, lab in zip(ea, labs))
        for s, g in graphs:
            ref = interp.run(g, {"x": (flat, shape)})[g.outputs[0]][0]
            st = stats[s]
            for p, q in zip(eager, ref):
                if p != q:
                    st[0] += 1
                    st[1] = max(st[1], abs(p - q) / max(abs(p), 1e-30))
            st[2] += sum(a == b for a, b in zip(ea, argmax_rows(ref, c)))
    return stats, hits


def run_model(name, model, batches, labels, w):
    x0 = batches[0]
    t0 = time.monotonic()
    graphs = stages(trace(model, Tensor(x0[0], x0[1], layout=model.modules[0].layout)))
    n = sum(b[1][0] for b in batches)
    print(f"== {name}: {n} images")
    for s, g in graphs:
        print(f"  {s:10s} nodes={len(g.nodes):3d} consts={len(g.consts):3d}  ops={[m.op for m in g.nodes]}"
              if s in ("traced", "dce") else f"  {s:10s} nodes={len(g.nodes):3d} consts={len(g.consts):3d}")
    stats, hits = compare(model, graphs, batches, labels)
    inputs = [Tensor(f, s, layout=model.modules[0].layout) for f, s, _ in batches]
    ulp, bad = verify_bit_identical(model, graphs[0][1], inputs)
    print(f"  verify_bit_identical(traced): max_ulp={ulp} n_mismatch={bad}")
    err = verify_close(model, graphs[-1][1], inputs)
    print(f"  verify_close(optimized): max_abs_err={err:.3e}")
    for s, g in graphs:
        mism, rel, agree = stats[s]
        print(f"  {s:10s} mismatches={mism:6d} max_rel_err={rel:.3e} argmax_agree={agree}/{n}")
        w.writerow({"model": name, "stage": s, "n_nodes": len(g.nodes), "n_consts": len(g.consts),
                    "bitexact_mismatches": mism, "max_rel_err": f"{rel:.3e}", "argmax_agree": agree, "n_images": n})
    if labels:
        print(f"  eager fp32 accuracy: {hits}/{n} = {hits / n:.4f}")
    print(f"  ({time.monotonic() - t0:.0f} s)")
    assert bad == 0, "traced graph must be bit-identical"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=1000, help="MNIST test images")
    p.add_argument("--n-cifar", type=int, default=100,
                   help="images per cifar model (trained: CIFAR-10 test set; randinit: random inputs)")
    p.add_argument("--batch", type=int, default=100)
    a = p.parse_args(argv)
    for mod in (ops.conv, ops.matmul, ops.pool):
        mod.USE_C = False

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()

        m = models.mnist_cnn()
        meta = io.load_module(os.path.join(ROOT, "results", "weights", "mnist-sgd-s0.mcg"), models.State(m))
        print(f"loaded mnist-sgd-s0.mcg: git={meta['git'][:7]} epoch={meta['epoch']} val_acc={meta['val_acc']}")
        images, labels = mnist(split="test")
        batches = list(to_float_batches(images[: a.n], labels[: a.n], a.batch, "NCHW", NORM["mnist"]))
        run_model("mnist_cnn", m, batches, True, w)

        c = models.cifar_mobilenet(layout="NHWC")
        meta = io.load_module(os.path.join(ROOT, "results", "weights", "cifar10-sgd-s0.mcg"), models.State(c))
        print(f"loaded cifar10-sgd-s0.mcg: git={meta['git'][:7]} epoch={meta['epoch']} val_acc={meta['val_acc']}")
        images, labels = cifar10(split="test")
        batches = list(to_float_batches(images[: a.n_cifar], labels[: a.n_cifar], a.batch, "NHWC", NORM["cifar10"]))
        run_model("cifar_mobilenet", c, batches, True, w)

        # Random weights + random inputs: kept as the numerics-coverage case (different fold_bn
        # scale spread than the trained net); labelled `randinit`, its accuracy is not a result.
        mcugrad.seed(0)
        c = models.cifar_mobilenet()
        batches = [(x.data, x.shape, None) for x in
                   (Tensor.randn((a.batch, 32, 32, 3), layout="NHWC") for _ in range(-(-a.n_cifar // a.batch)))]
        run_model("cifar_mobilenet_randinit", c, batches, False, w)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
