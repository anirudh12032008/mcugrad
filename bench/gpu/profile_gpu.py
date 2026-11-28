#!/usr/bin/env python3
"""gpu-m6: where the time goes in the slowest model, then the optimisations before / after.

    python3 bench/gpu/profile_gpu.py [--model NAME] [--skip-opts]

1. Slowest model = the largest fp32 device-mode median at batch 256 in results/gpu_bench_cuda.csv
   (cifar_resnet_tiny if that file is absent).
2. Per-op profile (results/gpu_profile.csv): a -DMG_PROFILE build records a CUDA event before every
   kernel launch and after the last one; 30 single-inference repeats after 10 warm-ups, median per
   op. Event-to-event time is the kernel plus any idle gap before the next one starts, so when
   the host cannot enqueue launches as fast as the GPU retires them (small batches) the gap shows
   up here too; the non-profiled total (same build without events) is recorded beside it.
3. Optimisations (results/gpu_opts.csv): the same model through bench_gpu.bench_model with each
   emit_cuda opt alone and all together -- "before" is opts=none, measured in the same run.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_gpu import bench_model, timed  # noqa: E402
from common import BATCHES, RESULTS, batch_input, git_sha, gpu_id, prepare, write_csv  # noqa: E402

from mcugrad.codegen.cuda import build, emit_cuda, profile_ms, run, with_batch  # noqa: E402
from mcugrad.codegen.cuda.host import resolve_target  # noqa: E402

PROFILE_FIELDS = ["model", "precision", "batch", "op_index", "op", "median_ms", "share_of_ops",
                  "sum_ops_ms", "total_device_ms", "device", "git"]
VARIANTS = {"fp32": [(), ("graph",), ("cblock",), ("cblock", "graph")],
            "int8": [(), ("graph",), ("cblock",), ("dp4a",), ("cblock", "dp4a", "graph")]}


def slowest_model() -> str:
    path = os.path.join(RESULTS, "gpu_bench_cuda.csv")
    if not os.path.exists(path):
        return "cifar_resnet_tiny"
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["precision"] == "fp32" and r["mode"] == "device" and r["batch"] == "256"]
    return max(rows, key=lambda r: float(r["median_ms"]))["model"]


def profile(name: str, target="auto") -> list[dict]:
    p = prepare(name)
    dev, sha, rows = gpu_id(), git_sha(), []
    for precision in ("fp32", "int8"):
        g1, xs = (p["gq"], p["xq"]) if precision == "int8" else (p["g32"], p["x32"])
        for n in BATCHES:
            g = with_batch(g1, n)
            x = batch_input(xs, n)
            work = tempfile.mkdtemp(prefix=f"mg_prof_{name}_{n}_")
            plain = build(emit_cuda(g, name), os.path.join(work, "plain"), target)
            total = timed(plain, x, False)[0]["median_ms"]
            plain.model_free()
            lib = build(emit_cuda(g, name), os.path.join(work, "prof"), target, profile=True)
            run(lib, x)
            reps = [profile_ms(lib, warmup=10 if r == 0 else 0) for r in range(30)]
            lib.model_free()
            med = [(reps[0][k][0], statistics.median(rep[k][1] for rep in reps)) for k in range(len(reps[0]))]
            s = sum(ms for _, ms in med)
            for k, (op, ms) in enumerate(med):
                rows.append(dict(model=name, precision=precision, batch=n, op_index=k, op=op, median_ms=f"{ms:.5f}",
                                 share_of_ops=f"{ms / s:.4f}" if s else "0", sum_ops_ms=f"{s:.5f}",
                                 total_device_ms=f"{total:.5f}", device=dev, git=sha))
            print(f"{name} {precision} N={n}: sum of ops {s:.4f} ms, total {total:.4f} ms", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--target", default="auto")
    ap.add_argument("--skip-opts", action="store_true")
    a = ap.parse_args()
    name = a.model or slowest_model()
    sfx = "" if resolve_target(a.target) == "cuda" else "_hostshim"  # host timings are not GPU results
    write_csv(os.path.join(RESULTS, f"gpu_profile{sfx}.csv"), profile(name, a.target), PROFILE_FIELDS)
    if a.skip_opts:
        return
    rows = [r for prec, vs in VARIANTS.items() for v in vs
            for r in bench_model(name, prec, opts=frozenset(v), target=a.target)]
    write_csv(os.path.join(RESULTS, f"gpu_opts{sfx}.csv"), rows)
    sys.exit(0 if all(r["correct"] for r in rows) else 1)


if __name__ == "__main__":
    main()
