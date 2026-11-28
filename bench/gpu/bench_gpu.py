#!/usr/bin/env python3
"""mcugrad CUDA latency/throughput: 3 trained models x {fp32, int8} x batch {1, 32, 256}.

    python3 bench/gpu/bench_gpu.py [--opts graph,cblock,dp4a] [--out results/gpu_bench_cuda.csv]

Method (docs/gpu-backend.md §6): per build, 20 warm-up inferences are discarded, then 30 timed
windows of k back-to-back inferences each (k chosen so a window lasts >= 2 ms), timed with CUDA
events and cudaEventSynchronize(end) before cudaEventElapsedTime. Reported: median and IQR per
inference; throughput = batch / median. mode "device": input resident on the GPU, kernels only;
mode "e2e": every inference also copies its input in and its output out.
Before timing, each build is checked: fp32 within the §5 bound of ir.interp on real test images,
int8 byte-identical to quant.sim.run_int8, and the batched build's samples equal to batch-1 runs.
Needs a GPU (target cuda); --target host runs the same checks on the host shim with no timing value.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    BATCHES,
    MODELS,
    RESULTS,
    batch_input,
    git_sha,
    gpu_id,
    per_inference,
    prepare,
    write_csv,
)

from mcugrad.codegen.cuda import build, emit_cuda, run, time_ms, with_batch  # noqa: E402
from mcugrad.codegen.cuda.host import resolve_target  # noqa: E402
from mcugrad.ir import interp  # noqa: E402
from mcugrad.quant import run_int8  # noqa: E402

WARMUP, REPEATS, MIN_WINDOW_MS = 20, 30, 2.0


def within(y, r) -> bool:
    scale = max(abs(v) for v in r)
    return len(y) == len(r) and all(abs(p - q) <= 1e-4 * abs(q) + 1e-4 * scale for p, q in zip(y, r))


def check_batch1(lib, g, xs, q8: bool) -> bool:
    shape = g.values[g.inputs[0]].shape
    for x in xs:
        y = run(lib, x)
        if q8:
            ok = y == run_int8(g, {g.inputs[0]: (x, shape)})[g.outputs[0]]
        else:
            ok = within(y, interp.run(g, {g.inputs[0]: (x, shape)})[g.outputs[0]][0])
        if not ok:
            return False
    return True


def timed(lib, x, with_copies: bool) -> tuple[dict, int]:
    probe = time_ms(lib, x, warmup=WARMUP, iters=1, repeats=3, with_copies=with_copies)
    iters = max(1, min(10000, math.ceil(MIN_WINDOW_MS / max(min(probe), 1e-4))))
    return per_inference(time_ms(lib, x, WARMUP, iters, REPEATS, with_copies), iters), iters


def bench_model(name: str, precision: str, batches=BATCHES, opts=frozenset(), target="auto", fuse=True,
                plan="hill_climb") -> list[dict]:
    p = prepare(name, fuse=fuse)
    q8 = precision == "int8"
    g1, xs = (p["gq"], p["xq"]) if q8 else (p["g32"], p["x32"])
    dev, sha, rows = gpu_id(), git_sha(), []
    work = tempfile.mkdtemp(prefix=f"mg_bench_{name}_")
    lib1 = build(emit_cuda(g1, name, plan, opts=opts), os.path.join(work, "b1"), target)
    ok1 = check_batch1(lib1, g1, xs, q8)
    ref1 = [run(lib1, x) for x in xs]
    for n in batches:
        lib = lib1 if n == 1 else build(emit_cuda(with_batch(g1, n), name, plan, opts=opts), os.path.join(work, f"b{n}"), target)
        x = batch_input(xs, n)
        y = run(lib, x)
        per = len(y) // n
        ok = ok1 and all(list(y[i * per:(i + 1) * per]) == list(ref1[i % len(xs)]) for i in range(n))
        for mode in ("device", "e2e"):
            st, iters = timed(lib, x, mode == "e2e")
            rows.append(dict(impl="mcugrad_cuda" if lib.target == "cuda" else "mcugrad_hostshim", precision=precision,
                             model=name, batch=n, mode=mode,
                             opts=",".join([*sorted(opts), *([] if fuse else ["nofuse"]),
                                            *([] if plan == "hill_climb" else [plan])]) or "none",
                             median_ms=f"{st['median_ms']:.5f}", p25_ms=f"{st['p25_ms']:.5f}", p75_ms=f"{st['p75_ms']:.5f}",
                             throughput_per_s=f"{n / (st['median_ms'] / 1e3):.1f}", iters=iters, repeats=REPEATS,
                             warmup=WARMUP, correct=int(ok), device=dev, git=sha))
            print(rows[-1], flush=True)
        if lib is not lib1:
            lib.model_free()
    lib1.model_free()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opts", default="")
    ap.add_argument("--target", default="auto")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--nofuse", action="store_true", help="fusion ablation: pipeline without ir.passes.fuse")
    ap.add_argument("--plan", default="hill_climb", help="planner strategy; no_planner = the reuse ablation")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    opts = frozenset(filter(None, a.opts.split(",")))
    target = resolve_target(a.target)
    rows = [r for m in a.models.split(",") for prec in ("fp32", "int8")
            for r in bench_model(m, prec, opts=opts, target=target, fuse=not a.nofuse, plan=a.plan)]
    suffix = (("" if target == "cuda" else "_hostshim") + ("_opt-" + "-".join(sorted(opts)) if opts else "")
              + ("_nofuse" if a.nofuse else "") + ("" if a.plan == "hill_climb" else f"_{a.plan}"))
    write_csv(a.out or os.path.join(RESULTS, f"gpu_bench_cuda{suffix}.csv"), rows)
    sys.exit(0 if all(r["correct"] for r in rows) else 1)


if __name__ == "__main__":
    main()
