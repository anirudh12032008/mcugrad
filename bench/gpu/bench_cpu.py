#!/usr/bin/env python3
"""The existing int8 C backend on the CPU (decision D7): 3 trained models x batch {1, 32, 256}.

    python3 bench/gpu/bench_cpu.py [--out results/gpu_bench_cpu_<platform>.csv]

codegen.emit (the MCU backend, unchanged) re-emitted per batch via with_batch, built with the
same flags as codegen/hosttest.py (cc -O2 -std=c99 ... -shared), single-threaded, called through
ctypes. Each batch-1 build is checked byte-identical to quant.sim.run_int8 on real test images, and every
sample of a batched build byte-identical to its batch-1 output.
Timing: time.perf_counter_ns around windows of k calls (>= 2 ms), 20 warm-up calls discarded,
30 windows, median per inference. The ctypes call overhead (~1 us) is included, which is the
same host-to-model boundary the GPU numbers cross.
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    BATCHES,
    MODELS,
    RESULTS,
    batch_input,
    cpu_id,
    git_sha,
    per_inference,
    prepare,
    write_csv,
)

from mcugrad.codegen import emit  # noqa: E402
from mcugrad.codegen.cuda import with_batch  # noqa: E402
from mcugrad.codegen.hosttest import compile_and_load, run_c  # noqa: E402
from mcugrad.quant import run_int8  # noqa: E402

WARMUP, REPEATS, MIN_WINDOW_MS = 20, 30, 2.0


def windows(call, iters, repeats) -> list[float]:
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            call()
        out.append((time.perf_counter_ns() - t0) / 1e6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev, sha, rows = cpu_id(), git_sha(), []
    for name in a.models.split(","):
        p = prepare(name)
        g1, xs = p["gq"], p["xq"]
        lib1 = compile_and_load(emit(g1, model_name=name), tempfile.mkdtemp(prefix=f"mg_cpu_{name}_1_"))
        ref1 = [run_c(lib1, x) for x in xs]
        ok1 = all(r == run_int8(g1, {g1.inputs[0]: (x, p["shape"])})[g1.outputs[0]] for r, x in zip(ref1, xs))
        for n in BATCHES:
            g = with_batch(g1, n)
            lib = lib1 if n == 1 else compile_and_load(emit(g, model_name=name),
                                                       tempfile.mkdtemp(prefix=f"mg_cpu_{name}_{n}_"))
            x = batch_input(xs, n)
            y = run_c(lib, x)
            per = len(y) // n  # batch-1 outputs checked against the simulator; batched samples against them
            ok = ok1 and all(y[i * per:(i + 1) * per] == ref1[i % len(xs)] for i in range(n))
            i8 = lib.model_run.argtypes[0]._type_
            xb, y = (i8 * len(x)).from_buffer(x), (i8 * lib.model_output_bytes)()

            def call(xb=xb, y=y, lib=lib):
                lib.model_run(xb, y)

            windows(call, WARMUP, 1)
            iters = max(1, min(10000, math.ceil(MIN_WINDOW_MS / max(min(windows(call, 1, 3)), 1e-4))))
            st = per_inference(windows(call, iters, REPEATS), iters)
            rows.append(dict(impl="mcugrad_c_cpu", precision="int8", model=name, batch=n, mode="cpu", opts="cc -O2",
                             median_ms=f"{st['median_ms']:.5f}", p25_ms=f"{st['p25_ms']:.5f}", p75_ms=f"{st['p75_ms']:.5f}",
                             throughput_per_s=f"{n / (st['median_ms'] / 1e3):.1f}", iters=iters, repeats=REPEATS,
                             warmup=WARMUP, correct=int(ok), device=dev, git=sha))
            print(rows[-1], flush=True)
    plat = f"{sys.platform}_{platform.machine()}".lower()
    write_csv(a.out or os.path.join(RESULTS, f"gpu_bench_cpu_{plat}.csv"), rows)
    sys.exit(0 if all(r["correct"] for r in rows) else 1)


if __name__ == "__main__":
    main()
