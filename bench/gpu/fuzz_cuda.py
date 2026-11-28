#!/usr/bin/env python3
"""Differential fuzz of the CUDA backend: random CNNs -> model.cu vs the Python references.

    python3 bench/gpu/fuzz_cuda.py [--n 1000] [--start 0] [--jobs 8] [--target auto|host|cuda]
                                   [--nvcc-extra=-fmad=false] [--out results/gpu_fuzz_<target>.csv]

Models come from bench/fuzz_codegen.generate(seed), unchanged: the same random kernels, strides,
pads, groups, residual blocks, pads, transposes, reshapes, softmax, fusion on/off and batch 1/2
that the C backend's fuzz uses. Per seed, both paths of the real pipeline run:

  fp32: trace -> passes.optimize -> emit_cuda -> build -> run   vs ir.interp.run (Python fp32)
        pass iff every element satisfies |y - r| <= 1e-4*|r| + 1e-4*max|r|   (docs/gpu-backend.md §5;
        the bound is fixed and is never loosened to make a run pass)
  int8: ... -> collect_ranges -> quantize -> emit_cuda -> build -> run   vs quant.sim.run_int8
        pass iff every output byte is identical

target "host" compiles model.cu as host C++ (the kernels.cuh loop shim); "cuda" uses nvcc and the
GPU. Every row records which, plus the GPU / driver / nvcc identity. RANDOM WEIGHTS, RANDOM DATA:
this tests the compiler, never accuracy.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

from fuzz_codegen import generate  # noqa: E402

from mcugrad.codegen.cuda import build, emit_cuda, run  # noqa: E402
from mcugrad.codegen.cuda.host import resolve_target  # noqa: E402
from mcugrad.ir import interp  # noqa: E402
from mcugrad.ir.nodes import prod  # noqa: E402
from mcugrad.ir.passes import PIPELINE, fuse, optimize  # noqa: E402
from mcugrad.ir.trace import trace  # noqa: E402
from mcugrad.quant import collect_ranges, quantize, quantize_input, run_int8  # noqa: E402
from mcugrad.quant.quantize import PadValueOutOfRange  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

RTOL = ATOL_REL = 1e-4
_GEN = threading.Lock()  # generate() seeds the global RNG; cases otherwise run in parallel threads
FIELDS = ["seed", "target", "device", "fuse", "per_channel", "batch", "input_shape", "n_nodes", "op_mix",
          "fp32_stage", "fp32_n_elems", "fp32_n_bad", "fp32_worst_ratio", "fp32_max_abs_err",
          "int8_stage", "int8_n_bytes", "int8_n_mismatched", "error", "wall_s"]


def device_id(target: str) -> str:
    if target != "cuda":
        return "host-shim"
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip().splitlines()[0]
    v = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return f"{q} | {v}"


def fp32_check(y, r) -> tuple[int, float, float]:
    """-> (n elements outside the bound, worst err/bound, max abs err)."""
    scale = max((abs(v) for v in r), default=0.0)
    bad, worst, mx = 0, 0.0, 0.0
    for p, q in zip(y, r):
        err = abs(p - q)
        bound = RTOL * abs(q) + ATOL_REL * scale
        if err != err or err > bound:  # NaN or out of bound
            bad += 1
        mx = max(mx, err)
        worst = max(worst, err / bound if bound else (0.0 if err == 0 else float("inf")))
    return bad + abs(len(y) - len(r)), worst, mx


def run_case(seed: int, target: str, extra: tuple, opts=frozenset(), n_inputs: int = 4) -> dict:
    t0 = time.perf_counter()
    row = {k: "" for k in FIELDS}
    row.update(seed=seed, target=target, fp32_stage="generate", int8_stage="")
    try:
        with _GEN:  # trace/eager/interp share global state: only the compiles run in parallel
            model, shape, layout, cfg, _ = generate(seed)
            row.update(fuse=int(cfg["fuse"]), per_channel=int(cfg["per_channel"]), batch=cfg["batch"],
                       input_shape="x".join(map(str, shape)))
            r = random.Random(seed ^ 0xC0DA)

            def f32_input():
                return array("f", [r.gauss(0, 1) * cfg["in_scale"] + cfg["in_shift"] for _ in range(prod(shape))])

            g = trace(model, Tensor(f32_input(), shape, layout=layout))
            g = optimize(g, None if cfg["fuse"] else [p for p in PIPELINE if p is not fuse.run])
            row["n_nodes"] = len(g.nodes)
            row["op_mix"] = ";".join(f"{k}:{v}" for k, v in sorted(Counter(n.op for n in g.nodes).items()))
            xs = [f32_input() for _ in range(n_inputs)]
            refs = [interp.run(g, {g.inputs[0]: (x, shape)})[g.outputs[0]][0] for x in xs]
            row["fp32_stage"] = "emit"
            src = emit_cuda(g, f"fuzz{seed}", opts=opts)
        # ---- fp32
        row["fp32_stage"] = "build"
        lib = build(src, tempfile.mkdtemp(prefix=f"mg_cuda_f_{seed}_"), target, extra=extra)
        row["fp32_stage"] = "run"
        nel = nbad = 0
        worst = mx = 0.0
        for x, ref in zip(xs, refs):
            b, w, m = fp32_check(run(lib, x), ref)
            nel, nbad, worst, mx = nel + len(ref), nbad + b, max(worst, w), max(mx, m)
        lib.model_free()
        row.update(fp32_n_elems=nel, fp32_n_bad=nbad, fp32_worst_ratio=f"{worst:.3g}", fp32_max_abs_err=f"{mx:.3g}")
        row["fp32_stage"] = "ok" if nbad == 0 else "mismatch"
        # ---- int8
        row["int8_stage"] = "quantize"
        with _GEN:
            calib = xs[: cfg["calib"]]
            ranges = collect_ranges(g, [{g.inputs[0]: (c, shape)} for c in calib], use_c=interp.c_available())
            try:
                gq = quantize(g, ranges, per_channel=cfg["per_channel"])
            except PadValueOutOfRange as e:  # documented refusal (QUANT.md), not a backend bug
                row["int8_stage"], row["error"] = "rejected", f"{type(e).__name__}: {e}"[:200]
                return row
            q = gq.values[gq.inputs[0]].quant
            qx = [array("b", [r.randint(-128, 127) for _ in range(prod(shape))]) for _ in range(n_inputs)]
            qx += [quantize_input(c, q["scale"][0], q["zero_point"][0]) for c in calib]
            qrefs = [run_int8(gq, {gq.inputs[0]: (x, shape)})[gq.outputs[0]] for x in qx]
            row["int8_stage"] = "emit"
            src = emit_cuda(gq, f"fuzz{seed}q", opts=opts)
        row["int8_stage"] = "build"
        lib = build(src, tempfile.mkdtemp(prefix=f"mg_cuda_q_{seed}_"), target, extra=extra)
        row["int8_stage"] = "run"
        nb = nmis = 0
        for x, ref in zip(qx, qrefs):
            y = run(lib, x)
            nb += len(ref)
            nmis += sum(a != b for a, b in zip(y, ref)) + abs(len(y) - len(ref))
        lib.model_free()
        row.update(int8_n_bytes=nb, int8_n_mismatched=nmis, int8_stage="ok" if nmis == 0 else "mismatch")
    except Exception as e:  # noqa: BLE001 -- every failure is a finding, recorded not raised
        row["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:300]
        if os.environ.get("FUZZ_TRACEBACK"):
            traceback.print_exc()
    finally:
        row["wall_s"] = f"{time.perf_counter() - t0:.2f}"
    return row


def summarize(rows: list[dict]) -> str:
    n = len(rows)
    f = Counter(r["fp32_stage"] for r in rows)
    q = Counter(r["int8_stage"] for r in rows)
    worst = max((float(r["fp32_worst_ratio"]) for r in rows if r["fp32_worst_ratio"]), default=0.0)
    ops = Counter()
    for r in rows:
        for kv in filter(None, r["op_mix"].split(";")):
            ops[kv.split(":")[0]] += 1
    devs = sorted({r["device"] for r in rows})
    lines = [f"seeds: {n}; device: {', '.join(devs)}",
             f"fp32: {dict(f)}; worst err/bound over all elements: {worst:.3g} (pass iff <= 1)",
             f"int8: {dict(q)}; mismatched bytes: {sum(int(r['int8_n_mismatched'] or 0) for r in rows)}"
             f" of {sum(int(r['int8_n_bytes'] or 0) for r in rows)}",
             "models containing each fp32 IR op: " + ", ".join(f"{k} {v}" for k, v in sorted(ops.items()))]
    fails = [r for r in rows if r["fp32_stage"] != "ok" or r["int8_stage"] not in ("ok", "rejected")]
    for r in fails[:20]:
        lines.append(f"FAIL seed {r['seed']}: fp32={r['fp32_stage']} int8={r['int8_stage']} {r['error']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--target", default="auto")
    ap.add_argument("--nvcc-extra", default="", help="extra compiler flags, e.g. -fmad=false")
    ap.add_argument("--opts", default="", help="comma list of emit_cuda opts (graph,cblock,dp4a)")
    ap.add_argument("--out", default=None, help="default results/gpu_fuzz_<target>.csv")
    a = ap.parse_args()
    target = resolve_target(a.target)
    opts = frozenset(filter(None, a.opts.split(",")))
    tag = ("_nofmad" if a.nvcc_extra else "") + ("_opt-" + "-".join(sorted(opts)) if opts else "")
    a.out = a.out or os.path.join(ROOT, "results", f"gpu_fuzz_{target}{tag}.csv")
    extra = tuple(a.nvcc_extra.split()) if a.nvcc_extra else ()
    dev = (device_id(target) + (f" [{a.nvcc_extra}]" if extra else "")
           + (f" [opts {','.join(sorted(opts))}]" if opts else ""))
    jobs = a.jobs  # threads: compiles overlap; kernel runs share the one GPU, each on its own stream
    seeds = range(a.start, a.start + a.n)
    rows = []
    ex = ThreadPoolExecutor(jobs) if jobs > 1 else None  # threads: the compiles run in parallel
    results = (ex.map if ex else map)(run_case, seeds, [target] * a.n, [extra] * a.n, [opts] * a.n)
    for i, row in enumerate(results):
        row["device"] = dev
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{a.n}", flush=True)
    if ex:
        ex.shutdown()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "mcugrad", "bench/gpu"], capture_output=True, text=True,
                           cwd=ROOT).stdout.strip()
    s = f"code: {sha}{' + uncommitted changes' if dirty else ''}\n" + summarize(rows)
    print(s)
    with open(os.path.splitext(a.out)[0] + "_summary.txt", "w") as fh:
        fh.write(s + "\n")
    bad = [r for r in rows if r["fp32_stage"] != "ok" or r["int8_stage"] not in ("ok", "rejected")]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
