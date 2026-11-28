"""Shared by the GPU benchmark scripts: the three trained models, statistics, environment.

prepare(name) -> the optimized fp32 graph, its int8 graph (trained weights, calibrated on real
training images exactly as bench/bench_codegen.py does) and a few real test images on both grids.
Cached under bench/gpu/.cache/ (Graph.to_json), so the scripts share one calibration.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import subprocess
import sys
from array import array

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from mcugrad import io, models  # noqa: E402
from mcugrad.ir import interp  # noqa: E402
from mcugrad.ir.nodes import Graph  # noqa: E402
from mcugrad.ir.passes import PIPELINE, optimize  # noqa: E402
from mcugrad.ir.passes import fuse as _fuse  # noqa: E402
from mcugrad.ir.trace import trace  # noqa: E402
from mcugrad.quant import collect_ranges, quantize, quantize_input  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

# name -> (dataset, layout, weights) -- the trained checkpoints bench/bench_codegen.py ships
MODELS = {
    "mnist_cnn": ("mnist", "NCHW", "mnist-sgd-s0.mcg"),
    "cifar_mobilenet": ("cifar10", "NHWC", "cifar10-sgd-s0.mcg"),
    "cifar_resnet_tiny": ("cifar10_resnet", "NHWC", "cifar10_resnet-sgd-s0.mcg"),
}
NORM = {"mnist": (0.1307, 0.3081), "cifar10": (0.4734, 0.2516), "cifar10_resnet": (0.4734, 0.2516)}
BATCHES = (1, 32, 256)
NO_FUSE = [p for p in PIPELINE if p is not _fuse.run]
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
RESULTS = os.path.join(ROOT, "results")
FIELDS = ["impl", "precision", "model", "batch", "mode", "opts", "median_ms", "p25_ms", "p75_ms",
          "throughput_per_s", "iters", "repeats", "warmup", "correct", "device", "git"]


def prepare(name: str, calib: int = 256, n_test: int = 8, fuse: bool = True) -> dict:
    """-> {"g32", "gq", "x32": [array('f')], "xq": [array('b')], "shape", "calib"} at batch 1.
    fuse=False: the same model through the pipeline without ir.passes.fuse (the fusion ablation)."""
    path = os.path.join(CACHE, f"{name}_c{calib}{'' if fuse else '_nofuse'}.json")
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return {"g32": Graph.from_json(d["g32"]), "gq": Graph.from_json(d["gq"]), "shape": tuple(d["shape"]),
                "x32": [array("f", x) for x in d["x32"]], "xq": [array("b", x) for x in d["xq"]], "calib": calib}
    from mcugrad.data import cifar10, mnist, to_float_batches  # numpy lives under mcugrad/data only

    dataset, layout, weights = MODELS[name]
    load = mnist if dataset == "mnist" else cifar10
    tr_x, tr_y = load(split="train")
    te_x, te_y = load(split="test")
    norm = NORM[dataset]
    model = models.MODELS[dataset][1](layout=layout)
    io.load_module(os.path.join(RESULTS, "weights", weights), models.State(model))
    model.eval()
    flat, shape, _ = next(to_float_batches(te_x[:1], te_y[:1], 1, layout, norm))
    g = optimize(trace(model, Tensor(flat, shape, layout=layout)), None if fuse else NO_FUSE)
    batches = ({g.inputs[0]: (x, s)} for x, s, _ in to_float_batches(tr_x[:calib], tr_y[:calib], 64, layout, norm))
    gq = quantize(g, collect_ranges(g, batches, calib, use_c=interp.c_available()), per_channel=True)
    q = gq.values[gq.inputs[0]].quant
    x32 = [array("f", x) for x, _, _ in to_float_batches(te_x[:n_test], te_y[:n_test], 1, layout, norm)]
    xq = [quantize_input(x, q["scale"][0], q["zero_point"][0]) for x in x32]
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"g32": g.to_json(), "gq": gq.to_json(), "shape": list(shape),
                   "x32": [list(x) for x in x32], "xq": [list(x) for x in xq]}, f)
    return {"g32": g, "gq": gq, "x32": x32, "xq": xq, "shape": tuple(shape), "calib": calib}


def batch_input(xs: list[array], n: int) -> array:
    """n samples: the test images repeated, concatenated in batch order."""
    out = array(xs[0].typecode)
    for i in range(n):
        out.extend(xs[i % len(xs)])
    return out


def per_inference(window_ms: list[float], iters: int) -> dict:
    """window times (each = `iters` inferences) -> median / p25 / p75 ms per inference."""
    per = sorted(w / iters for w in window_ms)
    q = statistics.quantiles(per, n=4) if len(per) > 1 else [per[0]] * 3
    return {"median_ms": statistics.median(per), "p25_ms": q[0], "p75_ms": q[2]}


def git_sha() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "mcugrad", "bench/gpu"], capture_output=True, text=True,
                           cwd=ROOT).stdout.strip()
    return sha + ("+dirty" if dirty else "")


def gpu_id() -> str:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        return "no-gpu"
    v = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1:]
    return f"{q} | {v[0] if v else 'nvcc?'}"


def cpu_id() -> str:
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        return r.stdout.strip() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip() + f" ({os.cpu_count()} logical)"
    except OSError:
        pass
    return platform.processor() or platform.machine()


def write_csv(path: str, rows: list[dict], fields: list[str] = FIELDS) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
