"""How often does the precision of the quantization scales change an int8 model's output?

A .tflite stores every scale as float32, and TFLM re-derives each requantization multiplier from
those at Prepare() time. A converter or runtime that keeps float64 scales (mcugrad before the
fix, results/notes/tflm_mismatch.md) bakes slightly different Q31 multipliers into the same
integer program. This bench quantizes each checkpoint twice from the SAME calibration ranges:

  f64: every scale kept in float64 (quantize._f32 patched to the identity), i.e. legacy mcugrad
  f32: every scale rounded to float32 (the shipped quantizer; bit-identical to TFLM on the host,
       results/MILESTONE_8.md)

then diffs the two int8 graphs (multipliers, weights, biases, zero points) and runs both through
the bit-exact simulator (C kernels) on the test set, counting images whose logits differ, the
differing logits, argmax flips and each variant's accuracy. On the first --act-n images it also
counts every int8 activation that differs (all node outputs), and the elements of the first node
at which the two runs diverge on each image.

Run: python3 bench/bench_scale_rounding.py [--weights results/weights/X.mcg ...]
                                           [--randinit ARCH:SEED ...] [--n N] [--procs P]
Writes/merges results/scale_rounding.csv (schema: results/schema.md#scale_roundingcsv); rows
whose `label` is re-run are replaced, all others carried over.
"""
from __future__ import annotations

import argparse
import copy
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mcugrad  # noqa: E402
from mcugrad import io, models  # noqa: E402
from mcugrad.data import cifar10, mnist, to_float_batches  # noqa: E402
from mcugrad.ir.nodes import prod  # noqa: E402
from mcugrad.ir.passes import PIPELINE, fuse, optimize  # noqa: E402
from mcugrad.ir.trace import trace  # noqa: E402
from mcugrad.quant import collect_ranges, int8ops, quantize, quantize_input, run_int8  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "scale_rounding.csv"
COLUMNS = ["label", "model", "trained", "seed", "fusion", "n_images", "n_mults", "mults_diff",
           "max_rel_mult_diff", "weights_diff", "bias_diff", "zp_diff", "images_logit_diff",
           "logits_diff", "max_abs_logit_diff", "argmax_flips", "acc_f64", "acc_f32",
           "act_n", "acts_total", "acts_diff", "first_div_elems"]
NORM = {"mnist": (0.1307, 0.3081), "cifar10": (0.4734, 0.2516)}  # same as bench/train.py
ARCH = {"mnist_cnn": ("mnist", "NCHW"), "cifar_mobilenet": ("cifar10", "NHWC"),
        "cifar_resnet_tiny": ("cifar10", "NHWC")}
MULT_ATTRS = ("out_mult", "x1_mult", "x2_mult")
_W: dict = {}
qmod = sys.modules["mcugrad.quant.quantize"]  # the package re-exports the function


def quantize_both(g, ranges):
    """(f64 graph, f32 graph) from the same fp32 graph and calibration ranges."""
    real = qmod._f32
    qmod._f32 = lambda v: v
    try:
        g64 = quantize(g, ranges, per_channel=True)
    finally:
        qmod._f32 = real
    return g64, quantize(g, ranges, per_channel=True)


def _as_list(v):
    return v if isinstance(v, list) else [v]


def diff_graphs(g64, g32) -> dict:
    """Count per-component differences between two int8 graphs with identical topology."""
    n_m = m_diff = w_diff = b_diff = zp_diff = 0
    max_rel = 0.0
    for n64, n32 in zip(g64.nodes, g32.nodes):
        assert n64.op == n32.op and n64.outputs == n32.outputs
        for k in MULT_ATTRS:
            if k not in n64.attrs:
                continue
            sk = k.replace("mult", "shift")
            for (m1, s1), (m2, s2) in zip(zip(_as_list(n64.attrs[k]), _as_list(n64.attrs[sk])),
                                          zip(_as_list(n32.attrs[k]), _as_list(n32.attrs[sk]))):
                n_m += 1
                if (m1, s1) != (m2, s2):
                    m_diff += 1
                    r1, r2 = m1 * 2.0 ** s1, m2 * 2.0 ** s2
                    max_rel = max(max_rel, abs(r1 - r2) / max(abs(r2), 1e-300))
        for k in ("x_zp", "y_zp", "x1_zp", "x2_zp"):
            zp_diff += n64.attrs.get(k) != n32.attrs.get(k)
    for name, c64 in g64.consts.items():
        d = sum(a != b for a, b in zip(c64.data, g32.consts[name].data))
        if c64.dtype == "i32":
            b_diff += d
        else:
            w_diff += d
    for name in g64.inputs:
        zp_diff += g64.values[name].quant["zero_point"] != g32.values[name].quant["zero_point"]
    return {"n_mults": n_m, "mults_diff": m_diff, "max_rel_mult_diff": f"{max_rel:.3g}",
            "weights_diff": w_diff, "bias_diff": b_diff, "zp_diff": zp_diff}


def _all_outputs(g):
    """Copy of `g` whose outputs are every node output (for the activation diff)."""
    h = copy.deepcopy(g)
    h.outputs = [n.outputs[0] for n in h.nodes]
    return h


def _init(g64, g32, a64, a32, act_n):
    try:
        ops = int8ops.load_c()
    except Exception:  # noqa: BLE001 - Python mirror is bit-identical, only slower
        ops = int8ops
    _W.update(g64=g64, g32=g32, a64=a64, a32=a32, act_n=act_n, ops=ops)


def _argmax(v) -> int:
    return max(range(len(v)), key=v.__getitem__)


def _image(job):
    idx, x, lab = job
    g64, g32, ops = _W["g64"], _W["g32"], _W["ops"]
    xn, yn = g32.inputs[0], g32.outputs[0]
    xshape = tuple(g32.values[xn].shape)
    q64, q32 = g64.values[xn].quant, g32.values[xn].quant
    x64 = quantize_input(x, q64["scale"][0], q64["zero_point"][0])
    x32 = quantize_input(x, q32["scale"][0], q32["zero_point"][0])
    r = {"in_diff": x64 != x32}
    if idx < _W["act_n"]:
        o64 = run_int8(_W["a64"], {xn: (x64, xshape)}, ops=ops)
        o32 = run_int8(_W["a32"], {xn: (x32, xshape)}, ops=ops)
        r["acts_total"] = sum(len(o32[k]) for k in o32)
        r["acts_diff"] = sum(sum(a != b for a, b in zip(o64[k], o32[k])) for k in o32)
        first = next((k for k in _W["a32"].outputs if o64[k] != o32[k]), None)
        r["first_div"] = sum(a != b for a, b in zip(o64[first], o32[first])) if first else 0
        y64, y32 = o64[yn], o32[yn]
    else:
        y64 = run_int8(g64, {xn: (x64, xshape)}, ops=ops)[yn]
        y32 = run_int8(g32, {xn: (x32, xshape)}, ops=ops)[yn]
    d = [abs(a - b) for a, b in zip(y64, y32)]
    r.update(logits_diff=sum(v > 0 for v in d), max_abs=max(d), a64=_argmax(y64),
             a32=_argmax(y32), lab=lab)
    return r


def measure(label, arch, weights, seed, fusion, n, calib, act_n, procs) -> dict:
    dataset, layout = ARCH[arch]
    load = mnist if dataset == "mnist" else cifar10
    norm = NORM[dataset]
    mcugrad.seed(seed)
    model = dict(models.MODELS.values())[arch](layout=layout)
    if weights:
        io.load_module(str(weights), models.State(model))
    model.eval()
    tr_images, tr_labels = load(split="train")
    te_images, te_labels = load(split="test")
    flat, shape, _ = next(to_float_batches(te_images[:1], te_labels[:1], 1, layout, norm))
    passes = None if fusion == "on" else [p for p in PIPELINE if p is not fuse.run]
    g = optimize(trace(model, Tensor(flat, shape, layout=layout)), passes)
    xn = g.inputs[0]
    calib_b = ({xn: (x, s)} for x, s, _ in
               to_float_batches(tr_images[:calib], tr_labels[:calib], 64, layout, norm))
    g64, g32 = quantize_both(g, collect_ranges(g, calib_b, calib, use_c=True))
    row = {"label": label, "model": arch, "trained": int(bool(weights)), "seed": seed,
           "fusion": fusion, **diff_graphs(g64, g32)}

    k = prod(tuple(g32.values[xn].shape))
    jobs = []
    for x, _, labs in to_float_batches(te_images[:n], te_labels[:n], 100, layout, norm):
        for r, lab in enumerate(labs):
            jobs.append((len(jobs), x[r * k:(r + 1) * k], lab))
    init = (g64, g32, _all_outputs(g64), _all_outputs(g32), act_n)
    with mp.Pool(procs, _init, init) as pool:
        res = list(pool.imap(_image, jobs, chunksize=20))
    row.update(
        n_images=len(res),
        images_logit_diff=sum(r["logits_diff"] > 0 for r in res),
        logits_diff=sum(r["logits_diff"] for r in res),
        max_abs_logit_diff=max(r["max_abs"] for r in res),
        argmax_flips=sum(r["a64"] != r["a32"] for r in res),
        acc_f64=f"{sum(r['a64'] == r['lab'] for r in res) / len(res):.4f}",
        acc_f32=f"{sum(r['a32'] == r['lab'] for r in res) / len(res):.4f}",
        act_n=min(act_n, len(res)),
        acts_total=sum(r.get("acts_total", 0) for r in res),
        acts_diff=sum(r.get("acts_diff", 0) for r in res),
        first_div_elems=sum(r.get("first_div", 0) for r in res))
    assert row["zp_diff"] or not any(r["in_diff"] for r in res), "input quantization differs"
    return row


def merge_csv(rows: list[dict]) -> None:
    new = {r["label"] for r in rows}
    keep = []
    if CSV_PATH.exists():
        with CSV_PATH.open(newline="") as f:
            keep = [r for r in csv.DictReader(f) if r["label"] not in new]
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in keep + rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def arch_of(wpath: str) -> str:
    """Architecture from the checkpoint name <dataset>[_resnet]-<opt>-... (bench/train.py)."""
    return models.MODELS[os.path.basename(wpath).split("-")[0]][0]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", nargs="*", default=[], help="trained .mcg checkpoints")
    p.add_argument("--randinit", nargs="*", default=[], help="ARCH:SEED untrained models")
    p.add_argument("--fusion", choices=("on", "off", "both"), default="on")
    p.add_argument("--n", type=int, default=10000, help="test images per trained model")
    p.add_argument("--randinit-n", type=int, default=1000, help="test images per untrained model")
    p.add_argument("--act-n", type=int, default=100, help="images with the all-activation diff")
    p.add_argument("--calib", type=int, default=512)
    p.add_argument("--procs", type=int, default=None)
    a = p.parse_args(argv)
    specs = []
    for wpath in a.weights:
        arch = arch_of(wpath)
        meta = io.load_module(wpath, models.State(
            dict(models.MODELS.values())[arch](layout=ARCH[arch][1])))
        specs.append((Path(wpath).stem, arch, wpath, int(meta.get("seed", 0)), a.n))
    for spec in a.randinit:
        arch, seed = spec.split(":")
        specs.append((f"{arch}-randinit-s{seed}", arch, None, int(seed), a.randinit_n))
    fusions = ("on", "off") if a.fusion == "both" else (a.fusion,)
    for label, arch, wpath, seed, n in specs:
        for fu in fusions:
            t0 = time.monotonic()
            lab = label if fu == "on" else label + "-nofuse"
            row = measure(lab, arch, wpath, seed, fu, n, a.calib, a.act_n, a.procs)
            print({k: row[k] for k in COLUMNS}, f"({time.monotonic() - t0:.0f}s)", flush=True)
            merge_csv([row])


if __name__ == "__main__":
    main()
