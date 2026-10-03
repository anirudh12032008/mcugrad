#!/usr/bin/env python3
"""Differential fuzzer: random small CNNs -> emitted C99 vs the bit-exact int8 simulator.

    python3 bench/fuzz_codegen.py [--n 1000] [--start 0] [--inputs 8] [--out results/fuzz_codegen.csv]

Each seed builds a random but valid ``nn.Module`` from the ops the compiler claims to support
(mcugrad/ir/OPS.md, mcugrad/quant/QUANT.md, mcugrad/codegen/CODEGEN.md), with random weights and
random BN statistics, and runs the real pipeline:

    trace -> passes.optimize (fusion on or off) -> collect_ranges (random calibration data)
    -> quantize (per-channel or per-tensor) -> codegen.emit -> cc -std=c99 -Wall -Wextra
    -pedantic -Werror (codegen.hosttest.compile_and_load) -> model_run on random int8 inputs

and asserts every output byte equals ``mcugrad.quant.sim.run_int8`` (pure-Python int8ops). As a
report-only sanity check it also runs the fp32 optimized graph (``ir.interp``) on the dequantized
calibration inputs (whose activations are inside the calibrated ranges) and records the max error in output LSBs and argmax agreement.

RANDOM WEIGHTS, RANDOM DATA: this tests the compiler, never accuracy. Writes one CSV row per
seed (schema in results/schema.md) and refreshes the summary block in results/notes/fuzz_codegen.md.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
import tempfile
import time
import traceback
from array import array
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mcugrad  # noqa: E402
from mcugrad import nn, ops  # noqa: E402
from mcugrad.codegen import emit  # noqa: E402
from mcugrad.codegen.hosttest import compile_and_load, run_c  # noqa: E402
from mcugrad.ir import interp  # noqa: E402
from mcugrad.ir.nodes import prod  # noqa: E402
from mcugrad.ir.passes import PIPELINE, fuse, optimize  # noqa: E402
from mcugrad.ir.trace import trace  # noqa: E402
from mcugrad.quant import collect_ranges, quantize, quantize_input, run_int8  # noqa: E402
from mcugrad.quant.int8ops import conv_kernel  # noqa: E402
from mcugrad.quant.quantize import PadValueOutOfRange  # noqa: E402
from mcugrad.quant.sim import dequantize  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

FIELDS = ["seed", "layout", "batch", "fuse", "per_channel", "input_shape", "n_nodes", "op_mix",
          "features", "stage", "error", "compile_ok", "n_inputs", "n_mismatched_inputs",
          "n_mismatched_logits", "n_logits", "ir_vs_eager_rel_err", "fp32_max_err_lsb", "fp32_argmax_agree", "wall_s"]


# ---------------------------------------------------------------- tiny modules for the generator
class Fn(nn.Module):
    """A parameter-free step (relu, pad, layout-switching transpose, softmax, flatten)."""

    def __init__(self, f):
        self.f = f

    def forward(self, x):
        return self.f(x)


class Residual(nn.Module):
    """relu?(body(x) + (x | proj(x))); body/proj preserve (or equally stride) H, W."""

    def __init__(self, body, proj, relu):
        self.body, self.proj, self.relu = body, proj, relu

    def forward(self, x):
        y = self.body(x) + (x if self.proj is None else self.proj(x))
        return ops.relu(y) if self.relu else y


# ---------------------------------------------------------------- generator
def _out(n, k, s, p):
    return (n + 2 * p - k) // s + 1


def _randomize(r: random.Random, t: Tensor, zero_rows: int = 0) -> None:
    """Rescale an nn-initialised weight so layers get varied ranges; optionally zero some
    output channels entirely (exercises the scale-0 -> 1.0 path)."""
    s = r.choice([0.2, 0.5, 1.0, 1.0, 2.0, 4.0])
    t.data = array(t.data.typecode, [v * s for v in t.data])
    rows = t.shape[0]
    per = len(t.data) // rows
    for o in r.sample(range(rows), min(zero_rows, rows - 1)):
        for i in range(o * per, (o + 1) * per):
            t.data[i] = 0.0


def _bn(r: random.Random, c: int) -> nn.BatchNorm2d:
    bn = nn.BatchNorm2d(c)
    bn.weight.data = array("f", [r.choice([-1, 1]) * r.uniform(0.3, 2.0) for _ in range(c)])
    bn.bias.data = array("f", [r.gauss(0, 0.5) for _ in range(c)])
    bn.running_mean.data = array("f", [r.gauss(0, 0.5) for _ in range(c)])
    bn.running_var.data = array("f", [r.uniform(0.2, 3.0) for _ in range(c)])
    return bn


class Gen:
    """Tracks the current activation (C, H, W, layout) while appending random valid layers."""

    def __init__(self, r: random.Random, C, H, W, layout):
        self.r, self.C, self.H, self.W, self.layout = r, C, H, W, layout
        self.layers: list[nn.Module] = []
        self.tags: Counter = Counter()

    def conv(self, into: list | None = None, O=None, k=None, stride=None, pad=None, groups=None,
             allow_bn=True, allow_relu=True) -> bool:
        r = self.r
        C, H, W = self.C, self.H, self.W
        if k is None:
            kh = r.choice([1, 1, 2, 3, 3, 3, 5])
            kw = kh if r.random() < 0.75 else r.choice([1, 2, 3, 5])
            k = (kh, kw)
        if stride is None:
            stride = (r.choice([1, 1, 1, 2, 3]),) * 2 if r.random() < 0.85 else (r.randint(1, 3), r.randint(1, 3))
        if pad is None:
            pad = (r.randint(0, k[0] - 1), r.randint(0, k[1] - 1))
        if groups is None:
            divs = [g for g in range(2, C) if C % g == 0]
            u = r.random()
            groups = C if u < 0.3 and C > 1 else (r.choice(divs) if u < 0.45 and divs else 1)
        if O is None:
            O = C * r.choice([1, 1, 2]) if groups == C and C > 1 else groups * r.randint(1, max(1, 8 // groups))
        OH, OW = _out(H, k[0], stride[0], pad[0]), _out(W, k[1], stride[1], pad[1])
        if OH < 1 or OW < 1 or O * OH * OW > 1024:
            return False
        bias = r.random() < 0.5
        m = nn.Conv2d(C, O, k, stride=stride, padding=pad, groups=groups, bias=bias, layout=self.layout)
        _randomize(r, m.weight, zero_rows=1 if r.random() < 0.1 else 0)
        if bias:
            m.bias.data = array("f", [r.gauss(0, 0.5) for _ in range(O)])
        dst = self.layers if into is None else into
        dst.append(m)
        t = self.tags
        t["conv"] += 1
        t[f"conv_k{k[0]}x{k[1]}"] += 1
        t["conv_stride>1"] += max(stride) > 1
        t["conv_asym_stride"] += stride[0] != stride[1]
        t["conv_pad>0"] += max(pad) > 0
        t["conv_asym_pad"] += pad[0] != pad[1]
        t["conv_nonsquare_k"] += k[0] != k[1]
        t["conv_bias"] += bias
        t["conv_zero_channel"] += any(not any(m.weight.data[i * len(m.weight.data) // O:(i + 1) * len(m.weight.data) // O])
                                      for i in range(O))
        if groups == C and C > 1:
            t["conv_depthwise" if O == C else "conv_depthwise_mult2"] += 1
        elif groups > 1:
            t["conv_grouped"] += 1
        t["conv_window>input"] += k[0] > H or k[1] > W
        self.C, self.H, self.W = O, OH, OW
        if allow_bn and r.random() < 0.5:
            dst.append(_bn(r, O))
            t["batchnorm"] += 1
        if allow_relu and r.random() < 0.6:
            dst.append(nn.ReLU())
            t["relu_after_conv"] += 1
        return True

    def pool(self) -> bool:
        r = self.r
        kh = r.randint(1, 3)
        kw = kh if r.random() < 0.75 else r.randint(1, 3)
        stride = None if r.random() < 0.5 else (r.randint(1, 3), r.randint(1, 3))
        sh, sw = stride or (kh, kw)
        pad = (r.randint(0, kh // 2), r.randint(0, kw // 2)) if r.random() < 0.4 else (0, 0)
        OH, OW = _out(self.H, kh, sh, pad[0]), _out(self.W, kw, sw, pad[1])
        if OH < 1 or OW < 1:
            return False
        kind = r.choice(["max", "avg"])
        cls = nn.MaxPool2d if kind == "max" else nn.AvgPool2d
        self.layers.append(cls((kh, kw), stride, pad))
        self.tags[f"{kind}pool"] += 1
        self.tags[f"{kind}pool_pad>0"] += max(pad) > 0
        self.tags[f"{kind}pool_stride!=kernel"] += (sh, sw) != (kh, kw)
        self.H, self.W = OH, OW
        return True

    def pad(self) -> bool:
        r = self.r
        b = [r.randint(0, 2) for _ in range(4)]
        if self.C * (self.H + b[0] + b[1]) * (self.W + b[2] + b[3]) > 1024:
            return False
        value = 0.0 if r.random() < 0.85 else round(r.uniform(-1, 1), 3)
        hw = [(b[0], b[1]), (b[2], b[3])]
        spec = [(0, 0), (0, 0), *hw] if self.layout == "NCHW" else [(0, 0), *hw, (0, 0)]
        self.layers.append(Fn(lambda x, s=spec, v=value: x.pad(s, v)))
        self.tags["pad"] += 1
        self.tags["pad_nonzero_value"] += value != 0.0
        self.H += b[0] + b[1]
        self.W += b[2] + b[3]
        return True

    def relu(self) -> bool:
        self.layers.append(nn.ReLU())
        self.tags["relu_standalone"] += 1
        return True

    def switch_layout(self) -> bool:
        to = "NHWC" if self.layout == "NCHW" else "NCHW"
        perm = (0, 2, 3, 1) if to == "NHWC" else (0, 3, 1, 2)
        self.layers.append(Fn(lambda x, p=perm, lo=to: x.transpose(p, lo)))
        self.layout = to
        self.tags["layout_switch"] += 1
        return True

    def reshape4d(self) -> bool:
        """Fold W into H: a 4-D -> 4-D reshape (an alias in the C, element order in the IR)."""
        if self.layout == "NCHW":
            self.layers.append(Fn(lambda x: x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3], 1)))
        else:
            self.layers.append(Fn(lambda x: x.reshape(x.shape[0], x.shape[1] * x.shape[2], 1, x.shape[3])))
        self.H, self.W = self.H * self.W, 1
        self.tags["reshape_4d"] += 1
        return True

    def residual(self) -> bool:
        r = self.r
        C, H, W = self.C, self.H, self.W
        body: list[nn.Module] = []
        proj = None
        k = r.choice([1, 3, 3, 5])
        if r.random() < 0.5:  # identity skip: body keeps C, H, W
            ok = self.conv(body, O=C, k=(k, k), stride=(1, 1), pad=(k // 2, k // 2), groups=1)
            if ok and r.random() < 0.5:
                ok = self.conv(body, O=C, k=(3, 3), stride=(1, 1), pad=(1, 1), allow_relu=False)
            self.tags["residual_identity"] += ok
        else:  # projection skip: 1x1 conv (+bn) with the same stride as the body
            s = r.choice([1, 2])
            O = r.randint(1, 8)
            ok = self.conv(body, O=O, k=(k, k), stride=(s, s), pad=(k // 2, k // 2), groups=1)
            sub = Gen(r, C, H, W, self.layout)
            ok = ok and sub.conv(None, O=O, k=(1, 1), stride=(s, s), pad=(0, 0), groups=1, allow_relu=False)
            if ok:
                proj = nn.Sequential(*sub.layers)
                self.tags.update(sub.tags)
                self.tags["residual_projection"] += 1
        if not ok:
            self.C, self.H, self.W = C, H, W
            return False
        relu = r.random() < 0.6
        self.layers.append(Residual(nn.Sequential(*body), proj, relu))
        self.tags["add"] += 1
        self.tags["add_relu"] += relu
        return True


def generate(seed: int):
    """-> (module, input_shape, layout, cfg dict, tags Counter). Deterministic in `seed`."""
    r = random.Random(seed)
    mcugrad.seed(seed)  # nn init draws from the global stdlib RNG
    layout = r.choice(["NCHW", "NHWC"])
    N = 1 if r.random() < 0.8 else 2
    C, H, W = r.randint(1, 4), r.randint(3, 12), r.randint(3, 12)
    shape = (N, C, H, W) if layout == "NCHW" else (N, H, W, C)
    g = Gen(r, C, H, W, layout)
    steps = [g.conv] * 5 + [g.pool] * 2 + [g.residual] * 2 + [g.pad, g.relu, g.switch_layout, g.reshape4d]
    for _ in range(r.randint(1, 5)):
        r.choice(steps)()
    if not g.tags["conv"]:
        g.conv()
    g.tags["batch2"] += N == 2
    head = r.random()
    if head < 0.1:  # 4-D graph output
        g.tags["output_4d"] += 1
    else:
        if head < 0.35 and (g.H > 1 or g.W > 1):  # global average pool
            g.layers.append(nn.AvgPool2d((g.H, g.W)))
            g.tags["global_avgpool"] += 1
            g.H = g.W = 1
        K = g.C * g.H * g.W
        g.layers.append(nn.Flatten())
        n_fc = 1 if r.random() < 0.7 else 2
        for i in range(n_fc):
            M = r.randint(2, 12)
            bias = r.random() < 0.8
            lin = nn.Linear(K, M, bias=bias)
            _randomize(r, lin.weight)
            g.layers.append(lin)
            g.tags["linear"] += 1
            g.tags["linear_nobias"] += not bias
            if i + 1 < n_fc and r.random() < 0.7:
                g.layers.append(nn.ReLU())
                g.tags["relu_after_linear"] += 1
            K = M
        if r.random() < 0.3:
            g.layers.append(Fn(ops.softmax))
            g.tags["softmax"] += 1
    cfg = {"layout": layout, "batch": N, "fuse": r.random() < 0.75, "per_channel": r.random() < 0.8,
           "calib": r.randint(2, 4), "in_scale": r.choice([0.5, 1.0, 3.0]), "in_shift": r.uniform(-1, 1)}
    g.tags["fusion_off"] += not cfg["fuse"]
    g.tags["per_tensor"] += not cfg["per_channel"]
    return nn.Sequential(*g.layers), shape, layout, cfg, g.tags


# ---------------------------------------------------------------- one case
def _int8_tags(gq) -> Counter:
    """What the int8 graph actually contains: op counts and the C conv kernel each conv picks."""
    t = Counter()
    for n in gq.nodes:
        t[f"op:{n.op}"] += 1
        if n.op.startswith("conv2d"):
            O, KH, KW, _ = gq.consts[n.inputs[1]].shape
            C = gq.values[n.inputs[0]].shape[3]
            t["kernel:" + conv_kernel(KH, KW, *n.attrs.get("pad", (0, 0)), n.attrs.get("groups", 1), C, O)] += 1
    return t


def run_case(seed: int, n_inputs: int = 8, workdir: str | None = None, case=None) -> dict:
    """Build, compile and compare one random model, or `case` (a `generate()`-shaped tuple, for
    hand-written reproducers). Never raises: failures land in `stage`/`error`."""
    t0 = time.perf_counter()
    row = {k: "" for k in FIELDS}
    row.update(seed=seed, compile_ok=0, n_inputs=0, n_mismatched_inputs=0, n_mismatched_logits=0, n_logits=0)
    stage = "generate"
    try:
        model, shape, layout, cfg, tags = case or generate(seed)
        row.update(layout=layout, batch=cfg["batch"], fuse=int(cfg["fuse"]),
                   per_channel=int(cfg["per_channel"]), input_shape="x".join(map(str, shape)))
        r = random.Random(seed ^ 0x5EED)

        def f32_input():
            return array("f", [r.gauss(0, 1) * cfg["in_scale"] + cfg["in_shift"] for _ in range(prod(shape))])

        stage = "trace"
        g = trace(model, Tensor(f32_input(), shape, layout=layout))
        stage = "optimize"
        g = optimize(g, None if cfg["fuse"] else [p for p in PIPELINE if p is not fuse.run])
        stage = "calibrate"
        calib = [f32_input() for _ in range(cfg["calib"])]
        ranges = collect_ranges(g, [{g.inputs[0]: (c, shape)} for c in calib],
                                use_c=interp.c_available())
        stage = "ir_semantics"  # trace + passes must compute the eager function (fold_bn ~1e-5)
        ye = model(Tensor(calib[0], shape, layout=layout)).data
        yi = interp.run(g, {g.inputs[0]: (calib[0], shape)})[g.outputs[0]][0]
        rel = max(abs(a - b) for a, b in zip(ye, yi)) / (1e-6 + max(abs(v) for v in ye))
        row["ir_vs_eager_rel_err"] = f"{rel:.1e}"
        if len(ye) != len(yi) or rel > 1e-3:
            raise AssertionError(f"optimized IR != eager model (rel err {rel:.2e})")
        stage = "quantize"
        gq = quantize(g, ranges, per_channel=cfg["per_channel"])
        tags.update(_int8_tags(gq))
        row["n_nodes"] = len(gq.nodes)
        row["op_mix"] = ";".join(f"{k[3:]}:{v}" for k, v in sorted(tags.items()) if k.startswith("op:"))
        row["features"] = ";".join(f"{k}:{v}" for k, v in sorted(tags.items()) if v and not k.startswith("op:"))
        stage = "emit"
        files = emit(gq, model_name=f"fuzz_{seed}")
        code = re.sub(r"/\*.*?\*/", "", files["model.c"], flags=re.S)
        for bad in ("malloc", "float", "double", "math.h"):
            if bad in code:
                raise AssertionError(f"model.c contains {bad!r}")
        stage = "compile"
        lib = compile_and_load(files, workdir or tempfile.mkdtemp(prefix=f"mcugrad_fuzz_{seed}_"))
        row["compile_ok"] = 1

        stage = "run"
        q = gq.values[gq.inputs[0]].quant
        xs_zp, x_zp = q["scale"][0], q["zero_point"][0]
        # uniform random int8 bytes, then the calibration inputs themselves: their activations
        # are inside the calibrated ranges, so the fp32 check measures rounding, not clipping
        n_uniform = max(0, n_inputs - len(calib))
        xs = [array("b", [r.randint(-128, 127) for _ in range(prod(shape))]) for _ in range(n_uniform)]
        xs += [quantize_input(c, xs_zp, x_zp) for c in calib[:n_inputs - n_uniform]]
        out_name = gq.outputs[0]
        oq = gq.values[out_name].quant
        o_scale, o_zp = oq["scale"][0], oq["zero_point"][0]
        errs, agree, rows_total = [], 0, 0
        for i, x in enumerate(xs):
            yc = run_c(lib, x)
            ys = run_int8(gq, {gq.inputs[0]: (x, shape)})[out_name]
            bad = sum(a != b for a, b in zip(yc, ys)) + abs(len(yc) - len(ys))
            row["n_logits"] += len(ys)
            row["n_mismatched_logits"] += bad
            row["n_mismatched_inputs"] += bad > 0
            row["n_inputs"] += 1
            if i >= n_uniform:  # fp32 sanity check on calibration inputs only (report-only)
                yf, _ = interp.run(g, {g.inputs[0]: (dequantize(x, xs_zp, x_zp), shape)})[g.outputs[0]]
                yd = dequantize(yc, o_scale, o_zp)
                errs.append(max(abs(a - b) for a, b in zip(yd, yf)) / o_scale)
                oshape = gq.values[out_name].shape
                if len(oshape) == 2:
                    M = oshape[1]
                    for n in range(oshape[0]):
                        rows_total += 1
                        agree += (max(range(M), key=lambda j: yc[n * M + j])
                                  == max(range(M), key=lambda j: yf[n * M + j]))
        row["fp32_max_err_lsb"] = f"{max(errs):.2f}" if errs else ""
        row["fp32_argmax_agree"] = f"{agree}/{rows_total}" if rows_total else ""
        stage = "ok" if row["n_mismatched_logits"] == 0 else "mismatch"
    except PadValueOutOfRange as e:  # documented refusal, not a bug: the model is unsupported
        stage, row["error"] = "rejected", f"{type(e).__name__}: {e}"[:300]
    except Exception as e:  # noqa: BLE001 -- every failure is a fuzz finding, recorded not raised
        row["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:300]
        if os.environ.get("FUZZ_TRACEBACK"):
            traceback.print_exc()
    row["stage"] = stage
    row["wall_s"] = f"{time.perf_counter() - t0:.2f}"
    return row


# ---------------------------------------------------------------- summary
def summarize(rows: list[dict]) -> str:
    n = len(rows)
    st = Counter(r["stage"] for r in rows)
    feats: Counter = Counter()
    for r in rows:
        for kv in filter(None, (r["features"] + ";" + ";".join(
                "op:" + x for x in r["op_mix"].split(";") if x)).split(";")):
            k, _, v = kv.rpartition(":")
            feats[k] += int(v) > 0
    errs = sorted(float(r["fp32_max_err_lsb"]) for r in rows if r["fp32_max_err_lsb"])
    ag = [tuple(map(int, r["fp32_argmax_agree"].split("/"))) for r in rows if r["fp32_argmax_agree"]]

    def pct(p):
        return f"{errs[min(len(errs) - 1, int(p * len(errs)))]:.2f}" if errs else "n/a"

    lines = [f"- cases: {n} (seeds {rows[0]['seed']}..{rows[-1]['seed']})" if rows else "- cases: 0",
             "- outcome: " + ", ".join(f"{k} {v}" for k, v in sorted(st.items())),
             f"- compiled with -Werror: {sum(int(r['compile_ok']) for r in rows)}",
             f"- inputs compared: {sum(int(r['n_inputs']) for r in rows)}, output bytes compared: "
             f"{sum(int(r['n_logits']) for r in rows)}, mismatched bytes: "
             f"{sum(int(r['n_mismatched_logits']) for r in rows)}",
             f"- fp32 vs int8 max error (output LSBs, per case, report-only): median {pct(0.5)}, "
             f"p90 {pct(0.9)}, max {errs[-1] if errs else 'n/a'}",
             f"- fp32 vs int8 argmax agreement: {sum(a for a, _ in ag)}/{sum(b for _, b in ag)}",
             "", "| feature | cases exercising it |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in sorted(feats.items())]
    return "\n".join(lines)


def _update_notes(path: str, text: str) -> None:
    if not os.path.exists(path):
        return
    src = open(path).read()
    new = re.sub(r"(<!-- fuzz:summary -->\n).*?(<!-- /fuzz:summary -->)",
                 lambda m: m.group(1) + text + "\n" + m.group(2), src, flags=re.S)
    with open(path, "w") as f:
        f.write(new)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--inputs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fuzz_codegen.csv"))
    ap.add_argument("--notes", default=os.path.join(ROOT, "results", "notes", "fuzz_codegen.md"))
    a = ap.parse_args(argv)
    rows = []
    t0 = time.perf_counter()
    for seed in range(a.start, a.start + a.n):
        row = run_case(seed, a.inputs)
        rows.append(row)
        if row["stage"] != "ok":
            print(f"seed {seed}: {row['stage']} {row['error']} mismatched={row['n_mismatched_logits']}",
                  flush=True)
        if (seed - a.start + 1) % 50 == 0:
            print(f"... {seed - a.start + 1}/{a.n} cases, {time.perf_counter() - t0:.0f} s", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    text = summarize(rows)
    _update_notes(a.notes, text)
    print(text)
    return 0 if all(r["stage"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
