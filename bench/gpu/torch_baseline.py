#!/usr/bin/env python3
"""PyTorch baseline on the same GPU, the same graphs, the same trained weights (decision D2).

    python3 bench/gpu/torch_baseline.py [--out results/gpu_bench_torch.csv]

The ONLY file in the repo that imports torch. It executes the identical optimized fp32 IR graph
(mcugrad/ir/OPS.md) node by node with torch.nn.functional -- so cuDNN / cuBLAS do the work --
rather than a hand-rebuilt nn.Module, so both sides compute exactly the same function.
NHWC activations stay NHWC: a conv sees x.permute(0, 3, 1, 2), which is a channels_last view, the
layout cuDNN's NHWC kernels take without a copy.

Precision is pinned to IEEE fp32 (no TF32; PyTorch 2.15 CUDA notes: cuDNN conv TF32 defaults to
on). Before any timing, each model's output is checked against ir.interp under the §5 bound.
Two rows per config: impl "torch_eager" and "torch_cudagraph" (torch.cuda.graph capture and
replay, the documented pattern with a side-stream warm-up). Timing: torch.cuda.Event, then
synchronize, 20 warm-up iterations discarded, 30 windows, median per inference.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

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

from mcugrad.ir import interp  # noqa: E402

WARMUP, REPEATS, MIN_WINDOW_MS = 20, 30, 2.0


def pin_ieee_fp32() -> str:
    """New fp32_precision API where it exists (never mixed with the old allow_tf32 flags)."""
    if hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        return "fp32_precision=ieee"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return "allow_tf32=False"


def compile_graph(g, dev):
    """-> f(x) running graph g with torch ops; weights converted once, on the device."""
    T = {k: torch.tensor(list(c.data), dtype=torch.float32).reshape(c.shape).to(dev) for k, c in g.consts.items()}
    W = {}
    for n in g.nodes:
        if n.op in ("conv2d", "conv2d_fused"):
            assert n.attrs.get("weight_layout") == "OHWI" and n.attrs.get("layout") == "NHWC"
            W[n.inputs[1]] = T[n.inputs[1]].permute(0, 3, 1, 2).contiguous()  # OHWI -> OIHW

    def f(x):
        env = {g.inputs[0]: x}

        def val(k):
            return env[k] if k in env else T[k]

        for n in g.nodes:
            a, op, xin = n.attrs, n.op, val(n.inputs[0])
            if op in ("conv2d", "conv2d_fused"):
                b = T[n.inputs[2]] if a.get("has_bias") else None
                y = F.conv2d(xin.permute(0, 3, 1, 2), W[n.inputs[1]], b, tuple(a.get("stride", (1, 1))),
                             tuple(a.get("pad", (0, 0))), 1, a.get("groups", 1)).permute(0, 2, 3, 1)
                y = F.relu(y) if a.get("has_relu") else y
            elif op in ("matmul", "matmul_fused"):
                y = xin @ T[n.inputs[1]]
                y = y + T[n.inputs[2]] if a.get("has_bias") else y
                y = F.relu(y) if a.get("has_relu") else y
            elif op in ("maxpool2d", "avgpool2d"):
                k, s, p = tuple(a["kernel"]), tuple(a.get("stride", a["kernel"])), tuple(a.get("pad", (0, 0)))
                xc = xin.permute(0, 3, 1, 2)
                y = (F.max_pool2d(xc, k, s, p) if op == "maxpool2d"
                     else F.avg_pool2d(xc, k, s, p, count_include_pad=True)).permute(0, 2, 3, 1)
            elif op == "bias_add":
                shp = [1] * xin.dim()
                shp[a.get("axis", 1) % xin.dim()] = -1
                y = xin + T[n.inputs[1]].reshape(shp)
            elif op in ("relu", "relu6"):
                y = F.relu(xin) if op == "relu" else F.relu6(xin)
            elif op in ("add", "mul"):
                y = xin + val(n.inputs[1]) if op == "add" else xin * val(n.inputs[1])
                y = F.relu(y) if a.get("has_relu") else y
            elif op == "transpose":
                y = xin.permute(*a["perm"])
            elif op == "reshape":
                y = xin.reshape(tuple(a["shape"]))
            elif op == "flatten":
                y = xin.reshape(xin.shape[0], -1)
            elif op == "pad":
                pads = [v for d in reversed(range(xin.dim())) for v in (a["before"][d], a["after"][d])]
                y = F.pad(xin, pads, value=float(a.get("value", 0.0)))
            elif op == "softmax":
                y = torch.softmax(xin, a.get("axis", -1))
            else:
                raise NotImplementedError(op)
            env[n.outputs[0]] = y
        return env[g.outputs[0]]

    return f


def time_windows(step, iters) -> list[float]:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    out = []
    for _ in range(REPEATS):
        start.record()
        for _ in range(iters):
            step()
        end.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end))
    return out


def measure(step) -> tuple[dict, int]:
    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    probe = time_windows(step, 1)[:3]
    iters = max(1, min(10000, math.ceil(MIN_WINDOW_MS / max(min(probe), 1e-4))))
    return per_inference(time_windows(step, iters), iters), iters


def within(y, r) -> bool:
    scale = max(abs(v) for v in r)
    return len(y) == len(r) and all(abs(p - q) <= 1e-4 * abs(q) + 1e-4 * scale for p, q in zip(y, r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", default=os.path.join(RESULTS, "gpu_bench_torch.csv"))
    a = ap.parse_args()
    dev = torch.device("cuda")
    prec = pin_ieee_fp32()
    torch.backends.cudnn.benchmark = True  # cuDNN picks its fastest algorithm per shape
    ident = f"{gpu_id()} | torch {torch.__version__} cuDNN {torch.backends.cudnn.version()} {prec} benchmark=True"
    sha, rows = git_sha(), []
    for name in a.models.split(","):
        p = prepare(name)
        g, xs, shape = p["g32"], p["x32"], p["shape"]
        f = compile_graph(g, dev)
        with torch.no_grad():
            ok = all(within(f(torch.tensor(list(x)).reshape(shape).to(dev)).flatten().cpu().tolist(),
                            interp.run(g, {g.inputs[0]: (x, shape)})[g.outputs[0]][0]) for x in xs)
            for n in BATCHES:
                xh = torch.tensor(list(batch_input(xs, n))).reshape((n, *shape[1:]))
                xd = xh.to(dev)
                # CUDA Graph: warm up on a side stream, capture once, replay (PyTorch CUDA notes)
                static_x = xd.clone()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        f(static_x)
                torch.cuda.current_stream().wait_stream(s)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    static_y = f(static_x)
                cg.replay()
                torch.cuda.synchronize()
                gok = ok and torch.equal(static_y, f(static_x))

                def eager_e2e(xh=xh):
                    return f(xh.to(dev)).cpu()

                def graph_e2e(cg=cg, static_x=static_x, static_y=static_y, xh=xh):
                    static_x.copy_(xh.to(dev))
                    cg.replay()
                    return static_y.cpu()

                variants = {("torch_eager", "device"): (lambda xd=xd: f(xd)), ("torch_eager", "e2e"): eager_e2e,
                            ("torch_cudagraph", "device"): cg.replay, ("torch_cudagraph", "e2e"): graph_e2e}
                for (impl, mode), step in variants.items():
                    st, iters = measure(step)
                    rows.append(dict(impl=impl, precision="fp32", model=name, batch=n, mode=mode, opts="none",
                                     median_ms=f"{st['median_ms']:.5f}", p25_ms=f"{st['p25_ms']:.5f}",
                                     p75_ms=f"{st['p75_ms']:.5f}", throughput_per_s=f"{n / (st['median_ms'] / 1e3):.1f}",
                                     iters=iters, repeats=REPEATS, warmup=WARMUP,
                                     correct=int(gok if impl == "torch_cudagraph" else ok), device=ident, git=sha))
                    print(rows[-1], flush=True)
    write_csv(a.out, rows)


if __name__ == "__main__":
    main()
