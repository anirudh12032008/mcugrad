#!/usr/bin/env python3
"""Profile N training steps of bench/train.py's loop and split wall time between the fp32 C
kernels (each wrapper in mcugrad._kernels timed) and everything else (Python), with a cProfile
top-N of Python self-time. Also prints a sha256 over all params after the last step, so two
builds can be compared for bit-identical fp32 training.

    python3 bench/profile_train.py --model mnist --steps 40
    python3 bench/profile_train.py --model cifar10 --steps 10 --top 15 --no-profile
"""
from __future__ import annotations

import argparse
import cProfile
import hashlib
import os
import pstats
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import DEFAULT_LAYOUT, NORM, augment, correct  # noqa: E402

import mcugrad  # noqa: E402
from mcugrad import _kernels as K  # noqa: E402
from mcugrad import models, ops, optim  # noqa: E402
from mcugrad.data import cifar10, mnist, to_float_batches  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

KT: dict[str, float] = defaultdict(float)


def _timed(name, fn):
    def call(*a):
        t = time.perf_counter()
        fn(*a)
        KT[name] += time.perf_counter() - t
    return call


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=sorted(models.MODELS), default="mnist")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--no-profile", action="store_true", help="wall split only (no cProfile)")
    a = p.parse_args()
    ds = "mnist" if a.model == "mnist" else "cifar10"
    layout, norm = DEFAULT_LAYOUT[ds], NORM[ds]
    mcugrad.seed(0)
    imgs, labs = (mnist if ds == "mnist" else cifar10)(split="train")
    imgs, labs = imgs[:a.steps * a.batch], labs[:a.steps * a.batch]
    model = models.MODELS[a.model][1](layout=layout)
    opt = optim.SGD(model.parameters(), lr=0.05, momentum=0.9,
                    weight_decay=0.0 if ds == "mnist" else 5e-4)
    for n in K.__all__:
        if n not in ("load", "build", "available"):
            setattr(K, n, _timed(n, getattr(K, n)))

    prof = None if a.no_profile else cProfile.Profile()
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    ep = imgs if ds == "mnist" else augment(imgs, np.random.default_rng(0))
    batches = to_float_batches(ep, labs, a.batch, layout, norm, shuffle=True, seed=1)
    t_data = time.perf_counter() - t0
    loss_sum = 0.0
    while True:
        td = time.perf_counter()
        b = next(batches, None)
        t_data += time.perf_counter() - td
        if b is None:
            break
        flat, shape, y = b
        logits = model(Tensor(flat, shape, layout=layout))
        loss = ops.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_sum += loss.item()
        correct(logits, y)
    if prof:
        prof.disable()
    wall = time.perf_counter() - t0
    h = hashlib.sha256()
    for q in model.parameters():
        h.update(q.data.tobytes())
    kt = sum(KT.values())
    print(f"model={a.model} steps={a.steps} batch={a.batch} wall={wall:.2f}s "
          f"({wall / a.steps * 1e3:.0f} ms/step) loss_sum={loss_sum!r}")
    print(f"params sha256={h.hexdigest()}")
    print(f"{'C kernels':<44}{kt:8.2f}s {100 * kt / wall:5.1f}%")
    for n, t in sorted(KT.items(), key=lambda kv: -kv[1]):
        print(f"  {n:<42}{t:8.2f}s {100 * t / wall:5.1f}%")
    print(f"{'data load + augment':<44}{t_data:8.2f}s {100 * t_data / wall:5.1f}%")
    rest = wall - kt - t_data
    print(f"{'Python (ops, autograd, optim, glue)':<44}{rest:8.2f}s {100 * rest / wall:5.1f}%")
    if prof:
        rows = [(v[2], f"{os.path.basename(k[0])}:{k[1]}:{k[2]}")
                for k, v in pstats.Stats(prof).stats.items()]  # v[2] = self time
        print("cProfile self-time top (profiler inflates Python time):")
        for t, name in sorted(rows, reverse=True)[:a.top]:
            print(f"  {t:8.2f}s  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
