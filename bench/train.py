#!/usr/bin/env python3
"""Train an M2 reference model and log every epoch to results/.

    python3 bench/train.py --dataset mnist --epochs 12
    python3 bench/train.py --dataset cifar10 --epochs 40 --augment
    python3 bench/train.py --dataset sisfall --epochs 20 --augment

Writes results/logs/<run>.jsonl (header + one line per epoch), appends the same
numbers to results/train_curves.csv, and saves the best-val weights as .mcg.
numpy is allowed here (bench/, not core): it only touches raw uint8 images.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mcugrad  # noqa: E402
from mcugrad import io, models, ops, optim  # noqa: E402
from mcugrad.data import cifar10, dataset_hash, mnist, to_float_batches  # noqa: E402
from mcugrad.data import sisfall as sf  # noqa: E402
from mcugrad.logging import RunLogger, git_sha  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CURVES = os.path.join(ROOT, "results", "train_curves.csv")
CURVE_COLS = ["run", "dataset", "model", "seed", "epoch", "train_loss", "train_acc",
              "val_acc", "wall_s"]
# (mean, std) over all channels, on the [0,1] scale to_float_batches produces.
NORM = {"mnist": (0.1307, 0.3081), "cifar10": (0.4734, 0.2516), "sisfall": sf.NORM}
DEFAULT_LAYOUT = {"mnist": "NCHW", "cifar10": "NHWC", "sisfall": "NHWC"}
LOADERS = {"mnist": mnist, "cifar10": cifar10, "sisfall": sf.sisfall}
# Split used for val_acc / best-checkpoint selection. MNIST and CIFAR-10 have no val split and
# select on test (results/MILESTONE_9.md bounds the effect); SisFall has a subject-disjoint val.
VAL_SPLIT = {"mnist": "test", "cifar10": "test", "sisfall": "val"}
IMU_MAX_DEG = 15.0  # sisfall --augment: random 3-D rotation, each Euler angle in +-15 deg


def augment(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random crop from a 4-px zero pad + random horizontal flip. (N, H, W, C) uint8."""
    n, h, w, _ = images.shape
    padded = np.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)))
    oy, ox = rng.integers(0, 9, n), rng.integers(0, 9, n)
    out = np.empty_like(images)
    for i in range(n):
        out[i] = padded[i, oy[i]:oy[i] + h, ox[i]:ox[i] + w]
    flip = rng.random(n) < 0.5
    out[flip] = out[flip, :, ::-1]
    return out


def augment_imu(windows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotate each (1, T, 3) uint8-coded accelerometer window by a random small 3-D rotation,
    standing in for how differently the device sits on each wearer's belt."""
    a = np.deg2rad(rng.uniform(-IMU_MAX_DEG, IMU_MAX_DEG, (len(windows), 3)))
    c, s = np.cos(a), np.sin(a)
    one, zero = np.ones(len(a)), np.zeros(len(a))
    rx = np.stack([one, zero, zero, zero, c[:, 0], -s[:, 0], zero, s[:, 0], c[:, 0]], 1)
    ry = np.stack([c[:, 1], zero, s[:, 1], zero, one, zero, -s[:, 1], zero, c[:, 1]], 1)
    rz = np.stack([c[:, 2], -s[:, 2], zero, s[:, 2], c[:, 2], zero, zero, zero, one], 1)
    r = rz.reshape(-1, 3, 3) @ ry.reshape(-1, 3, 3) @ rx.reshape(-1, 3, 3)
    g = sf.decode(windows)  # (N, 1, T, 3)
    return sf.encode_g(np.einsum("nhtj,nij->nhti", g, r))


def skip_augment(rng: np.random.Generator, n: int, dataset: str = "cifar10") -> None:
    """Advance `rng` exactly as one `augment` call on n images would (for --resume)."""
    if dataset == "sisfall":
        rng.uniform(-IMU_MAX_DEG, IMU_MAX_DEG, (n, 3))
        return
    rng.integers(0, 9, n), rng.integers(0, 9, n)
    rng.random(n)


def prepare_resume(log_path: str, run: str, ckpt_epoch: int) -> dict:
    """Keep log/curve rows up to the checkpoint epoch; move later jsonl rows to
    <run>.interrupted.jsonl so no (run, epoch) is ever logged twice. Returns the
    checkpoint epoch's row."""
    with open(log_path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    keep, drop = [], []
    for ln in lines:
        (drop if json.loads(ln).get("epoch", 0) > ckpt_epoch else keep).append(ln)
    if drop:
        with open(log_path[:-len(".jsonl")] + ".interrupted.jsonl", "a", encoding="utf-8") as f:
            f.writelines(drop)
    with open(log_path, "w", encoding="utf-8") as f:
        f.writelines(keep)
    if os.path.exists(CURVES):
        with open(CURVES, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with open(CURVES, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, CURVE_COLS)
            w.writeheader()
            w.writerows(r for r in rows if r["run"] != run or int(r["epoch"]) <= ckpt_epoch)
    rows = [json.loads(ln) for ln in keep]
    last = max((r.get("epoch", 0) for r in rows), default=0)
    if last != ckpt_epoch:
        raise SystemExit(f"{log_path}: checkpoint is epoch {ckpt_epoch} but log has none")
    return next(r for r in rows if r.get("epoch") == ckpt_epoch) | {"last_logged": max(
        json.loads(ln).get("epoch", 0) for ln in lines)}


def correct(logits: Tensor, labels: list[int]) -> int:
    d, c = logits.data, logits.shape[1]
    return sum(max(range(c), key=lambda j: d[r * c + j]) == lab for r, lab in enumerate(labels))


def evaluate(model, images, labels, batch: int, layout: str, norm) -> float:
    model.eval()
    hits = 0
    for flat, shape, labs in to_float_batches(images, labels, batch, layout, norm):
        hits += correct(model(Tensor(flat, shape, layout=layout)), labs)
    return hits / len(labels)


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="default: 0.05 sgd / 1e-3 adam")
    p.add_argument("--opt", choices=("sgd", "adam"), default="sgd")
    p.add_argument("--wd", type=float, default=None, help="default: 5e-4 cifar10, 0 mnist")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layout", choices=("NCHW", "NHWC"), default=None)
    p.add_argument("--run", default=None, help="run id; default <dataset>-<opt>-s<seed>")
    p.add_argument("--out", default=None, help="jsonl path; default results/logs/<run>.jsonl")
    p.add_argument("--save", default=None, help="weights; default results/weights/<run>.mcg")
    p.add_argument("--limit-train", type=int, default=None, help="debug: use only N train images")
    p.add_argument("--augment", action="store_true",
                   help="cifar: random crop pad-4 + hflip; sisfall: random +-15 deg rotation")
    p.add_argument("--model", choices=sorted(models.MODELS), default=None,
                   help="models.MODELS key; default = --dataset (cifar10_resnet: ResNet-8)")
    p.add_argument("--resume", action="store_true",
                   help="continue <run> from its saved (best-val) .mcg; momentum restarts at 0")
    a = p.parse_args(argv)

    layout = a.layout or DEFAULT_LAYOUT[a.dataset]
    lr = a.lr if a.lr is not None else (1e-3 if a.opt == "adam" else 0.05)
    wd = a.wd if a.wd is not None else (5e-4 if a.dataset == "cifar10" else 0.0)
    run = a.run or f"{a.model or a.dataset}-{a.opt}-s{a.seed}"
    log_path = a.out or os.path.join(ROOT, "results", "logs", f"{run}.jsonl")
    save_path = a.save or os.path.join(ROOT, "results", "weights", f"{run}.mcg")

    mcugrad.seed(a.seed)
    load = LOADERS[a.dataset]
    tr_images, tr_labels = load(split="train")
    te_images, te_labels = load(split=VAL_SPLIT[a.dataset])
    if a.limit_train:
        tr_images, tr_labels = tr_images[:a.limit_train], tr_labels[:a.limit_train]

    model_name, build = models.MODELS[a.model or a.dataset]
    model = build(layout=layout)
    n_params = models.param_count(model)
    norm = NORM[a.dataset]
    steps_per_epoch = -(-len(tr_labels) // a.batch)
    opt = (optim.Adam(model.parameters(), lr=lr, weight_decay=wd) if a.opt == "adam"
           else optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd))
    sched = optim.cosine(lr, a.epochs * steps_per_epoch)
    aug_rng = np.random.default_rng(a.seed)

    print(f"run={run} model={model_name} params={n_params} layout={layout} "
          f"train={len(tr_labels)} {VAL_SPLIT[a.dataset]}={len(te_labels)} steps/epoch={steps_per_epoch} "
          f"opt={a.opt} lr={lr} wd={wd} augment={a.augment}")

    meta = {"seed": a.seed, "git": git_sha(), "dataset": a.dataset, "model": model_name,
            "dataset_hash": dataset_hash((tr_images, tr_labels)), "param_count": n_params,
            "layout": layout, "opt": a.opt, "lr": lr, "weight_decay": wd, "batch": a.batch,
            "epochs": a.epochs, "augment": a.augment, "val_split": VAL_SPLIT[a.dataset],
            "argv": sys.argv}

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    t0, step, best, start = time.monotonic(), 0, -1.0, 1
    if a.resume:
        ck = io.load_module(save_path, models.State(model))
        for k in ("seed", "model", "epochs", "lr", "batch", "augment", "layout", "opt"):
            if ck.get(k) != meta[k]:
                raise SystemExit(f"--resume: checkpoint {k}={ck.get(k)!r} != {meta[k]!r}")
        e = ck["epoch"]
        row = prepare_resume(log_path, run, e)
        start, step, best = e + 1, e * steps_per_epoch, ck["val_acc"]
        t0 -= row["wall_s"]
        if a.augment:
            for _ in range(e):
                skip_augment(aug_rng, len(tr_labels), a.dataset)
        # ponytail: optimizer state is not checkpointed; momentum restarts from zero.
        meta |= {"resumed_at_epoch": start, "from_checkpoint_epoch": e,
                 "last_logged_epoch": row["last_logged"], "optimizer_state": "reset"}
        print(f"resuming at epoch {start} from checkpoint epoch {e} "
              f"(val_acc={best:.4f}); discarded epochs {e + 1}..{row['last_logged']}")
    with RunLogger(log_path, meta) as logger:
        for epoch in range(start, a.epochs + 1):
            model.train()
            aug = augment_imu if a.dataset == "sisfall" else augment
            epoch_images = aug(tr_images, aug_rng) if a.augment else tr_images
            loss_sum, hits, seen, e0 = 0.0, 0, 0, time.monotonic()
            batches = to_float_batches(epoch_images, tr_labels, a.batch, layout, norm,
                                       shuffle=True, seed=a.seed * 1000 + epoch)
            for i, (flat, shape, labs) in enumerate(batches):
                logits = model(Tensor(flat, shape, layout=layout))
                loss = ops.cross_entropy(logits, labs)
                opt.zero_grad()
                loss.backward()
                optim.set_lr(opt, sched(step))
                opt.step()
                step += 1
                loss_sum += loss.item() * len(labs)
                hits += correct(logits, labs)
                seen += len(labs)
                if i % 20 == 0:
                    done = time.monotonic() - e0
                    eta = done / (i + 1) * (steps_per_epoch - i - 1)
                    print(f"\r  epoch {epoch} {i + 1}/{steps_per_epoch} "
                          f"loss={loss_sum / seen:.4f} acc={hits / seen:.4f} "
                          f"eta={fmt(eta)}   ", end="", file=sys.stderr, flush=True)
            print("\r" + " " * 78 + "\r", end="", file=sys.stderr)

            val_acc = evaluate(model, te_images, te_labels, a.batch, layout, norm)
            wall = time.monotonic() - t0
            row = {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": hits / seen,
                   "val_acc": val_acc, "wall_s": wall}
            logger.log(**row)
            append_curve(run, a.dataset, model_name, a.seed, row)
            eta = wall / epoch * (a.epochs - epoch)  # includes pre-resume epochs
            print(f"epoch {epoch}/{a.epochs} loss={row['train_loss']:.4f} "
                  f"train_acc={row['train_acc']:.4f} val_acc={val_acc:.4f} "
                  f"wall={fmt(wall)} eta={fmt(eta)}", flush=True)
            if val_acc > best:
                best = val_acc
                io.save_module(save_path, models.State(model), {**meta, "epoch": epoch,
                                                               "val_acc": val_acc})
    print(f"best val_acc={best:.4f}  weights={save_path}  log={log_path}")
    return 0


def append_curve(run, dataset, model_name, seed, row) -> None:
    os.makedirs(os.path.dirname(CURVES), exist_ok=True)
    new = not os.path.exists(CURVES)
    with open(CURVES, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, CURVE_COLS)
        if new:
            w.writeheader()
        w.writerow({"run": run, "dataset": dataset, "model": model_name, "seed": seed, **row})


if __name__ == "__main__":
    raise SystemExit(main())
