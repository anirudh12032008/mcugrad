# Milestone 2 — Reference models trained end to end

Code at b777998. Python 3.14.5, macOS, fp32 C kernels via ctypes (`USE_C` dispatch).

## Scope delivered
- `mcugrad.models`: `mnist_cnn` (9122 params, NCHW) and `cifar_mobilenet` (NHWC, <150k params).
- `bench/train.py`: SGD+momentum / Adam, cosine LR, per-epoch jsonl + CSV logs, best-val `.mcg` checkpoint.
- `mcugrad.data`: MNIST / CIFAR-10 loaders with md5 verification (hashes in `data/HASHES.json`).

## MNIST — measured
`make m2-mnist` (= `python3 bench/train.py --dataset mnist --epochs 5`), seed 0, sgd lr=0.05,
batch 64, wd 0.0, no augmentation. Dataset hash `d18cfd466eb143ac…`.

| epoch | train_loss | train_acc | val_acc | wall_s (cumulative) |
|---|---|---|---|---|
| 1 | 0.1680 | 95.10% | 97.87% | 774 |
| 2 | 0.0628 | 98.05% | 98.37% | 1532 |
| 3 | 0.0456 | 98.59% | 98.63% | 2211 |
| 4 | 0.0356 | 98.94% | 98.67% | 3148 |
| 5 | 0.0309 | 99.09% | 98.70% | 3792 |

**Best val_acc: 98.70%** (10k MNIST test images). Log: `results/logs/mnist-sgd-s0.jsonl`,
curves: `results/train_curves.csv`, weights: `results/weights/mnist-sgd-s0.mcg`.

Wall time is pure-Python autograd driving C kernels on one CPU core; epoch time varied 600–940 s
across runs on a shared machine, so treat `wall_s` as indicative only.

### Seed spread (added 2026-09-22, code at 2e9403d)
`python3 bench/train.py --dataset mnist --epochs 5 --seed {1,2}`, identical recipe, run
concurrently with each other and with other benchmark jobs (hence ~2.2 h wall each).

| seed | best val_acc | final train_acc | epoch-1 train_loss | log |
|---|---|---|---|---|
| 0 | 98.70% | 99.09% | 0.168 | `mnist-sgd-s0.jsonl` |
| 1 | 97.16% | 96.83% | 0.536 | `mnist-sgd-s1.jsonl` |
| 2 | 98.77% | 98.78% | 0.185 | `mnist-sgd-s2.jsonl` |

Mean 98.21%, sample std 0.91 pp over 3 seeds (`bench/make_tables.py` -> `\SeedsMnistCnn*`).
Seed 1 is an outlier: its first logged batch loss was 3.90 against 3.02 for seed 2 (seed 0's
stdout was not kept; ln 10 = 2.30 is chance), its epoch-1 mean loss is 3x the other seeds', and
after 5 epochs its training accuracy is still 96.8%, so it is under-converged
under the fixed 5-epoch cosine schedule, not converged to a worse minimum. Not investigated
further here; a plausible cause is an unlucky initialisation scale for the linear head. The
seed-0 checkpoint remains the one carried through M3-M8.

An earlier 12-epoch attempt was stopped after 2 epochs and restarted at 5 epochs (the cosine schedule
depends on the epoch count). Its rows are preserved unedited in
`results/logs/mnist-sgd-s0-aborted12.{jsonl,csv}` and are not part of the result above.

## CIFAR-10
| model | epochs | best val_acc | final train_acc | wall |
|---|---|---|---|---|
| cifar_mobilenet | 40 | 0.8334 (epoch 40) | 0.8447 | 42 h 15 m |

Run id `cifar10-sgd-s0`: SGD+momentum, cosine schedule, `--augment`, seed 0, one CPU core
(same setup as MNIST above). Full per-epoch log: `results/logs/cifar10-sgd-s0.jsonl`; rows appended
to `results/train_curves.csv`; weights `results/weights/cifar10-sgd-s0.mcg`. Reproduce:
```
python3 bench/train.py --dataset cifar10 --epochs 40 --augment
```

## Verification
```
python3 -m pytest -q
282 passed, 4 skipped
```
