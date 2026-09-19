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

An earlier 12-epoch attempt was stopped after 2 epochs and restarted at 5 epochs (the cosine schedule
depends on the epoch count). Its rows are preserved unedited in
`results/logs/mnist-sgd-s0-aborted12.{jsonl,csv}` and are not part of the result above.

## CIFAR-10 — PENDING
| model | epochs | val_acc |
|---|---|---|
| cifar_mobilenet | 40 | PENDING (dataset not downloaded here) |

The download failed with network errors in this environment; `data/cifar-10-python.tar.gz.part` is a
truncated 12 MB partial (full file is ~170 MB, md5 `c58f30108f718f92721af3b95e74349a`) and is not used.
To produce the number:
```
rm data/cifar-10-python.tar.gz.part
python3 bench/train.py --dataset cifar10 --epochs 40 --augment   # downloads + md5-checks, then trains
```
This appends to `results/train_curves.csv` and writes `results/logs/cifar10-sgd-s0.jsonl`; replace the
PENDING cell above with the resulting best val_acc.

## Verification
```
python3 -m pytest -q
282 passed, 4 skipped
```
