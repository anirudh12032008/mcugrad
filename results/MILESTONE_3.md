# Milestone 3 — Graph IR + optimization passes, verified on the trained model

Code at 14057b7 (bench run on top of it, uncommitted). Python 3.14.5, macOS. Reference is eager
fp32 with the **pure-Python kernels** (`USE_C` off): the C kernels accumulate in f32 and are not
bit-identical to the interpreter, so bit-identity is defined against the Python path.

## Scope delivered
- `mcugrad.ir`: SSA graph (`nodes.py`), shape inference, tracer (`trace.py`, records from
  `tensor.result`), pure-Python reference interpreter (`interp.py`), `verify_bit_identical` /
  `verify_close`.
- Passes (`mcugrad.ir.passes`, pipeline order): `fold_const` → `fold_bn` → `fuse`
  (conv/matmul + bias + relu) → `layout` (everything NHWC, OIHW weights re-packed to OHWI,
  transposes inserted at NCHW boundaries) → `dce`.
- `bench/bench_ir.py` → `results/ir.csv` (schema in `results/schema.md`).
- `tests/test_trace.py::test_trace_reference_models`: the two real `mcugrad.models` graphs trace
  bit-identically, optimize to one `conv2d_fused` per conv, all conv/pool nodes NHWC, and verify
  within tolerance. Tracing the trained checkpoint exposed no tracer bug (the pool dimension
  recovery works for both models), so no fix was needed.

## Measured (`python3 bench/bench_ir.py`)
`mnist_cnn` = `results/weights/mnist-sgd-s0.mcg` (git b777998, epoch 5) on the first 1000 MNIST
test images; `cifar_mobilenet_randinit` = random-init weights (`mcugrad.seed(0)`) on 100 random
NHWC inputs, because there is no CIFAR-10 checkpoint yet (M2 PENDING).

| model | stage | nodes | consts | bit-exact mismatches | max rel err | argmax agree |
|---|---|---|---|---|---|---|
| mnist_cnn | traced | 11 | 13 | 0 | 0 | 1000/1000 |
| mnist_cnn | fold_const | 11 | 13 | 0 | 0 | 1000/1000 |
| mnist_cnn | fold_bn | 11 | 17 | 7544 | 5.7e-4 | 1000/1000 |
| mnist_cnn | fuse | 6 | 17 | 7310 | 7.2e-4 | 1000/1000 |
| mnist_cnn | layout | 8 | 19 | 7310 | 7.2e-4 | 1000/1000 |
| mnist_cnn | dce (final) | 8 | 6 | 7310 | 7.2e-4 | 1000/1000 |
| cifar_mobilenet_randinit | traced | 43 | 68 | 0 | 0 | 100/100 |
| cifar_mobilenet_randinit | fold_bn | 43 | 94 | 812 | 1.8e-4 | 100/100 |
| cifar_mobilenet_randinit | fuse | 16 | 94 | 812 | 1.8e-4 | 100/100 |
| cifar_mobilenet_randinit | dce (final) | 16 | 28 | 812 | 1.8e-4 | 100/100 |

- Raw traced graph: **byte-for-byte identical** to eager on all 1100 inputs (`max_ulp=0`).
- Optimized graph: `verify_close` max abs err **7.6e-6** (mnist) / **3.6e-7** (cifar) on logits;
  the max *relative* error of 7e-4 is on logits near zero (7544 of 10000 mnist logits differ in
  the last bits after fold_bn re-associates `w*gamma/sqrt(var+eps)`). Argmax agrees on every
  image. `fold_const` is a no-op here because the tracer already folds const-only ops.
- Eager fp32 accuracy on the 1000-image subset: **981/1000 = 98.10%** (98.70% on the full 10k, M2).
- Node count: mnist 11 → 8 (2 of those are the NCHW↔NHWC transposes at the graph boundary,
  since the model was trained NCHW); mobilenet 43 → 16 (13 fused convs + avgpool + flatten +
  fused matmul). Consts: 13 → 6 and 68 → 28 after dce drops the pre-fold weights and BN stats.
- Wall: 2092 s (mnist) + 1275 s (cifar), pure Python on one core.

## Verification
```
python3 bench/bench_ir.py
loaded mnist-sgd-s0.mcg: git=b777998 epoch=5 val_acc=0.987
== mnist_cnn: 1000 images
  traced     nodes= 11 consts= 13  ops=['conv2d', 'batchnorm', 'relu', 'maxpool2d', 'conv2d', 'batchnorm', 'relu', 'maxpool2d', 'flatten', 'matmul', 'bias_add']
  fold_const nodes= 11 consts= 13
  fold_bn    nodes= 11 consts= 17
  fuse       nodes=  6 consts= 17
  layout     nodes=  8 consts= 19
  dce        nodes=  8 consts=  6  ops=['transpose', 'conv2d_fused', 'maxpool2d', 'conv2d_fused', 'maxpool2d', 'transpose', 'flatten', 'matmul_fused']
  verify_bit_identical(traced): max_ulp=0 n_mismatch=0
  verify_close(optimized): max_abs_err=7.629e-06
  traced     mismatches=     0 max_rel_err=0.000e+00 argmax_agree=1000/1000
  fold_const mismatches=     0 max_rel_err=0.000e+00 argmax_agree=1000/1000
  fold_bn    mismatches=  7544 max_rel_err=5.717e-04 argmax_agree=1000/1000
  fuse       mismatches=  7310 max_rel_err=7.167e-04 argmax_agree=1000/1000
  layout     mismatches=  7310 max_rel_err=7.167e-04 argmax_agree=1000/1000
  dce        mismatches=  7310 max_rel_err=7.167e-04 argmax_agree=1000/1000
  eager fp32 accuracy: 981/1000 = 0.9810
  (2092 s)
== cifar_mobilenet_randinit: 100 images
  traced     nodes= 43 consts= 68  ops=[13 x ('conv2d', 'batchnorm', 'relu'), 'avgpool2d', 'flatten', 'matmul', 'bias_add']
  fold_const nodes= 43 consts= 68
  fold_bn    nodes= 43 consts= 94
  fuse       nodes= 16 consts= 94
  layout     nodes= 16 consts= 94
  dce        nodes= 16 consts= 28  ops=[13 x 'conv2d_fused', 'avgpool2d', 'flatten', 'matmul_fused']
  verify_bit_identical(traced): max_ulp=0 n_mismatch=0
  verify_close(optimized): max_abs_err=3.576e-07
  traced     mismatches=     0 max_rel_err=0.000e+00 argmax_agree=100/100
  fold_const mismatches=     0 max_rel_err=0.000e+00 argmax_agree=100/100
  fold_bn    mismatches=   812 max_rel_err=1.793e-04 argmax_agree=100/100
  fuse       mismatches=   812 max_rel_err=1.793e-04 argmax_agree=100/100
  layout     mismatches=   812 max_rel_err=1.793e-04 argmax_agree=100/100
  dce        mismatches=   812 max_rel_err=1.793e-04 argmax_agree=100/100
  (1275 s)
wrote results/ir.csv

python3 -m pytest -q
286 passed, 2 skipped in 53.70s

ruff check mcugrad bench tests     (ruff 0.16.8, rules pinned in pyproject.toml)
All checks passed!
```
(The two `ops=[...]` lines for mobilenet are abbreviated above; the CSV and the script output list
all 43 / 16 ops.)

## Reproduce
```
python3 bench/bench_ir.py                 # ~1 h pure Python; --n 100 --n-cifar 10 for a smoke run
python3 -m pytest -q tests/test_trace.py
```
Once a CIFAR-10 checkpoint exists (`make`-style: `python3 bench/train.py --dataset cifar10 ...`),
point `bench_ir.py` at it and rename the row `cifar_mobilenet`.

## Addendum — trained `cifar_mobilenet` (added with the CIFAR-10 checkpoint)

`bench/bench_ir.py` now runs three models: `mnist_cnn`, the **trained** `cifar_mobilenet`
(`results/weights/cifar10-sgd-s0.mcg`, 40 epochs, 83.34% fp32 val) on the first 100 real
CIFAR-10 test images, and the random-init `cifar_mobilenet_randinit` on random inputs, kept
because its weight distribution stresses `fold_bn` differently. `results/ir.csv` was
regenerated; the `mnist_cnn` and `cifar_mobilenet_randinit` rows came out identical to the
numbers above, so only the three new `cifar_mobilenet` rows are new information.

```
python3 bench/bench_ir.py                 # 1 h 26 m 50 s wall, machine shared with the M7 builds

loaded cifar10-sgd-s0.mcg: git=7ffe60f epoch=40 val_acc=0.8334
== cifar_mobilenet: 100 images
  traced     nodes= 43 consts= 68
  fold_const nodes= 43 consts= 68
  fold_bn    nodes= 43 consts= 94
  fuse       nodes= 16 consts= 94
  layout     nodes= 16 consts= 94
  dce        nodes= 16 consts= 28
  verify_bit_identical(traced): max_ulp=0 n_mismatch=0
  verify_close(optimized): max_abs_err=5.484e-06
  traced     mismatches=     0 max_rel_err=0.000e+00 argmax_agree=100/100
  fold_const mismatches=     0 max_rel_err=0.000e+00 argmax_agree=100/100
  fold_bn    mismatches=   896 max_rel_err=7.596e-05 argmax_agree=100/100
  fuse       mismatches=   909 max_rel_err=1.357e-04 argmax_agree=100/100
  layout     mismatches=   909 max_rel_err=1.357e-04 argmax_agree=100/100
  dce        mismatches=   909 max_rel_err=1.357e-04 argmax_agree=100/100
  eager fp32 accuracy: 87/100 = 0.8700
  (1119 s)
```

Same picture as the random-init net: the trace is bit-identical to eager fp32 (max_ulp 0),
`fold_bn` is the only pass that perturbs bits, the perturbation stays at 1e-4 relative, and the
argmax never moves — 100/100 at every stage. Eager fp32 is 87/100 on that 100-image slice
against 83.34% over the full test set; a 100-image slice is not a validation number.

Trained-vs-random is visible in the numbers: `fold_bn` alone perturbs 896 outputs on the
trained net but the subsequent `fuse` pass moves it to 909, whereas on the random-init net
`fuse` changes nothing (812 throughout) — the trained net's bias magnitudes make the fused
accumulation order matter.
