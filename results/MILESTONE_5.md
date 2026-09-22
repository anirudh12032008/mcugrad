# Milestone 5 — Post-training int8 quantization

Scope delivered at 9be46cb; every number below re-measured at fa072e4 (see "Scales are float32
(post-fix)"). Python 3.14.5, macOS, 10 cores. Models: `mnist_cnn` weights from M2
(`results/weights/mnist-sgd-s0.mcg`, trained at b777998, 98.70% fp32 val in the training log)
and, added later, `cifar_mobilenet` (`results/weights/cifar10-sgd-s0.mcg`, trained at 7ffe60f,
83.34% fp32 val).

## Scope delivered
- `mcugrad.quant.calibrate.collect_ranges`: fp32 IR interpreter pass recording per-activation
  min/max (global, or EMA with `moving_average=True`).
- `mcugrad.quant.quantize.quantize`: optimized fp32 IR (NHWC, BN folded, conv/matmul fused)
  -> int8 IR. Activations per-tensor asymmetric int8; weights per-output-channel symmetric int8
  (`per_channel=False` = one scale replicated per channel); bias int32 at `x_scale*w_scale_c`;
  requant via TFLite `quantize_multiplier` (mult_q31, shift); ReLU folded into `act_min/act_max`;
  softmax via 16-bit exp LUT; pool/pad/transpose/reshape pass-through. Full scheme:
  `mcugrad/quant/QUANT.md`.
- `mcugrad.quant.sim.run_int8`: bit-exact integer-only simulator over `int8ops.py`, which
  mirrors `codegen/kernels/mg_int8.{h,c}` line for line; `int8ops.load_c()` runs the same node
  sequence through the C kernels via ctypes.
- `mcugrad.quant.quantize.layer_sensitivity`: per fused conv/matmul node, replace only that
  node's weights with `dequant(quant(w))` in an otherwise fp32 graph and re-evaluate.
- `bench/bench_quant.py` (`make m5-quant`): the measurement below, writes `results/quant.csv`.

## Measured: mnist_cnn on the full 10k MNIST test set

Calibration: first 512 train images, global min/max. Test: all 10 000 test images, argmax of
the int8 logits (`bias_add` output, no softmax in this model). fp32 = pure-Python IR
interpreter on the optimized graph; int8 = `run_int8` with the C kernels.

Optimized graph (8 nodes): `transpose(NCHW->NHWC) -> conv2d_fused(relu) -> maxpool2d ->
conv2d_fused(relu_1) -> maxpool2d -> transpose -> flatten -> matmul_fused(bias_add)`.

| scheme | fp32 acc | int8 acc (bit-exact sim) | drop |
|---|---|---|---|
| per_channel | 98.70% | 98.69% | +0.01% (1 image) |
| per_tensor | 98.70% | 98.71% | -0.01% (1 image) |

Per-layer weight-only sensitivity (only that layer's weights rounded through int8, everything
else fp32; `per_layer_acc_drop` = fp32 acc minus that accuracy):

| layer (node output) | op | per_channel drop | per_tensor drop |
|---|---|---|---|
| relu | conv2d_fused 1->8, 3x3 | +0.01% | +0.01% |
| relu_1 | conv2d_fused 8->16, 3x3 | 0.00% | +0.01% |
| bias_add | matmul_fused 784->10 | +0.05% | +0.02% |

Raw numbers: [`results/quant.csv`](quant.csv) (schema: [`schema.md`](schema.md#quantcsv)).

Reading: on this 9k-param MNIST CNN, int8 PTQ is lossless to within one test image in either
scheme; per-channel vs per-tensor weight scales are indistinguishable (differences of 1–5
images out of 10 000 are inside the noise of a single seed). The head's weight rounding is the
largest single contributor but still only 5 images. We expected the per-channel/per-tensor
ablation to become informative on `cifar_mobilenet` (depthwise convs with widely varying
per-channel ranges); it did not — see the section below, measured once the CIFAR-10 checkpoint
landed.

Wall time: `make m5-quant` took 2475 s (calibration 82 s; 7 fp32 10k evaluations on a 10-process
pool, ~5 min each; per scheme, building the int8 graph plus the 10k int8 evaluation through the
C kernels cost ~115 s). The machine was shared with a concurrent M6/M8 re-run, so timings are
indicative only.

## Measured: cifar_mobilenet (trained) on 1000 CIFAR-10 test images

`results/weights/cifar10-sgd-s0.mcg` (models.cifar_mobilenet, NHWC, 40 epochs, 83.34% fp32 val
on the full 10k test set, run id `cifar10-sgd-s0`, trained at 7ffe60f). `bench/bench_quant.py`
takes `--model {mnist_cnn,cifar_mobilenet}`; the mnist path and its rows are unchanged, and the
CSV is rewritten from (all other models' rows, verbatim) + the new ones.

```
make m5-quant-cifar
# = python3 bench/bench_quant.py --model cifar_mobilenet --n 1000 --calib 512 --batch 50
```

### Why n = 1000 and not 10 000

The cost is the pure-Python fp32 IR interpreter, and the run needs **29 full passes** over the
test set: 1 fp32 baseline + `layer_sensitivity` over 14 fused conv/matmul nodes x 2 schemes.
Measured on this machine before choosing n (Python 3.14.5, macOS, 10 cores, machine shared with
the concurrent M7 toolchain builds):

| measurement | result |
|---|---|
| `interp.run` on `cifar_mobilenet`, single core, batch 1 / 8 / 25 / 50 | 1.11 / 1.18 / 0.96 / 0.86 s per image |
| one full fp32 eval, n=1000, `--batch 50 --procs 10` | 129.8 s wall = **0.130 s/image** |
| 29 such passes | **3.76 s per image of n** |
| int8 eval through the C kernels | 0.0018 s/image (negligible) |
| calibration, 512 train images, single process | 361 s |

3.76 s x n + ~400 s of calibration ≈ 2 h gives n ≈ 1800, so 10 000 does not fit (it projects to
~11 h). n = 1000 was taken rather than 1800 because it is the same 1000 images M6 verifies the
emitted C on, which makes the two milestones cross-check exactly (below). The run reported here
took **5509 s = 1 h 31 m 49 s** — inside the 2 h budget, though its calibration alone cost 590 s
against the 361 s in the table above, the same shared-machine load that makes every timing in
this section indicative only. A later attempt at n = 2000 was abandoned at
the baseline pass: by then the shared machine was at load ~200 and one fp32 pass cost 502 s,
projecting to 4.25 h, outside the budget. Timings here are indicative only for that reason.

### Numbers

Calibration: first 512 CIFAR-10 *train* images, global min/max. Test: first 1000 *test* images.
Optimized graph (16 nodes): `13 x conv2d_fused(relu) -> avgpool2d -> flatten -> matmul_fused`
— stem conv, then 6 x (depthwise 3x3, pointwise 1x1); no `transpose`, the model is already NHWC.

| scheme | fp32 acc | int8 acc (bit-exact sim) | drop |
|---|---|---|---|
| per_channel | 83.30% | **82.90%** | +0.40 pp (4 images) |
| per_tensor | 83.30% | **83.30%** | 0.00 pp (0 images) |

Per-layer weight-only sensitivity (only that layer's weights rounded through int8, everything
else fp32). `relu` is the stem conv; `relu_1`/`relu_2` are block 1's depthwise/pointwise, and so
on in pairs; `bias_add` is the `fc` head.

| layer | op | per_channel drop | per_tensor drop |
|---|---|---|---|
| relu | conv 3->16, 3x3 (stem) | 0.00 pp | 0.00 pp |
| relu_1 | depthwise 16, s2 | 0.00 pp | -0.20 pp |
| relu_2 | pointwise 16->32 | +0.40 pp | -0.10 pp |
| relu_3 | depthwise 32 | +0.30 pp | -0.10 pp |
| relu_4 | pointwise 32->32 | 0.00 pp | 0.00 pp |
| relu_5 | depthwise 32, s2 | -0.20 pp | -0.10 pp |
| relu_6 | pointwise 32->64 | -0.20 pp | 0.00 pp |
| relu_7 | depthwise 64 | +0.30 pp | +0.10 pp |
| relu_8 | pointwise 64->64 | -0.20 pp | +0.10 pp |
| relu_9 | depthwise 64, s2 | 0.00 pp | +0.20 pp |
| relu_10 | pointwise 64->128 | 0.00 pp | +0.10 pp |
| relu_11 | depthwise 128 | +0.20 pp | 0.00 pp |
| relu_12 | pointwise 128->128 | 0.00 pp | -0.10 pp |
| bias_add | matmul 128->10 | -0.20 pp | -0.20 pp |

Raw numbers: [`results/quant.csv`](quant.csv) (schema: [`schema.md`](schema.md#quantcsv)).

### Reading: the depthwise per-channel hypothesis does not reproduce here

The experiment was set up expecting per-tensor weight scales to hurt on the 6 depthwise
convolutions, whose per-output-channel dynamic ranges differ most. **They did not.** Per-tensor
came out 4 images *better* than per-channel (83.30% vs 82.90%) on 1000 images, and every
per-layer drop in both schemes is within +-0.4 pp — i.e. within +-4 images, while the binomial
standard error at n=1000 and p=0.83 is 1.2 pp. Nothing in this table is distinguishable from
noise, and the sign of the per-channel/per-tensor gap is the same accident it was on
`mnist_cnn` (where per-tensor also came out one image ahead).

What this does say, stated no more strongly than the data allows: at this width (16-128
channels), with global min/max calibration on 512 images, int8 PTQ of a MobileNet-v1-shaped
CIFAR-10 net costs at most a few tenths of a point, and choosing per-tensor weight scales — one
scalar per tensor instead of one per output channel, which is cheaper on the MCU — costs
nothing measurable. Separating the two schemes would need a much larger test set or a model
where the effect is larger. Note also that this bench records only the two accuracies, not
*which* images flip, so it cannot run the paired (McNemar) test that would be the right
instrument for a difference this small; recording per-image predictions would be the cheap
next step, well before a faster fp32 reference.

### Scales are float32 (post-fix)

Both runs above are post-fix. `mcugrad.quant.quantize` rounds every activation and weight scale
to float32 at the point it is computed (`_f32`), so the Q31 requant multipliers baked into the
emitted C are the ones TFLM re-derives at `Prepare()` from a `.tflite`'s float32 scales — see
[`results/notes/tflm_mismatch.md`](notes/tflm_mismatch.md) and
[`mcugrad/quant/QUANT.md`](../mcugrad/quant/QUANT.md). The previous contents of
`results/quant.csv` were produced by the pre-fix, float64-scale quantizer.

**Nothing moved.** The re-run reproduced `results/quant.csv` byte for byte: all 38 rows, both
models, both schemes, and every per-layer row identical. The `all` rows, old vs new:

| model | scheme | fp32, pre-fix -> post-fix | int8, pre-fix -> post-fix |
|---|---|---|---|
| mnist_cnn | per_channel | 98.70% -> 98.70% | 98.69% -> 98.69% |
| mnist_cnn | per_tensor | 98.70% -> 98.70% | 98.71% -> 98.71% |
| cifar_mobilenet | per_channel | 83.30% -> 83.30% | 82.90% -> 82.90% |
| cifar_mobilenet | per_tensor | 83.30% -> 83.30% | 83.30% -> 83.30% |

The fp32 columns could not move — they never touch the quantizer. The int8 columns could have:
the fix shifts every Q31 multiplier by up to ~1.5e-7 relative, which is exactly what flipped 13
of 10 000 `cifar_mobilenet` logits by +-1 against TFLM. At these test sizes it moved no cell in
either model or either scheme. (Equal accuracy is not literally proof that no image's argmax
flipped — the bench records counts, not per-image predictions, the same limitation noted above —
but nothing in the CSV changed.) That matches M6, where the post-fix `bench_codegen` re-run
changed every emitted constant and no measured number.

Run stdout (excerpt; the per-layer lines are in the full logs, written to `$TMPDIR`, not
committed):

```
model=mnist_cnn weights=mnist-sgd-s0.mcg git=b777998 val_acc(train log)=0.987
calibrated on 512 train images in 82s; test n=10000
int8: C kernels
fp32 acc=0.9870 (441s)
per_channel: int8 acc=0.9869 (557s)
per_tensor: int8 acc=0.9871 (1487s)
wrote /Users/anirudh/mcugrad/results/quant.csv (n=10000) in 2475s
```
```
model=cifar_mobilenet weights=cifar10-sgd-s0.mcg git=7ffe60f val_acc(train log)=0.8334
calibrated on 512 train images in 590s; test n=1000
int8: C kernels
fp32 acc=0.8330 (783s)
per_channel: int8 acc=0.8290 (788s)
per_tensor: int8 acc=0.8330 (3761s)
wrote /Users/anirudh/mcugrad/results/quant.csv (n=1000) in 5509s
```

### Cross-check against M6

`per_channel` here quantizes from exactly the same 512 calibration images as
`bench/bench_codegen.py`, and scores the same first 1000 test images, so the two must agree
exactly. They do: bench_quant's int8 simulator says **0.8290**, bench_codegen's host-built C
says `int8_acc=0.829` with 0/1000 byte mismatches, and the firmware host harness prints
`correct=829`. Three independent paths, one number.

## Verification
```
python3 -m pytest -q tests/test_quant.py tests/test_int8_kernels.py
..................................................                       [100%]
50 passed in 0.93s
```
Re-checked with the re-run (`tests/test_quant_scales.py` added post-fix; it asserts every stored
int8 scale is float32-exact and that TFLM's `Prepare()`-time `(mult, shift)` recomputation from
those scales reproduces the ones we bake in):
```
python3 -m pytest -q tests/test_quant.py tests/test_quant_scales.py tests/test_bench.py
................                                                         [100%]
16 passed in 2.77s
```
`tests/test_bench.py` (added with the cifar run): `--model` selects the right checkpoint and
the optimized graph really is the 8-node mnist chain / 16-node mobilenet chain, and
`merge_csv` carries every other model's rows through verbatim and replaces rather than appends
its own.

`tests/test_quant.py`: int8 sim argmax agrees with fp32 on >=45/50 random inputs and max
softmax error < 0.1 on a synthetic conv/depthwise/pointwise/fc/softmax graph; Python sim and C
kernels byte-identical; per_tensor path runs; `layer_sensitivity` yields one entry per fused
node; int8 IR schema + JSON round trip preserves quant attrs. `tests/test_int8_kernels.py`: every `int8ops` kernel byte-identical to `mg_int8.c` on
random inputs, including the requant / SRDHM / RDBPOT rounding primitives at their edge cases.

## Reproduce
```
make m5-quant                              # = python3 bench/bench_quant.py  (41 min, mnist_cnn, n=10000)
make m5-quant-cifar                        # = --model cifar_mobilenet --n 1000 --calib 512 --batch 50  (1 h 32 m)
python3 bench/bench_quant.py --n 500       # quick run, fp32/int8 on the first 500 test images
```
Either invocation rewrites `results/quant.csv` from the other models' existing rows plus its
own, so the two can be run independently and in any order.

## Notes
- `run_int8` uses the graph's static (batch-1) value shapes, so the bench feeds it one image per
  call; fp32 accuracy is sharded over `multiprocessing.Pool` because the reference interpreter
  is ~60 ms/image single-core.
- Calibration uses the first 512 train images in dataset order, not a random sample.

## fp32 evaluation on the C kernels (added with the interpreter C-dispatch commit)

`bench/bench_quant.py` now evaluates fp32 through `mcugrad.ir.interp.run(..., use_c=True)`,
which dispatches conv / matmul / pool to the fp32 C kernels in `mcugrad/_kernels` (pure Python
stays the default and the bit-exact reference for `bench_ir.py`). Re-running both models with it
reproduced every row of `results/quant.csv` byte for byte (`git diff --quiet results/quant.csv`):

| run | previous wall (pure Python) | wall on C kernels |
|---|---|---|
| `bench_quant.py --model mnist_cnn` (n=10000) | 2475 s | 101 s |
| `bench_quant.py --model cifar_mobilenet --n 1000 --calib 512 --batch 50` | 5509 s | 35 s |

C vs Python fp32 logits differ only in rounding order (max abs 7.6e-6 on mnist, 4.8e-6 on
cifar; `tests/test_interp_c.py`), which moved no accuracy cell. A full 10k CIFAR-10 run is now
`--n 10000` in a few minutes.

## Full 10k CIFAR-10 run (added 2026-09-22, code at ed01109)

`python3 bench/bench_quant.py --model cifar_mobilenet --n 10000 --calib 512 --batch 50`
(242 s wall on the C-kernel fp32 path; log `results/logs/quant_cifar10k.stdout`). The
`cifar_mobilenet` rows in `results/quant.csv` are now this run, n=10000 for every row (the
CSV schema does not carry n); the n=1000 rows they replace are in the table above. The
`mnist_cnn` rows are unchanged (n=10000 as before).

| scheme | fp32 acc (10k) | int8 acc (10k) | drop |
|---|---|---|---|
| per_channel | 83.34% | 83.08% | 0.26 pp |
| per_tensor | 83.34% | 83.21% | 0.13 pp |

Binomial standard error at n=10000, p=0.83 is 0.38 pp, so the two schemes are still
indistinguishable, and the per-tensor >= per-channel ordering from the n=1000 slice persists.
Per-layer weight-only sensitivity: largest |drop| in either scheme is 0.15 pp (`relu_10`,
per_channel); signs mixed; no depthwise layer stands out. Same reading as the n=1000 slice,
now with a third of the noise.
