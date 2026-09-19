# Milestone 5 — Post-training int8 quantization

Code at 9be46cb. Python 3.14.5, macOS, 10 cores. Model: `mnist_cnn` weights from M2
(`results/weights/mnist-sgd-s0.mcg`, trained at b777998, 98.70% fp32 val in the training log).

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
largest single contributor but still only 5 images. The per-channel/per-tensor ablation only
becomes informative on `cifar_mobilenet` (depthwise convs with widely varying per-channel
ranges), which is PENDING on the CIFAR-10 checkpoint from M2.

Wall time: `make m5-quant` took 2047 s (calibration 50 s; each fp32 10k evaluation ~4 min on a
10-process pool, 7 of them; int8 10k evaluation through the C kernels ~1 s). The machine was
shared, so timings are indicative only.

## Verification
```
python3 -m pytest -q tests/test_quant.py tests/test_int8_kernels.py
..................................................                       [100%]
50 passed in 5.18s
```
`tests/test_quant.py`: int8 sim argmax agrees with fp32 on >=45/50 random inputs and max
softmax error < 0.1 on a synthetic conv/depthwise/pointwise/fc/softmax graph; Python sim and C
kernels byte-identical; per_tensor path runs; `layer_sensitivity` yields one entry per fused
node; int8 IR schema + JSON round trip preserves quant attrs. `tests/test_int8_kernels.py`: every `int8ops` kernel byte-identical to `mg_int8.c` on
random inputs, including the requant / SRDHM / RDBPOT rounding primitives at their edge cases.

## Reproduce
```
make m5-quant                              # = python3 bench/bench_quant.py  (~35 min)
python3 bench/bench_quant.py --n 500       # quick run, fp32/int8 on the first 500 test images
```

## Notes
- `run_int8` uses the graph's static (batch-1) value shapes, so the bench feeds it one image per
  call; fp32 accuracy is sharded over `multiprocessing.Pool` because the reference interpreter
  is ~60 ms/image single-core.
- Calibration uses the first 512 train images in dataset order, not a random sample.
