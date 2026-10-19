# Changelog

All notable changes to mcugrad, one section per milestone. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Milestones are tagged `m1`..`m8`;
dates are the tag commit dates.

## [Unreleased]

- mcugrad-finish (fin-m1..): `docs/AUDIT.md`; stale footprint refresh (`results/notes/size_refresh_2026-10-10.md`);
  harness v2 (energy marker GPIO, `out_hash`, `stack_infer_bytes`, `clock_measured_khz`, `tflm_kernels`,
  ESP32-S3 `-O3`+`NDEBUG` for every image, TFLM input copy inside the timer, pinned pico-tflmicro and
  `dependencies.lock`); `bench/measure.py` + `make measure/measure-all/measure-selftest/sizes/host-logs/reproduce`;
  `\Dev*`, `\DevClaim*`, `\Energy*` macros printing `\todo{MEASURE}` until a board runs; `bench/energy.py`;
  `HARDWARE_TODO.md`, `docs/{SPEC,DESIGN,DECISIONS,BLOCKERS,PRIOR_ART,ENVIRONMENT,VERIFY_M2_M4,ENERGY_PROCEDURE}.md`

## [m9] - not yet tagged

### Added
- Fusion-off ablation: the same checkpoint emitted with the fuse pass removed, host bit-exact and cross-built for both boards.
- Training campaign, target-ISA emulation under QEMU (not device latency), and linker-map flash attribution.
- Differential fuzzing of the codegen and a scale-rounding study.
- Device cells remain `PENDING DEVICE`: no board was attached.

## [m8] - 2026-09-22 — TFLite Micro baseline

### Added
- Hand-encoded `.tflite` exporter that runs the same pipeline as the codegen.
- Host cross-check: TFLM outputs match the generated C bit-identically on both reference models.
- RP2040 (pico-tflmicro) and ESP32-S3 (esp-tflite-micro) board projects, cross-built, sharing the generated test set.

### Fixed
- Exporter weight transposes for the fully connected and depthwise layers, with regression tests.

## [m7] - 2026-09-22 — Cross-built firmware

### Added
- Cross-built RP2040 `.uf2` firmware (pico-sdk 2.1.1) and ESP32-S3 images (ESP-IDF v5.5.5) for the reference models.
- Static flash and RAM sizes measured from linked ELFs by `bench/collect_static.py`.
- Compile-only proof on Arm GNU and both Xtensa GCC versions.
- Device latency and accuracy cells remain `PENDING DEVICE`.

## [m6] - 2026-09-19 — AOT C99 codegen

### Added
- AOT codegen: trace, optimize, calibrate, quantize, and emit a self-contained `model.c` and `testset.c` for the trained int8 `mnist_cnn`.
- Host bit-exact harness: the emitted C matches the int8 simulator byte for byte on the test set.
- Freestanding build with no undefined symbols; the arena equals the planner's lower bound.

## [m5] - 2026-09-19 — Post-training int8 quantization

### Added
- Post-training int8 quantization: calibration, per-channel and per-tensor quantizers, and layer sensitivity.
- Bit-exact int8 simulator on the IR, measured on the full test set for the trained `mnist_cnn`.
- CIFAR rows were pending a trained checkpoint at this milestone.

## [m4] - 2026-09-19 — Static memory planner

### Added
- Static memory planner: liveness intervals from IR uses, plus a plan checker for alignment, bounds, and lifetime overlap.
- Memory-map diagrams and `results/planner.csv`.

## [m3] - 2026-09-19 — Graph IR and optimization passes

### Added
- Graph IR: SSA nodes with shape inference, a tracer over `nn.Module`, and a pure-Python reference interpreter.
- Optimization passes, verified on the trained `mnist_cnn` against eager fp32.
- Bit-identity check of the traced graph, and `results/ir.csv`.
- Pinned ruff lint configuration.

## [m2] - 2026-09-19 — Reference models trained end to end

### Added
- `mnist_cnn` and `cifar_mobilenet` models, with a training script (SGD with momentum, Adam, cosine learning rate) and jsonl/CSV logs.
- MNIST and CIFAR-10 loaders with hash verification and a stdlib batch iterator.
- MNIST reference training run completed; CIFAR-10 training pending at this milestone.
- Conv, matmul, and pool ops dispatch to C kernels behind a `USE_C` switch.

## [m1] - 2026-09-19 — Tensor and reverse-mode autograd

### Added
- `Tensor` over `array.array` with tape-based reverse-mode autograd.
- Ops for elementwise math, reductions, matmul, conv2d (NCHW and NHWC, groups), pooling, batchnorm, shape ops, and softmax.
- Finite-difference gradient tests for every op, in float64.
