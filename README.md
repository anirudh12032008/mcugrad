# mcugrad

[![CI](https://github.com/anirudh12032008/mcugrad/actions/workflows/ci.yml/badge.svg)](https://github.com/anirudh12032008/mcugrad/actions/workflows/ci.yml)

A from-scratch deep learning framework (stdlib-only Python, `Tensor` + reverse-mode
autograd) paired with an ahead-of-time compiler that traces a trained model to a graph
IR, quantizes it to int8, and emits **one self-contained C99 file** — a single static
arena, no `malloc`/`free`, no VLA, and no libm on the int8 inference path — that runs on
an RP2040 or an ESP32-S3. A hand-rolled TFLite flatbuffer exporter (no TensorFlow
dependency) produces the same graphs for a TensorFlow Lite for Microcontrollers (TFLM)
baseline, so the generated C can be compared against a reference runtime kernel-for-kernel
and byte-for-byte. This is a research project: every number under `results/` is a real
measurement or is explicitly marked `PENDING DEVICE` — nothing is fabricated or guessed.

## Status

| milestone | summary | doc |
|---|---|---|
| m1 | `Tensor` + reverse-mode autograd over `array.array`; conv/matmul/pool/norm/loss ops, all gradient-checked in float64 | [MILESTONE_1](results/MILESTONE_1.md) |
| m2 | `mnist_cnn` and `cifar_mobilenet` trained end to end (98.70% / 83.34% fp32 val acc) | [MILESTONE_2](results/MILESTONE_2.md) |
| m3 | Graph IR + optimization passes (fold_const, fold_bn, fuse, layout, dce), verified bit-identical (trace) / tolerance-checked (optimized) against eager fp32 on the trained checkpoints | [MILESTONE_3](results/MILESTONE_3.md) |
| m4 | Static memory planner (greedy / best_fit / hill_climb) reaches the liveness lower bound on both target networks; `no_planner` baseline costs 70–226% more | [MILESTONE_4](results/MILESTONE_4.md) |
| m5 | Post-training int8 quantization (per-channel / per-tensor), bit-exact Python/C simulator, per-layer sensitivity | [MILESTONE_5](results/MILESTONE_5.md) |
| m6 | AOT C99 codegen; generated C is byte-for-byte bit-exact against the int8 simulator on both models, host-verified, no libc/libm symbols on a native build | [MILESTONE_6](results/MILESTONE_6.md) |
| m7 | On-device benchmark firmware; **real cross-builds and linked-ELF static sizes** for RP2040 and ESP32-S3, all six `runtime=mcugrad` rows filled — latency/accuracy/stack/clock **PENDING DEVICE** (no board attached) | [MILESTONE_7](results/MILESTONE_7.md) |
| m8 | TFLite Micro baseline — hand-encoded `.tflite` export, host cross-check bit-exact against the generated C (0/14000 differing int8 logits across both models), cross-builds for both boards — device rows **PENDING DEVICE** | [MILESTONE_8](results/MILESTONE_8.md) |

`results/ABLATIONS.md` (planner on/off, fusion on/off) and `results/notes/` (the
`tflm_mismatch.md` root-cause diagnosis and `esp32s3_build.md` toolchain/build log) are
supporting material for m4–m8, not separate milestones.

## Continuous integration

Every push and pull request runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml): the
pytest suite on Python 3.12/3.13/3.14 (`data/` is gitignored and not present in CI, so the
handful of tests that need a downloaded dataset skip cleanly instead of failing), `ruff check`
pinned to the version in `pyproject.toml`, and a `cross-compile` job that builds every
`firmware/generated/*/model.c` with `arm-none-eabi-gcc` (freestanding, `-Werror`) and host `cc`,
asserting the cross build's only undefined symbols are the libgcc integer helpers documented in
[`results/MILESTONE_7.md`](results/MILESTONE_7.md) — no libc, no libm. The same check runs
locally via `bash bench/check_generated_c.sh`.

## Headline numbers

All numbers below are quoted verbatim from a committed CSV or milestone doc; see each
link for the schema and how it was produced.

- **MNIST**: fp32 val acc **98.70%**, int8 per-channel acc **98.69%** (1 image different
  out of 10,000) — [`results/quant.csv`](results/quant.csv) (`mnist_cnn` rows).
- **CIFAR-10**: fp32 val acc **83.34%** (epoch 40 of 40, `cifar_mobilenet`) —
  [`results/MILESTONE_2.md`](results/MILESTONE_2.md). Int8 (bit-exact simulator, full 10k test set): per-channel **83.08%**,
  per-tensor **83.21%** against fp32 **83.34%** on the same images —
  [`results/quant.csv`](results/quant.csv) (`cifar_mobilenet` rows).
- **Host bit-exactness** (generated C vs `mcugrad.quant.sim`, byte-for-byte): `mnist_cnn`
  0/1000 mismatches, `cifar_mobilenet_randinit` 0/200, `cifar_mobilenet` 0/1000 —
  [`results/host_bitexact.csv`](results/host_bitexact.csv).
- **mcugrad vs TFLite Micro, per-image, host build**: `mnist_cnn` 1000/1000 argmax
  agreement, 0/10000 differing int8 logit elements; `cifar_mobilenet` 400/400 argmax
  agreement, 0/4000 differing elements — [`results/MILESTONE_8.md`](results/MILESTONE_8.md).
- **Memory planner vs the liveness lower bound**: `mnist_cnn` arena 7840 B = lower bound
  7840 B (`no_planner`: 13328 B, +70%); `cifar_mobilenet` arena 20480 B = lower bound
  20480 B (`no_planner`: 66688 B, +226%) — [`results/planner.csv`](results/planner.csv).
- **`mnist_cnn` flash / static RAM, both runtimes** (linked ELFs, no board needed) —
  [`results/device.csv`](results/device.csv):

  | board | runtime | flash_bytes | static_ram_bytes |
  |---|---|---|---|
  | rp2040 | mcugrad | 838,112 | 23,880 |
  | rp2040 | tflm | 961,368 | 66,536 |
  | esp32s3 | mcugrad | 989,967 | 29,956 |
  | esp32s3 | tflm | 1,079,351 | 69,924 |

## Quick start

Needs Python 3.12+ and the stdlib only for the core framework and codegen. `numpy` is
needed only under `tests/` (reference oracle for gradient/forward checks) and
`mcugrad/data/` (dataset loading); `matplotlib` only for `bench/make_figures.py`;
`flatbuffers` only for `bench/export_tflite.py` / `bench/tflite_export/`. Building or
running firmware needs the ARM/Xtensa cross toolchains and pico-sdk / ESP-IDF — see
[`firmware/README.md`](firmware/README.md).

```sh
make kernels        # build mcugrad/_kernels/libmcugrad.{so,dylib} (fp32 training kernels)
make test            # pytest -q
```

Milestone targets, in the order they were built (each is also documented in its
`results/MILESTONE_N.md` with exact wall-clock times and what it writes):

```sh
make m2-mnist        # train mnist_cnn, 5 epochs -> results/logs/, results/train_curves.csv
make m5-quant         # post-training int8 quant on mnist_cnn -> results/quant.csv
make m5-quant-cifar   # same, cifar_mobilenet, n=1000 test images (~1h14m; see MILESTONE_5)
make ablations        # planner on/off, fusion on/off -> results/ABLATIONS.md
make m6-codegen        # AOT C99 emit + host bit-exact check -> firmware/generated/, results/host_bitexact.csv
make m7-firmware       # cross-build RP2040 (+ compile-only proof both cross compilers) -> results/device.csv
make m8-tflm            # export .tflite, cross-build TFLM firmware, host cross-check -> results/device.csv
```

`make m7-firmware` and `make m8-tflm` need the ARM/Xtensa toolchains (`ARM_TOOLCHAIN`,
`XTENSA_TOOLCHAIN`, `PICO_SDK_PATH` env vars, defaults in the `Makefile`); `make m8-tflm`'s
host TFLM build additionally needs `TFLM_ROOT` pointed at a `tflite-micro` checkout with
`libtensorflow-microlite.a` built. Without a toolchain the targets still run what they can
and leave the rest `PENDING DEVICE`.

## Repository layout

```
mcugrad/             core package (Python stdlib only)
  tensor.py           Tensor, autograd tape, backward()
  ops/                 elementwise, matmul, conv, pool, norm, loss, shape — one file per op family
  nn.py                Module, Conv2d, BatchNorm2d, Linear, Sequential
  optim.py             SGD+momentum, Adam
  data/                MNIST / CIFAR-10 loaders (numpy allowed here), cache under data/
  io.py                .mcg weight format (save/load)
  ir/                  graph IR: nodes.py, trace.py, interp.py, passes/{fold_const,fold_bn,fuse,layout,dce}.py, verify.py, OPS.md
  planner/             liveness.py, greedy.py, heuristic.py (best_fit + hill_climb + no_planner + lower_bound), memmap.py
  quant/               calibrate.py, quantize.py, sim.py (bit-exact int8 simulator), int8ops.py, QUANT.md
  codegen/             emit.py, kernels/ (reference C ops for host tests), hosttest.py, CODEGEN.md
  _kernels/            C source for fp32 training kernels + ctypes loader (built by `make kernels`)
tests/                pytest; test_grad_*.py = finite-difference checks, test_ir_*, test_quant_*, test_codegen_*, test_planner.py, test_tflite_export.py
firmware/
  common/               portable bench loop (bench_main.c), board hooks, model/testset API contracts, stub model for building before codegen exists
  rp2040/               pico-sdk project
  esp32s3/              ESP-IDF v5 project
  tflm/                 TFLite Micro baseline (M8 only — TFLM lives here, never in mcugrad/ or core codegen)
  generated/            compiler output per model: model.{h,c}, testset.{h,c}
  parse_uart.py         device/host log -> CSV row
bench/                scripts that produce results/*.csv, results/figures/*, paper/tables/*.tex
  train.py, bench_ir.py, bench_planner.py, bench_quant.py, bench_ablations.py, bench_codegen.py,
  export_tflite.py, compare_tflm_host.py, collect_static.py, make_figures.py, make_tables.py, tflite_export/
results/              MILESTONE_N.md, *.csv, figures/, ABLATIONS.md, notes/, sizes/, weights/, logs/ — committed, never hand-edited numbers
  notes/                tflm_mismatch.md (TFLM diagnosis), esp32s3_build.md (ESP-IDF install + build log)
  sizes/                verbatim `size -A` / `idf.py size` output per board/model/runtime
  weights/              trained .mcg checkpoints
  logs/                 per-epoch training jsonl, host/device benchmark logs
paper/                IEEE LaTeX; tables generated by bench/make_tables.py from results/*.csv
```

## Reproducibility rules

- Never a fabricated measurement. If it cannot run on this machine, the harness and the
  exact on-device instructions are written down and the cell reads `PENDING DEVICE` —
  never a guessed number.
- Every `results/*.csv` and `results/ABLATIONS.md` is generated by a script under
  `bench/`, never hand-edited; header/column order is a contract other scripts (and
  `bench/make_tables.py`, `bench/make_figures.py`) read by name — see
  [`results/schema.md`](results/schema.md).
- Paper tables (`paper/tables/*.tex`) are regenerated from the CSVs, not typed by hand.
- Major design decisions (IR, quantization scheme, memory layout, file formats) are
  proposed as 2–3 options with tradeoffs before being committed to.

## Known limitations / open items

- **No on-device measurements yet.** No RP2040 or ESP32-S3 is attached to this machine:
  every `n`, `acc`, `cycles_median`, `us_median`, `stack_bytes`, `clock_hz` cell in
  `results/device.csv` is `PENDING DEVICE` for both runtimes. Cross-builds, linked static
  sizes and the host-side bit-exactness/latency checks are real (M7, M8).
- **CIFAR-10 int8 quantization numbers are stale.** `mcugrad.quant.quantize` gained a
  float32-scale rounding fix after the `cifar_mobilenet` rows of `results/quant.csv` were
  last written; the fix is very unlikely to move them (cross-checked via `bench_codegen.py`
  re-runs that changed every constant but no measured number), but the rows themselves are
  being re-generated by the lead rather than assumed — see the "STALE" section of
  [`results/MILESTONE_5.md`](results/MILESTONE_5.md).
- **Single seed.** MNIST and CIFAR-10 training (M2) and the hill-climb planner are each
  run at one seed; wall-clock times throughout `results/` are on a shared machine and are
  explicitly noted as indicative only, not reproducible latency numbers.
- **Fusion-off ablation is structural only.** `results/ABLATIONS.md`'s fusion-off arena/
  weight-byte numbers are computed from the same buffer-building rule as the fusion-on
  graph, not from an emitted `model.c`: `mcugrad.quant.quantize` only handles the fused
  conv/matmul node types, so the fusion-off graph cannot be quantized or built today, and
  there is no fusion-off binary to time.
- **TFLM's ESP32-S3 `cifar_mobilenet` image does not fit the default partition.** It links
  and produces a real `.bin` but overflows `CONFIG_PARTITION_TABLE_SINGLE_APP_LARGE`'s
  app partition by ~61 KB even at the 400-image flash test set; closing it needs a custom
  `partitions.csv`, a smaller test set, or streaming images over UART — a project-level
  decision, not guessed into a results cell (`results/MILESTONE_8.md`).
- **Requant multipliers >= 2^31 are rejected, not emitted.** `quantize_multiplier` follows
  TFLite's double-rounding `QuantizeMultiplier` exactly (its `shift > 30` clamp was removed in
  9742d2b; TFLite has one only under `TFLITE_SINGLE_ROUNDING`, which this build does not use;
  `shift < -31` flushes to `(0, 0)`). The C `mg_requant` cannot represent a left shift > 31
  (a C shift >= 32 on int32 is UB, and TFLite's own `1 << shift` is undefined there), so the
  simulator (`int8ops.check_shift`) and `codegen.emit` raise `ValueError` for any shift outside
  `[-31, 31]` instead of letting sim and C disagree. Every shift in the shipped models is in
  `[-17, 2]` (`tests/test_quant_large_shift.py`, `results/notes/tflm_mismatch.md` §7).
- **The memory planner's overlap check is O(n²).** `check_plan` is a pairwise scan over
  buffers (`mcugrad/planner/liveness.py`); fine at the few-hundred-buffer scale of the two
  target networks, would need an interval tree at larger scale (`results/MILESTONE_4.md`).
