# Evidence audit, 2026-10-21: what the device captures of 2026-10-13/14 actually measured

Every number here is copied from the file named beside it (`results/*.csv`, `results/sizes/**`,
`results/logs/device/**`, the firmware build trees under `firmware/**/build-*`, `paper/tables/numbers.tex`).
Nothing was re-measured on a board: no board was attached on 2026-10-21 (`ls /dev/cu.*` shows only the
Bluetooth ports). Items 1-3 were repaired from committed or on-disk evidence; items 4-7 are findings the
papers must state; items 8-11 are the new derived data and the re-runs.

## 1. Six RP2040 size files predated the flashed images (repaired)

`results/sizes/tflm/rp2040_*.size`, `tflm_ref/rp2040_*.size` and `onnx2c/rp2040_*.size` were captured in
September (commit 575a3e3 era), but the images the device runner flashed on 2026-10-13 were rebuilt that day
with harness v2 (build trees `firmware/tflm/rp2040/build-*`, `firmware/onnx2c/rp2040/build-*`, ELF mtimes
17:35-17:56). `arm-none-eabi-size -A` of those ELFs, now the committed `.size` files:

| row (rp2040) | flash_bytes before -> after | static_ram_bytes before -> after |
|---|---|---|
| tflm mnist_cnn | 961,368 -> 962,632 | 66,536 -> 66,544 |
| tflm cifar_mobilenet | 1,456,800 -> 1,458,080 | 112,296 -> 112,304 |
| tflm_ref mnist_cnn | 937,504 -> 938,728 | 66,468 -> 66,476 |
| tflm_ref cifar_mobilenet | 1,420,456 -> 1,421,640 | 112,228 -> 112,236 |
| onnx2c mnist_cnn | 842,584 -> 843,888 | 97,640 -> 97,648 |
| onnx2c cifar_mobilenet | 1,334,824 -> 1,336,120 | 208,360 -> 208,368 |

All ten mcugrad `.size` files and all ESP32-S3 `.size` files already matched their flashed ELFs byte for
byte (same comparison). `bench/collect_static.py` re-merged `results/device.csv`; only these six rows'
static cells changed, every latency cell is untouched.

## 2. The linker-map attribution predated the flashed images (repaired)

`results/sizes/linkmap.csv` came from the 2026-10-10 rebuild (a9c929e), before the `-O3` change (84b7d24)
and harness v2; its groups no longer summed to the committed ELF totals, and
`tests/test_make_tables_flash.py::test_model_only_flash_matches_linkmap` failed. `bench/collect_linkmap.py`
was re-run on the maps of the 2026-10-13 build trees; it now reports "22 links, all totals equal to
results/sizes/**.size", and the test passes. Model+runtime flash (KB, `paper/tables/linkmap.tex`) moved on the
ESP32-S3 only, where the old maps described the `-O2` build:

| esp32s3 link | M+R before -> after (KB) |
|---|---|
| mcugrad mnist_cnn | 11.4 -> 14.0 |
| mcugrad cifar_mobilenet | 49.5 -> 61.6 |
| onnx2c mnist_cnn | 11.3 -> 14.3 |
| onnx2c cifar_mobilenet | 53.4 -> 61.7 |
| tflm / tflm_ref (both models) | unchanged (84.0 / 155.6; 69.3 / 122.2) |

RP2040 links moved by at most 0.1 KB. On the ESP32-S3, mcugrad and onnx2c now tie on model+runtime flash;
leg F (mcugrad below TFLM with either kernel set) still holds in all four cells (`\DevClaim*F` = holds).

## 3. `docs/EXPLAINER.md` annotated numbers (repaired)

`bench/check_doc_numbers.py` flagged 13 annotated flash/text numbers that drifted with items 1-2; the
annotations were updated to the regenerated macros (136 annotated numbers now match).

## 4. The ESP32-S3 device images were built with IDF assertions enabled (not repaired: needs a board)

The repository's `firmware/esp32s3/sdkconfig.defaults` has set `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y`
since 84b7d24 (2026-10-10), and `docs/SPEC.md` rule 4 requires `-O3` and `NDEBUG` on every ESP32-S3 image.
But the ESP32-S3 build trees the device runner reused were created on 2026-09-22/23, and ESP-IDF does not
re-apply `sdkconfig.defaults` to an existing `sdkconfig`:

| build tree | sdkconfig mtime | assertions | `-DNDEBUG` lines in compile_commands.json |
|---|---|---|---|
| firmware/esp32s3/build-mnist_cnn (mcugrad) | 09-22 21:46 | ENABLE, level 2 | 0 |
| firmware/tflm/esp32s3/build-mnist_cnn-ref | 09-23 19:38 | ENABLE, level 2 | 0 |
| firmware/tflm/esp32s3/build-cifar_mobilenet-ref | 09-23 19:47 | ENABLE, level 2 | 0 |
| firmware/onnx2c/esp32s3/build-cifar_mobilenet | 09-23 20:15 | ENABLE, level 2 | 0 |
| firmware/esp32s3/build-esp32-cifar_mobilenet (ESP32 LX6, created 10-13) | 10-13 18:35 | DISABLE | 919 |
| firmware/tflm/esp32s3/build-esp32-cifar_mobilenet-ref (ESP32 LX6) | 10-13 18:53 | DISABLE | 1132 |
| firmware/tflm/rp2040/build-cifar_mobilenet-ref | (CMake Release) | n/a | 87 |

`-O3` was applied to every ESP32-S3 translation unit (it comes from CMake, not sdkconfig; `model.c`,
`bench_main.c`, `tflm_main.cc` and TFLM's `conv.cc` all carry `-O3` in the compile database), so the
optimisation level is like-for-like; the assertion setting is not. Consequence: TFLM's reference kernels
compile `TFLITE_DCHECK` to a real check unless `NDEBUG` is defined
(`managed_components/espressif__esp-tflite-micro/tensorflow/lite/kernels/internal/compatibility.h`), and the
reference convolutions index every input, filter and output element through `Offset()`, which carries four
such checks. mcugrad's generated C and onnx2c's C contain no assertions, so the asymmetry costs only TFLM.

What the data show (`results/device.csv`, `us_median`): TFLM reference kernels on the ESP32-S3 take
858,693 us (cifar_mobilenet) and 144,858 us (mnist_cnn), against 381,941 us and 68,791 us on the original
ESP32 (LX6, same 240 MHz, built with `NDEBUG`), i.e. 2.25x and 2.11x longer on the newer core, while mcugrad
runs 1.13x and 1.19x faster on the ESP32-S3 than on the ESP32. The ESP32-S3 reference-kernel ratios
(10.07x and 8.61x, `\DevLatRatioEspTflmRef*`) are therefore inflated by TFLM's debug checks; the ESP32
(LX6) ratios (4.03x / 3.38x, `\DevLatRatioLxSixTflmRef*`) and the RP2040 ratios (3.94x / 3.28x, `NDEBUG` on
both) are the like-for-like reference-kernel comparisons. Leg L of the claim holds on the ESP32-S3 under
either reading. Recapture recipe: delete `firmware/esp32s3/build-*`, `firmware/tflm/esp32s3/build-*` and
`firmware/onnx2c/esp32s3/build-*` (so that `sdkconfig` is regenerated from `sdkconfig.defaults`), then
`make measure BOARD=esp32s3 ...` per runtime and model, or `bench/device_run_esp32s3.py`, and confirm
`-DNDEBUG` in every `compile_commands.json` before flashing.

## 5. TFLM's arena was not right-sized on the boards; leg R was decided against the shipped capacity

Every TFLM log carries `arena_capacity_bytes` equal to the shipped `TFLM_ARENA_BYTES` of
`firmware/tflm/models/<model>_model.h` (4 x mcugrad's planner peak + 16 KiB: 47,744 B for mnist_cnn,
98,304 B for cifar_mobilenet), and `arena_bytes` (TFLM's `arena_used_bytes()`) of 9,524-9,588 B and
44,900-44,972 B. The two-pass right-sizing of `docs/DEVICE_RUNBOOK.md` (`make measure --tight-arena`) was
not run; `make measure` itself was not the capture path (no `.meta.json` sidecar exists; the captures came
from `bench/device_run_rp2040.py` and `bench/device_run_esp32s3.py`, which build incrementally, flash and
record the UART log). `bench/make_tables.py` now also derives the tightened figure: tight peak RAM = static
RAM - (capacity - used) + stack high-water (`\DevPeakRamTight*`, `\DevClaimRTight*`). With it, leg R holds
in all four cells; the smallest margin is 6.8% (ESP32-S3 mnist_cnn: mcugrad 31 KiB peak against TFLM 33.0
KiB tightened; `\DevClaimRTightMinMarginPct`). This is arithmetic on the logs, not a measurement.

## 6. TFLM with CMSIS-NN on the RP2040 is partly dual-core

`.deps/pico-tflmicro/src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c` line 43
defines `TF_LITE_PICO_MULTICORE` unconditionally and launches `core1_mat_mul_worker` on the second core
(`multicore_launch_core1`, line 919). That kernel is called by `arm_convolve_1x1_s8_fast`,
`arm_convolve_1x1_s8`, `arm_convolve_1_x_n_s8` and `arm_convolve_s8`. `arm-none-eabi-nm` of the flashed
images: `build-mnist_cnn` and `build-cifar_mobilenet` (CMSIS-NN) each link 3 of those symbols; the
reference-kernel images link none. So the `tflm` rows on the RP2040 (1.43x / 1.20x against mcugrad) are a
two-core baseline against single-core mcugrad; the `tflm_ref` rows and all mcugrad rows are single-core.
The ESP32-S3 benchmark task is pinned to core 0 under dual-core FreeRTOS.

## 7. The harness was fixed before the captures, but not at a tag named `fin-m2`

No tag `fin-m2` exists (tags: `fin-m1` = a9c929e, `m8`, `m9`). Harness v2 (`harness_version=2` printed by
every log) is commit c97ca91 (2026-10-10), with the stack-paint fix 38b9d35 (2026-10-10 17:39); the
pre-registered claim is commit 34bd0a7 (2026-10-10 14:52, `docs/SPEC.md`). The first ESP32-S3 capture was
committed in 29322f3 (2026-10-13 17:19) and the RP2040/ESP32 captures in d0e5d2d (2026-10-14). One later
harness edit, 9075222 (2026-10-13 18:31), adds an ESP8266-only input-copy path under `#ifdef
BENCH_FETCH_IMAGE`; the compiled harness of the other boards is unchanged by it. The ESP-IDF images were
built from working trees that `idf.py` reported as `-dirty`; what the uncommitted changes were is not
recorded.

## 8. Fuzz campaign re-run on the current kernels

`results/fuzz_codegen.csv` dated from 2026-09-26 and predated the int8 kernel rewrite 5f51cf3 (2026-10-03).
Re-run on 2026-10-21 (`python3 bench/fuzz_codegen.py --n 1000`): 989 of 1,000 seeds ok, 0 mismatched bytes
over 7,912 inputs and 199,808 output bytes, 989 compiled under `-Werror`; 11 seeds `rejected` by
`PadValueOutOfRange`, the quantizer's refusal (042bc74, 2026-10-03) of a constant pad value that its input's
int8 range cannot represent, which `bench/fuzz_codegen.py` records as a documented rejection, not a failure.
Macros: `\FuzzOk`, `\FuzzRejected`, `\FuzzBytesDiff`.

## 9. Scale-precision study extended to the remaining trained checkpoints

`bench/bench_scale_rounding.py --fusion both` was started on 2026-10-21 on the eight committed checkpoints
the study did not cover (`mnist-sgd-e10-s0..4`, `cifar10-sgd-s1`, `cifar10-sgd-s2`,
`cifar10_resnet-sgd-s0`); rows are merged into `results/scale_rounding.csv` as each finishes. Coverage is
reported by the new macros `\ScaleRndTrainedCheckpoints`, `\ScaleRndTrainedArchs` and
`\ScaleRndTrainedModels`. Finished 2026-10-22: all 16 graphs merged; the study now covers 12 trained checkpoints of 3 architectures (24 trained graphs) plus 18 untrained controls (`results/scale_rounding.csv`, 42 rows). The trained ResNet-8 differs on 128 of 10,000 images and flips 1 class (`\ScaleRndCifarOneZeroResnetSgdSZero*`), so the residual `add` path is now covered by a trained checkpoint.

## 10. Paired per-image fusion comparison

`bench/paired_predictions.py` reads the committed host dumps `results/logs/emu/host_<model>{,_nofuse}.log`
and writes `results/paired_predictions.csv`: on the 400 CIFAR-10 flash images fusion changes 19
predictions (7 correct only fused, 6 correct only unfused; exact McNemar p = 1.00); on the 1,000 MNIST images
it changes 1 (1 and 0; p = 1.00). Macros `\Paired<Model>FusedNofuse*`.

## 11. Emulated instruction ratio against measured latency ratio

`\EmuDevRatioDiffPct*`: on ARMv6-M/RP2040 the emulated TFLM-reference/mcugrad instruction ratio is within
7.5% of the measured latency ratio (-7.5% mnist_cnn, -6.9% cifar_mobilenet). On Xtensa/ESP32-S3 the
emulated counts (2026-10-03, mcugrad `-O2` with assertions against TFLM `-O3` with assertions) sit 16.5% and
13.0% below the measured ratios, which themselves carry the assertion asymmetry of item 4. A Xtensa
re-run under the current `-O3`/`NDEBUG` defaults (`python3 bench/run_emulated.py --isa xtensa`) was
started on 2026-10-21 and attempted again on 2026-10-24 (`--jobs 3`). Both attempts built all six -O3/NDEBUG images under `firmware/*/build-emu-*` but stopped before the TFLM runs with `no MCUGRAD_DONE in log` (a QEMU run that did not finish under heavy host load), so `results/emulated.csv` and the committed Xtensa logs are unchanged and the papers keep the 2026-10-03 provenance. The one mcugrad run whose log was compared before being discarded (`mnist_cnn_nofuse`) reproduced the committed `cycles_median` (145,482 ticks) exactly; TFLM's counts under NDEBUG remain unmeasured.

## Reproduce

```sh
python3 bench/collect_static.py && python3 bench/collect_linkmap.py   # after regenerating .size files
python3 bench/paired_predictions.py
python3 bench/fuzz_codegen.py --n 1000
python3 bench/bench_scale_rounding.py --weights results/weights/<ckpt>.mcg ... --fusion both
python3 bench/make_tables.py && python3 bench/check_doc_numbers.py
python3 -m pytest -q tests/test_make_tables_flash.py tests/test_make_tables_device.py tests/test_make_tables_emu.py
```
