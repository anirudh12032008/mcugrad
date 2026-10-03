# Milestone 8 — TFLite Micro baseline

Python 3.14.5, macOS (Apple silicon), Apple clang 21.0.0, `arm-none-eabi-gcc` 15.3.1
(Arm GNU toolchain 15.3.rel1), cmake 4.4.3, git `ea719dc` (+ uncommitted M7/M8 work).
Third party, pinned by commit: `tensorflow/tflite-micro` `9f638f1`, `raspberrypi/pico-tflmicro`
`dfea53b`, `flatbuffers` (pip) 25.12.19.

Re-measured at `fa072e4` (+ uncommitted M9 work) after the float32-scale quantizer fix, the
400-image CIFAR test set and the ESP-IDF v5.5.5 install.

No board is attached, so every on-device cell is `PENDING DEVICE`; the host cross-check below
is real and was run on this machine. **TensorFlow is still not a dependency anywhere** — the
`.tflite` files are hand-encoded flatbuffers (`bench/tflite_export/`) and the only TFLM code is
the C++ runtime, which lives under `firmware/tflm/` and is never imported by `mcugrad/`.

Two things changed since M8 first ran, both in mcugrad's favour:

* **`cifar_mobilenet` is now bit-exact against TFLM too** — 0 of 4000 int8 logit elements
  differ, where M8 recorded 13 of 10000. The cause was mcugrad baking requant multipliers from
  float64 scales; see "Root cause of the former 13/10000 mismatch" below.
* **The ESP32-S3 TFLM sizes are real for both models**, and the RP2040 `cifar_mobilenet` TFLM
  build now links, because the flash test set is 400 images. ESP32-S3 `cifar_mobilenet` needed
  a custom 3 MB `factory` partition table (`firmware/{esp32s3,tflm/esp32s3}/partitions.csv`,
  `results/notes/esp32s3_build.md`) to fit the TFLM interpreter and kernels; the default
  `SINGLE_APP_LARGE` table (1,536,000 B) was 61,120 B too small at 400 images.

## Scope delivered

- `bench/export_tflite.py` — runs the **same** pipeline as `bench/bench_codegen.py`
  (`load .mcg -> trace -> passes.optimize -> collect_ranges(512) -> quantize(per_channel=True)`),
  then serialises the int8 IR graph to a TFLite flatbuffer instead of C99. It does not emit a
  test set at all: the one `bench/bench_codegen.py` already wrote is what both firmwares
  compile. Writes, per model, into
  `firmware/tflm/models/`: `<m>.tflite`, `<m>_model.{h,c}` (the same bytes as a 16-byte-aligned
  C array + the `MODEL_*` macros + the exact `MicroMutableOpResolver` op list) and
  no test-set copy: the TFLM builds compile `firmware/generated/<m>/testset.c` directly.
- `firmware/tflm/common/tflm_main.cc` — drop-in replacement for `firmware/common/bench_main.c`:
  same loop, same `MCUGRAD_RESULT` keys, parsed by `firmware/parse_uart.py` **unchanged**. The
  board hook files are reused, not duplicated (`firmware/rp2040/main.c`,
  `firmware/esp32s3/main/main.c`, `firmware/common/host_main.c`, `firmware/common/platform.h`).
- `firmware/tflm/rp2040/` (pico-sdk + `pico-tflmicro`) and `firmware/tflm/esp32s3/`
  (ESP-IDF + the `espressif/esp-tflite-micro` managed component); `firmware/tflm/build_host.sh`
  for the no-board build.
- `bench/compare_tflm_host.py` — stdlib-only per-image cross-check: builds and runs the host
  TFLM binary with `-DTFLM_DUMP_ARGMAX`, drives `firmware/generated/<model>/host_build/libmodel`
  over the images parsed out of the same `testset.c`, and reports argmax agreement, images with
  byte-identical int8 logit vectors and differing logit elements into
  `results/logs/host/tflm_vs_mcugrad_<model>.log`. Run by `make m8-tflm`; it exits non-zero if
  any logit element differs.
- The `runtime=tflm` rows of `results/device.csv`. (M8 shipped a separate
  `bench/collect_tflm_static.py` -> `results/device_tflm_pending.csv`; both are gone —
  `bench/collect_static.py` now writes both runtimes into the one CSV, which is what the
  `runtime` column in `results/schema.md` was for.)
- Two exporter bugs found and fixed (below), each with a regression test in
  `tests/test_tflite_export.py`. `make m8-tflm`.

## Exporter bugs the real models exposed

`bench/tflite_export/export.py` had only ever been driven by the hand-built graph in
`tests/test_tflite_export.py`, which happened to be written in TFLite's conventions rather than
mcugrad's. Both bugs are silent: shapes, dtypes and quant params all stay valid.

1. **Fully-connected weights.** mcugrad keeps matmul weights as `[K,N]` with per-channel scales
   on axis 1 (`mcugrad/quant/QUANT.md`); TFLite's `FULLY_CONNECTED` wants `[N,K]` on axis 0.
   The exporter passed the const through untransposed.
2. **Depthwise weights.** mcugrad's OHWI depthwise weights are `[C,KH,KW,1]`; TFLite's are
   `[1,KH,KW,C]`. The exporter *reshaped* the tensor instead of transposing the data, so the
   channel index moved from the slowest- to the fastest-varying axis without the bytes moving.
   Measured effect on the trained `cifar_mobilenet`: TFLM predicted class 8 for all 1000
   images, 106/1000 correct (chance), versus 829/1000 for mcugrad's C on identical input.
   After the fix both are 829/1000 (and 333/400 on the 400-image flash set used today).

The layout guard in `tensor()` also rejected any 4-D `NCHW` value outright, which no real
mcugrad graph can satisfy: the layout pass leaves the graph *input* `NCHW` and inserts an
explicit `transpose`. It is now checked only where NHWC is actually required (conv/pool
operands, via `nhwc()`), so `TRANSPOSE` nodes round-trip. A per-tensor activation's
`quant["axis"]` is `None` in mcugrad's schema and is now written as TFLite's default
`quantized_dimension = 0`.

## Exported models (real, this machine)

`python3 bench/export_tflite.py --calib 512` (tens of minutes wall, dominated by the
pure-Python fp32 calibration interpreter; ~2 min of it is `mnist_cnn`). The M8 run typed
`--n 1000` as well; that flag only ever echoed itself into the summary line and was removed in
review — `n_images` below is now read back from `firmware/generated/<model>/testset.h`, which is
the count the firmware actually compiles:

```
model=mnist_cnn tflite_bytes=13296 n_tensors=22 n_ops=10 opcodes=39+34+3+17+22+9 n_images=1000 mcugrad_arena=7840 tflm_arena_cap=47744
model=cifar_mobilenet tflite_bytes=68000 n_tensors=60 n_ops=23 opcodes=34+3+4+1+22+9 n_images=400 mcugrad_arena=20480 tflm_arena_cap=98304
wrote /Users/anirudh/mcugrad/firmware/tflm/models (mcugrad C models for the same graphs: /Users/anirudh/mcugrad/firmware/generated)
```
Re-exported after the float32-scale quantizer fix, so the `.tflite` and the generated `model.c`
are the same model down to the requant multipliers. `tflite_bytes`, `n_tensors`, `n_ops` and
`opcodes` are unchanged from M8 — only constant *values* moved. The export was run twice against
the same checkpoints and all six files in `firmware/tflm/models/` came out **byte-identical**
(`shasum -a 256`), i.e. the exporter is deterministic.

| model | ops | tensors | builtins registered | `.tflite` | mcugrad weights | mcugrad `model.c` |
|---|---|---|---|---|---|---|
| mnist_cnn | 10 | 22 | TRANSPOSE, PAD, CONV_2D, MAX_POOL_2D, RESHAPE, FULLY_CONNECTED | 13,296 B | 9,200 B | 51,983 B |
| cifar_mobilenet | 23 | 60 | PAD, CONV_2D, DEPTHWISE_CONV_2D, AVERAGE_POOL_2D, RESHAPE, FULLY_CONNECTED | 68,000 B | 40,232 B | 206,569 B |

The TFLM builds compile `firmware/generated/<model>/testset.c` itself — via
`firmware/common/testset_api.h`, the same header the mcugrad firmware uses — so both runtimes see
exactly the same quantised int8 images (1000 for `mnist_cnn`, 400 for `cifar_mobilenet`) by
construction, not by comparison. (The first M8 run used a byte-identical
`<model>_testset.{h,c}` copy under `firmware/tflm/models/`; that copy is gone and nothing
regenerates it.)

## Host TFLM build and cross-check (real, this machine)

```
git clone --depth 1 https://github.com/tensorflow/tflite-micro $TMPDIR/tflite-micro
cd $TMPDIR/tflite-micro
gmake -f tensorflow/lite/micro/tools/make/Makefile microlite -j8
#   -> gen/osx_arm64_default_gcc/lib/libtensorflow-microlite.a   (1,640,120 B)

cd /path/to/mcugrad
TFLM_ROOT=$TMPDIR/tflite-micro firmware/tflm/build_host.sh mnist_cnn
$TMPDIR/bench_tflm_mnist_cnn | tee results/logs/host/tflm_host_mnist_cnn.log
python3 firmware/parse_uart.py results/logs/host/tflm_host_mnist_cnn.log
```

Three environment notes, all recorded because they cost time:

- macOS ships GNU make 3.81; TFLM's Makefile requires >= 3.82 (`brew install make`, then `gmake`).
- The downloader verifies MD5s. `ruy`'s pin is a GitHub *commit* archive, whose zip is not
  byte-stable, so it failed (`expected abf7a91e…, got 8ccf5188…`) while all four tag archives
  matched. Resolved by fetching the pinned commit `d3712831…` with git (content verified by
  the commit SHA, a stronger check than the MD5) into `downloads/ruy` and writing the
  `.download_complete` stamp. Nothing in this repo pins that MD5.
- `build_host.sh` must pass **`-DTF_LITE_STATIC_MEMORY`** (and the rest of the library's
  `COMMON_FLAGS`). That macro changes the `TfLiteTensor` layout; without it the caller reads
  the wrong struct fields — `tensor->type` came back as `FLOAT32` on an int8 model, and
  `tensor->dims` segfaulted.

### Accuracy and per-image agreement vs mcugrad's generated C

One command, `make m8-tflm`'s last step:

```
TFLM_ROOT=$TMPDIR/tflite-micro python3 bench/compare_tflm_host.py mnist_cnn cifar_mobilenet
```
mcugrad side: `firmware/generated/<model>/host_build/libmodel.dylib` (the M6/M7 host build,
`cc -O2 -std=c99 -Wall -Wextra -pedantic -Werror`) driven through ctypes over the int8 images
parsed straight out of `firmware/generated/<model>/testset.c`.
TFLM side: `firmware/tflm/build_host.sh <model> -DTFLM_DUMP_ARGMAX`, which prints
`MCUGRAD_ARGMAX <i> <pred> <label> <10 int8 logits>` per image. Same file, same bytes, both sides.

Verbatim (`results/logs/host/tflm_vs_mcugrad_<model>.log`):

```
model=mnist_cnn n=1000 argmax_agree=1000/1000 identical_images=1000/1000 differing_elements=0/10000 max_abs_diff=0 mcugrad_correct=982 tflm_correct=982
model=cifar_mobilenet n=400 argmax_agree=400/400 identical_images=400/400 differing_elements=0/4000 max_abs_diff=0 mcugrad_correct=333 tflm_correct=333
```

| model | n | mcugrad correct | TFLM correct | argmax agree | images with identical int8 logits | differing logit elements | max abs diff |
|---|---|---|---|---|---|---|---|
| mnist_cnn | 1000 | 982 (0.9820) | 982 (0.9820) | **1000 / 1000** | **1000 / 1000** | **0 / 10000** | 0 |
| cifar_mobilenet | 400 | 333 (0.8325) | 333 (0.8325) | **400 / 400** | **400 / 400** | **0 / 4000** | 0 |

`n` is the emitted flash test set, which is 1000 images for `mnist_cnn` and 400 for
`cifar_mobilenet` (`results/MILESTONE_6.md`, "Flash: the CIFAR test set is 400 images").
`cifar_mobilenet`'s host bit-exactness against `mcugrad.quant.sim` is still checked over 1000
images by `bench/bench_codegen.py` (`results/host_bitexact.csv`); only the TFLM comparison is
limited to what the firmware compiles.

**Both models are now bit-exact.** Every one of the 14,000 output int8 logits produced by TFLM's
reference kernels equals mcugrad's generated C, byte for byte, across
`transpose, pad, conv2d(+relu), depthwise_conv2d(+relu), maxpool2d, avgpool2d, reshape,
fully_connected`. That confirms `mcugrad/quant/QUANT.md`'s requant
(`quantize_multiplier` / SRDHM / RDBPOT), the relu-fusion clamp (`act_min = y_zp`), the bias
scale rule (`s_in * s_w[c]`), the avgpool rounding and the pad-with-zero-point convention match
TFLite's to the last bit.

### Root cause of the former 13/10000 mismatch

M8 shipped with `cifar_mobilenet` at 13 differing logit elements over 5 images (`mnist_cnn` was
0/10000) and no established cause. It has since been diagnosed and fixed; the full workings,
with the per-node localisation and the decisive experiment, are in
`results/notes/tflm_mismatch.md`. In ~10 lines:

1. No kernel was wrong. Both runtimes executed byte-identical weights, biases and zero points,
   and the same gemmlowp `SRDHM`+`RDBPOT` arithmetic; every `shift_*[]` already agreed.
2. They disagreed only on the per-channel **requant multiplier**. mcugrad baked
   `quantize_multiplier(s_in * s_w[c] / s_out)` from its **float64** calibration scales; TFLM
   re-derives it at `Prepare()` time from the **float32** scales the `.tflite` can hold
   (`kernel_util.cc`, `PopulateConvolutionQuantizationParams`).
3. Float32 rounding of those three scales moves the Q31 multiplier by up to ~1.5e-7 relative
   (observed max 159 of 2^31), which flips a result only when `SRDHM` lands within that distance
   of a rounding boundary — e.g. `6463.499949` vs `6463.500032` on image 300, node 6.
4. It did so for **803 of 810** multipliers in `cifar_mobilenet` and **34 of 34** in `mnist_cnn`:
   `mnist_cnn`'s original "bit-exact" result was luck, not agreement.
5. The first divergence was a plain `CONV_2D` on two of the five images and the *first* op of the
   graph on a third, so M8's guess at `depthwise_conv2d` was wrong; `avgpool2d` and `PAD` were
   innocent, as M8 suspected.
6. Decisive experiment: rewriting **only** the `mult_*[]` arrays with the multipliers TFLM
   re-derives, changing nothing else, gave 1000/1000 identical images and 0/10000 differing
   elements, and bit-identical intermediates at every one of the 15 tensors.
7. The fix is one helper in `mcugrad/quant/quantize.py`: `_f32()` rounds every scale to float32
   where it is created (`act_qparams`, `_weight_scales`). The emitted C then implements exactly
   the model the `.tflite` exports, rather than one a few ulps away.
8. Blast radius, measured: **0** int8 weight bytes changed in either model; ~30 of 810
   `cifar_mobilenet` int32 biases may move by ±1 (both runtimes see the same ones); activation
   zero points are unaffected.
9. `tests/test_quant_scales.py` locks it in: after `quantize(...)`, every `quant["scale"]` must
   be float32-representable.
10. The consequence for the paper: identical arithmetic with TFLite is now **by construction**,
    not by measurement, and `mnist_cnn`'s bit-exactness is structural rather than a coincidence.

### Host latency and arena (indicative only — this is a laptop, not an MCU)

`us_median` here is wall-clock on macOS/arm64, so it says nothing about device latency; the
`arena_bytes` column is real and is what matters for the memory table. Both harnesses use the
same **`BENCH_RUNS=5`** protocol: the whole test set is run five times and the reported median
is the median over runs of each run's per-image median (`*_run_medians` in the logs,
`results/schema.md`). Logs: `results/logs/host/{mcugrad,tflm}_host_<model>.log`.

| model | runtime | n | correct | us_median (host) | us_run_medians | arena_bytes |
|---|---|---|---|---|---|---|
| mnist_cnn | mcugrad | 1000 | 982 | 1,935 | 1935,1932,1941,1934,1942 | 7,840 (planner peak = liveness lower bound) |
| mnist_cnn | tflm | 1000 | 982 | 1,024 | 1022,1095,1034,1024,1016 | 10,368 (`interpreter.arena_used_bytes()`) |
| cifar_mobilenet | mcugrad | 400 | 333 | 11,074 | 11075,11074,10990,11071,11118 | 20,480 (planner peak = lower bound) |
| cifar_mobilenet | tflm | 400 | 333 | 6,111 | 6175,6111,5999,6105,6185 | 46,800 (`arena_used_bytes()`) |

**Do not read a speedup either way out of this table.** Two reasons beyond the obvious one that
a loaded laptop is not an MCU: the TFLM kernels come from `libtensorflow-microlite.a`, built
with the TFLM Makefile's own optimization levels rather than our `-O2`; and
`firmware/tflm/common/tflm_main.cc` **copies the input image into the interpreter's arena
before starting the timer** (`for (b...) in->data.int8[b] = testset_images[i][b];` sits above
`bench_cycles()`), while mcugrad's `model_run(testset_images[i], s_out)` reads the flash array
directly and needs no copy. The copy is excluded from TFLM's timed region, so TFLM is if
anything flattered here. The host figures moved between M8 and today (mnist_cnn tflm 702 ->
1,024 us) purely with machine load and the 5-pass protocol. The defensible latency comparison is
the RP2040/ESP32-S3 one, and it is `PENDING DEVICE`.

TFLM's arena also holds per-tensor metadata and its own bookkeeping, and TFLM's `PAD` outputs
are separate buffers, so the arena figures are not a like-for-like planner comparison; the
mcugrad numbers are activation bytes only. `arena_used_bytes()` is unchanged from M8 on both
models (10,368 / 46,800) — the float32-scale fix moves constants, not buffer sizes.

## RP2040 cross-compile (real, this machine — build only, no board)

```
git clone --depth 1 https://github.com/raspberrypi/pico-tflmicro $TMPDIR/pico-tflmicro
export PATH="$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi/bin:$PATH"
cmake -S firmware/tflm/rp2040 -B firmware/tflm/rp2040/build-mnist_cnn \
      -DPICO_SDK_PATH=$HOME/pico-sdk -DPICO_TFLMICRO_PATH=$TMPDIR/pico-tflmicro \
      -DMCUGRAD_TFLM_MODEL=mnist_cnn \
      -Dpicotool_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool
cmake --build firmware/tflm/rp2040/build-mnist_cnn --target mcugrad_tflm_bench -j8
arm-none-eabi-size -A firmware/tflm/rp2040/build-mnist_cnn/mcugrad_tflm_bench.elf \
      > results/sizes/tflm/rp2040_mnist_cnn.size
```
(and the same with `-DMCUGRAD_TFLM_MODEL=cifar_mobilenet`.)

Both models build clean and link: `mcugrad_tflm_bench.bin` is 961,380 B for `mnist_cnn`
(`.uf2` 1,923,072 B) and 1,456,812 B for `cifar_mobilenet` (`.uf2` 2,913,792 B); both fit the
Pico's 2 MB flash.
Two things in `firmware/tflm/rp2040/CMakeLists.txt` exist only to make pico-tflmicro usable
here, both commented in place:

- `add_subdirectory(... EXCLUDE_FROM_ALL)` — pico-tflmicro also defines ~200 of its own kernel
  test executables, which a plain `cmake --build` would build.
- `detection_postprocess.cpp` is dropped from the `pico-tflmicro` target: it instantiates the
  flatbuffer *writer* templates, which pico-tflmicro's vendored flatbuffers cannot compile with
  `arm-none-eabi-g++` 15 (pico-tflmicro pins 13.3). We never register that kernel.

### Static size, both models (`size -A`, Release/-O3)

| model | runtime | `.text` | `.rodata` | `.data` | `.bss` | flash total | static RAM | arena |
|---|---|---|---|---|---|---|---|---|
| mnist_cnn (1000 imgs) | mcugrad | 37,004 | 796,864 | 3,944 | 19,744 | **838,112** | **23,880** | 7,840 |
| mnist_cnn (1000 imgs) | tflm, arena cap 47,744 (as shipped) | 139,508 | 815,312 | 6,248 | 60,096 | **961,368** | **66,536** | see note |
| mnist_cnn (1000 imgs) | tflm, arena tightened to 10,368 | 139,508 | 815,312 | 6,248 | 22,720 | **961,368** | **29,160** | see note |
| cifar_mobilenet (400 imgs) | mcugrad | 50,908 | 1,278,304 | 3,944 | 27,584 | **1,333,456** | **31,720** | 20,480 |
| cifar_mobilenet (400 imgs) | tflm, arena cap 98,304 (as shipped) | 135,876 | 1,314,376 | 6,248 | 105,856 | **1,456,800** | **112,296** | see note |

Size files: `results/sizes/rp2040_<model>.size` (M7) and `results/sizes/tflm/rp2040_<model>.size`,
plus `results/sizes/tflm/rp2040_mnist_cnn.tight-arena-10368.size` for the tightened variant.
The mcugrad rows are the re-links after the int8 kernel optimisation (`results/MILESTONE_6.md`);
before it mcugrad `.text` was 36,844 / 43,092 B and flash 837,952 / 1,325,640 B, same RAM.

Totals use `bench/collect_static.py`'s classifier (flash = `.boot2 + .text + .rodata +
.binary_info +` the flash image of `.data`; RAM = `.data + .bss +` the RAM-resident sections;
`.heap`, `.stack_dummy`, `.stack1_dummy` are link reservations and excluded). Each pair carries
the same test set in `.rodata` (785,000 B / 1,229,200 B); subtracting it, code+data is 53,112 B
for mcugrad against 176,368 B for TFLM on `mnist_cnn`, and 104,256 B against 227,600 B on
`cifar_mobilenet` — TFLM's interpreter plus its reference kernels costs roughly 100-135 KB of
`.text`+`.bss` that mcugrad's straight-line generated C does not need. Static RAM is the sharper
contrast: 23,880 vs 66,536 B on `mnist_cnn` and 31,720 vs 112,296 B on `cifar_mobilenet`, though
the TFLM figure there includes the generous arena capacity (next paragraph).

`TFLM_ARENA_BYTES` defaults to a deliberately generous `4 * planner_peak + 16 KiB`, because
TFLM's arena requirement is only known after `AllocateTensors()`. The tightened row uses the
**host-measured** 10,368 B (`-DMCUGRAD_TFLM_ARENA_BYTES=10368`); the device figure may differ
(32-bit pointers make TFLM's per-tensor metadata smaller), so the tightened build must be
confirmed by the board's own `arena_bytes` line before it is used as a result. The shipped
`.uf2` and the `runtime=tflm` rows of `results/device.csv` use the generous arena, which is why
only the tightened build's static-RAM figure is a fair like-for-like RAM comparison.

### cifar_mobilenet at 1000 images did not fit; at 400 it does

M8 recorded this link failure, with the flash test set at 1000 images:

```
ld: mcugrad_tflm_bench.elf section `.rodata' will not fit in region `FLASH'
ld: region `FLASH' overflowed by 1203060 bytes
```
1000 CIFAR-10 images are 3,072,000 B of `const`, which alone exceeds the Pico's 2 MB. It was a
property of the test set, not of TFLM: the mcugrad build of the same model overflowed the same
region by 1,071,796 B (`results/MILESTONE_7.md`). With the emitted set cut to 400 images
(1,229,200 B; `results/MILESTONE_6.md`) **both** runtimes link, and both rows above are real.

## ESP32-S3 cross-compile (real, this machine — build only, no board)

ESP-IDF v5.5.5 with the `espressif/esp-tflite-micro ~1.3.0` managed component (which pulls
`espressif__esp-nn`); versions and install log in `results/notes/esp32s3_build.md`.

```
. $HOME/esp/esp-idf/export.sh
cd firmware/tflm/esp32s3
for M in mnist_cnn cifar_mobilenet; do
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_TFLM_MODEL=$M build
  xtensa-esp32s3-elf-size -A build-$M/mcugrad_tflm_bench.elf \
      > ../../../results/sizes/tflm/esp32s3_$M.size
done
```

Both projects now use a custom `partitions.csv` — a single 3 MB `factory` app partition
(`nvs` 0x6000, `phy_init` 0x1000, `factory` 0x300000 at 0x10000) in place of IDF's default
`SINGLE_APP_LARGE` table (1,536,000 B) — and require a flash module >= 4 MB
(`CONFIG_ESPTOOLPY_FLASHSIZE_4MB`); see `results/notes/esp32s3_build.md` and
`firmware/README.md`. `mnist_cnn` and the mcugrad `cifar_mobilenet` were rebuilt against it too,
so every row below is measured against the identical layout; their `flash_bytes`/
`static_ram_bytes` are byte-identical to the pre-partition-table numbers (ELF sections don't
depend on the partition table).

| model | runtime | flash_bytes | `idf.py size` total | static_ram_bytes | size file |
|---|---|---|---|---|---|
| mnist_cnn | mcugrad | 989,967 | 989,967 | 29,956 | `results/sizes/esp32s3_mnist_cnn.size` |
| mnist_cnn | tflm | 1,079,351 | 1,079,351 | 69,924 | `results/sizes/tflm/esp32s3_mnist_cnn.size` |
| cifar_mobilenet | mcugrad | 1,473,239 | 1,473,239 | 37,796 | `results/sizes/esp32s3_cifar_mobilenet.size` |
| cifar_mobilenet | tflm | 1,597,003 | 1,597,003 | 115,708 | `results/sizes/tflm/esp32s3_cifar_mobilenet.size` |

`flash_bytes` equals `idf.py size`'s "Total image size" to the byte on every link — all four now
fit. IRAM occupancy is 55,563 B for the TFLM builds (55,479 B for mcugrad) and is deliberately
not in `static_ram_bytes` — see `results/sizes/README.md`.

**The TFLM `cifar_mobilenet` image now fits, with the 3 MB `factory` partition.** At 400 images
it is 1,597,120 B (`.bin`); IDF's `app_check_size` passed with 0x17a140 B (1,548,608 B, 49%)
free against the 0x300000 B partition:

```
mcugrad_tflm_bench.bin binary size 0x185ec0 bytes. Smallest app partition is 0x300000 bytes. 0x17a140 bytes (49%) free.
```
Against the old `CONFIG_PARTITION_TABLE_SINGLE_APP_LARGE` partition (0x177000 = 1,536,000 B) the
same image was **61,120 B (0xeec0) over** — the gap was TFLM's ~125 KB of interpreter and
kernels, not the images, since the mcugrad build of the same model and test set fit that table
with 62,761 B to spare (64,573 B before the int8 kernel optimisation). Its `results/device.csv` cells are now real
(`static_ram_bytes=115708`, `flash_bytes=1597003`); latency/accuracy/arena stay
`PENDING DEVICE`, same as every other on-device cell — no board is attached. The
`OVERSIZE-testset400` size files have been deleted; `results/sizes/tflm/esp32s3_cifar_mobilenet.size`
and `.idfsize` are the real ones.

## Device rows

`results/device.csv` now holds **both** runtimes, written by `bench/collect_static.py`; the
separate `results/device_tflm_pending.csv` and `bench/collect_tflm_static.py` are gone and
nothing has to be merged by hand any more. The `runtime=tflm` half:

| board | runtime | model | quant | fusion | planner | n | acc | cycles_median | us_median | arena_bytes | static_ram_bytes | flash_bytes | stack_bytes | clock_hz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rp2040 | tflm | cifar_mobilenet | int8 | on | on | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 112296 | 1456800 | PENDING DEVICE | PENDING DEVICE |
| rp2040 | tflm | mnist_cnn | int8 | on | on | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 66536 | 961368 | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | tflm | cifar_mobilenet | int8 | on | on | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 115708 | 1597003 | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | tflm | mnist_cnn | int8 | on | on | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 69924 | 1079351 | PENDING DEVICE | PENDING DEVICE |

`arena_bytes` is `PENDING DEVICE` on every row because, unlike the mcugrad rows (where it is a
`#define` in `model.h`), TFLM only reports it at run time — the host runs measure 10,368 B and
46,800 B, but a 32-bit target's per-tensor metadata is smaller, so those are not device figures.
The `esp32s3 / cifar_mobilenet` row's `static_ram_bytes`/`flash_bytes` are now real too: the
custom 3 MB `factory` partition (`results/notes/esp32s3_build.md`) lets that build pass
`app_check_size`, where it previously overflowed the default partition. All four `esp32s3` and
`rp2040` `static_ram_bytes`/`flash_bytes` cells are real; only the timing/accuracy/arena cells
on every row wait on a board.

### TFLM with reference kernels (`runtime=tflm_ref`, build only — no board)

Reviewer request: a TFLM build whose int8 kernels are TFLM's portable reference C rather than
the vendor-optimized ones, so the on-device latency can split interpreter overhead from kernel
quality (`tflm_ref` vs `mcugrad`: same scalar-C class of kernels; `tflm` vs `tflm_ref`: kernel
quality alone). Both projects take `-DTFLM_KERNELS=reference` (default `optimized`, i.e. the
`runtime=tflm` rows above are unchanged):

* **RP2040** (`firmware/tflm/rp2040/CMakeLists.txt`): every `kernels/cmsis_nn/*.cpp` is dropped
  from `pico-tflmicro`, and upstream `kernels/{conv,depthwise_conv,fully_connected,pooling}.cc`
  are fetched at tflite-micro `87d5152` (SHA-256 pinned), the head pico-tflmicro `dfea53b`
  synced from — its `*_common.cpp`/`.h` for those ops are byte-identical to that commit's modulo
  the sync's `CMSIS_NN`->`ARDUINO` rewrite. `arm-none-eabi-nm` on both ELFs: **0** `arm_*`
  symbols (the optimized `mnist_cnn` ELF has 37); the map shows `Register_CONV_2D` etc. resolved
  from `conv.cc.o`, not `cmsis_nn/conv.cpp.o`.
* **ESP32-S3** (`firmware/tflm/esp32s3/CMakeLists.txt`): esp-nn's Kconfig `CONFIG_NN_ANSI_C` was
  not used — it only swaps esp-nn's assembly for esp-nn's own C (`esp_nn_*_ansi`), still behind
  the component's `kernels/esp_nn/*.cc` glue. Instead the project drops those glue files and
  restores the upstream `kernels/{add,conv,depthwise_conv,fully_connected,mul,pooling,softmax}.cc`
  the component ships but removes, plus `-UESP_NN`. `xtensa-esp32s3-elf-nm`: **0** `esp_nn*`
  symbols (optimized `mnist_cnn`: 34). `sdkconfig` is untouched.

Static sizes (`size -A` -> `results/sizes/tflm_ref/<board>_<model>.size`, collected by
`bench/collect_static.py`):

| board | model | flash `tflm` | flash `tflm_ref` | Δ | static RAM `tflm` | static RAM `tflm_ref` | flash `mcugrad` | static RAM `mcugrad` |
|---|---|---|---|---|---|---|---|---|
| rp2040 | mnist_cnn | 961368 | 937504 | −23864 | 66536 | 66468 | 838112 | 23880 |
| rp2040 | cifar_mobilenet | 1456800 | 1420456 | −36344 | 112296 | 112228 | 1333456 | 31720 |
| esp32s3 | mnist_cnn | 1079351 | 1063747 | −15604 | 69924 | 69852 | 989967 | 29956 |
| esp32s3 | cifar_mobilenet | 1597003 | 1561955 | −35048 | 115708 | 115612 | 1473239 | 37796 |

The reference kernels are smaller than CMSIS-NN / ESP-NN; static RAM barely moves (it is the
tensor arena). Latency, accuracy, stack and arena_bytes are `PENDING DEVICE`.

On-device procedure — identical to the one below except for the flag, the build dir and the
`tflm_ref` log directory:

```
# --- RP2040 ------------------------------------------------------------------
export PATH="$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi/bin:$PATH"
M=mnist_cnn                                      # or cifar_mobilenet
cmake -S firmware/tflm/rp2040 -B firmware/tflm/rp2040/build-$M-ref \
      -DPICO_SDK_PATH=$HOME/pico-sdk -DPICO_TFLMICRO_PATH=$HOME/pico-tflmicro \
      -DMCUGRAD_TFLM_MODEL=$M -DTFLM_KERNELS=reference \
      -Dpicotool_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool
cmake --build firmware/tflm/rp2040/build-$M-ref --target mcugrad_tflm_bench -j
arm-none-eabi-nm firmware/tflm/rp2040/build-$M-ref/mcugrad_tflm_bench.elf | grep -c ' arm_'   # must be 0
mkdir -p results/sizes/tflm_ref results/logs/device/tflm_ref
arm-none-eabi-size -A firmware/tflm/rp2040/build-$M-ref/mcugrad_tflm_bench.elf \
      > results/sizes/tflm_ref/rp2040_$M.size
cp firmware/tflm/rp2040/build-$M-ref/mcugrad_tflm_bench.uf2 /Volumes/RPI-RP2/   # hold BOOTSEL
python3 -m serial.tools.miniterm /dev/tty.usbmodem* 115200 \
      | tee results/logs/device/tflm_ref/rp2040_$M.log
python3 bench/collect_static.py

# --- ESP32-S3 ----------------------------------------------------------------
. ~/esp/esp-idf/export.sh
cd firmware/tflm/esp32s3
M=mnist_cnn; B=build-$M-ref
idf.py -B $B -DSDKCONFIG=$B/sdkconfig -DMCUGRAD_TFLM_MODEL=$M -DTFLM_KERNELS=reference set-target esp32s3
idf.py -B $B -DSDKCONFIG=$B/sdkconfig -DMCUGRAD_TFLM_MODEL=$M -DTFLM_KERNELS=reference build
xtensa-esp32s3-elf-nm $B/mcugrad_tflm_bench.elf | grep -c esp_nn                 # must be 0
xtensa-esp32s3-elf-size -A $B/mcugrad_tflm_bench.elf > ../../../results/sizes/tflm_ref/esp32s3_$M.size
idf.py -B $B -p /dev/tty.usbmodem* flash
idf.py -B $B -p /dev/tty.usbmodem* monitor | tee ../../../results/logs/device/tflm_ref/esp32s3_$M.log
cd ../../.. && python3 bench/collect_static.py
```

The RP2040 configure step downloads the four kernel files from `raw.githubusercontent.com`
(hash-checked). A build dir configured without `-DTFLM_KERNELS` stays `optimized`; the flag is
cached, so use a separate `-ref` build dir rather than toggling one.

### Exact on-device procedure

```
# --- RP2040 ------------------------------------------------------------------
export PATH="$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi/bin:$PATH"
cmake -S firmware/tflm/rp2040 -B firmware/tflm/rp2040/build-mnist_cnn \
      -DPICO_SDK_PATH=$HOME/pico-sdk -DPICO_TFLMICRO_PATH=$HOME/pico-tflmicro \
      -DMCUGRAD_TFLM_MODEL=mnist_cnn \
      -Dpicotool_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool
cmake --build firmware/tflm/rp2040/build-mnist_cnn --target mcugrad_tflm_bench -j
mkdir -p results/sizes/tflm results/logs/device/tflm
arm-none-eabi-size -A firmware/tflm/rp2040/build-mnist_cnn/mcugrad_tflm_bench.elf \
      > results/sizes/tflm/rp2040_mnist_cnn.size
# hold BOOTSEL while plugging the Pico in, then
cp firmware/tflm/rp2040/build-mnist_cnn/mcugrad_tflm_bench.uf2 /Volumes/RPI-RP2/
#   (or: picotool load -f .../mcugrad_tflm_bench.uf2 && picotool reboot)
python3 -m serial.tools.miniterm /dev/tty.usbmodem* 115200 \
      | tee results/logs/device/tflm/rp2040_mnist_cnn.log     # Ctrl-] to quit
python3 bench/collect_static.py             # -> results/device.csv (both runtimes)

# optional second pass once the board has printed arena_bytes=<n>:
cmake -S firmware/tflm/rp2040 -B firmware/tflm/rp2040/build-mnist_cnn -DMCUGRAD_TFLM_ARENA_BYTES=<n>
cmake --build firmware/tflm/rp2040/build-mnist_cnn --target mcugrad_tflm_bench -j

# --- ESP32-S3 ----------------------------------------------------------------
. ~/esp/esp-idf/export.sh
cd firmware/tflm/esp32s3
M=mnist_cnn                                      # or cifar_mobilenet — both fit the 3 MB partition
idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_TFLM_MODEL=$M build
idf.py -B build-$M -p /dev/tty.usbmodem* flash
idf.py -B build-$M -p /dev/tty.usbmodem* monitor \
      | tee ../../../results/logs/device/tflm/esp32s3_$M.log
cd ../../.. && python3 bench/collect_static.py
```

The board prints ~2 s after boot and then idles; reset or re-plug to rerun. `parse_uart.py`
needs no flags for either runtime.

## Tests

```
python3 -m pytest -q
........................................................................ [ 23%]
........................................................................ [ 46%]
........................................................................ [ 70%]
........................................................................ [ 93%]
........ss..........                                                     [100%]
306 passed, 2 skipped in 33.56s
```
After the review pass below (4 new tests: the FC weight-buffer regression, the section-classifier
selftest, and the `results/device.csv`-vs-`results/sizes/` traceability case):
```
310 passed, 2 skipped in 72.88s
```
The current tree (both runtimes in one `results/device.csv`, plus the float32-scale tests):
```
python3 -m pytest -q
........................................................................ [ 22%]
........................................................................ [ 44%]
........................................................................ [ 66%]
........................................................................ [ 88%]
........................ss...........                                    [100%]
323 passed, 2 skipped in 88.03s (0:01:28)
```

The 2 skips are `tests/test_tflite_export.py::test_interpreter_runs`, which need
`ai-edge-litert` / `tflite-runtime`; neither is installed and neither may be (no TF in this
repo). Structure is therefore always verified by reflection instead, via
`bench.tflite_export.export.inspect`. New in M8:

- `test_structure_roundtrip` now also asserts the FC weight is transposed to `[N,K]` / axis 0,
  that a derived bias scale equals `in_scale * w_scale[c]`, and that every const buffer holds
  exactly `prod(shape) * itemsize` bytes. Its fixture was rewritten to mcugrad's `[K,N]` matmul
  convention, which is what hid bug 1.
- `test_real_mnist_cnn_structure` — the committed `firmware/tflm/models/mnist_cnn.tflite`: the
  exact 10-operator sequence, 22 tensors, input/output names/shapes/types, per-channel weight
  scale counts and axes, `int32` bias with scale `== in_scale * w_scale[c]`, pass-through quant
  across PAD/pool/transpose/reshape, buffer sizes, and the input/output scale+zero-point
  cross-checked against `firmware/generated/mnist_cnn/model.h`'s `MODEL_INPUT_*`/`MODEL_OUTPUT_*`.
- `test_real_cifar_mobilenet_structure` — depthwise weights are `[1,KH,KW,C]` with per-channel
  scales on axis 3, no stray `TRANSPOSE` in an already-NHWC model.
- `test_depthwise_weights_are_transposed_not_reshaped` — the regression test for bug 2, reading
  the raw const buffer back (`inspect(..., with_buffers=True)`) and asserting the byte order.
- `test_fc_weights_are_transposed_not_reshaped` (added in review) — the same check for bug 1.
  Without it the shape/axis assertions above passed with the weight bytes still in `[K,N]` order.

`ruff` was not installed on this machine when M8 ran. It is obtained via `uvx ruff` (0.16.8)
and `ruff check .` is clean over the whole repo.

## Reproduce

```
make m8-tflm          # export both models, rewrite results/device.csv (both runtimes), and
                      # (if TFLM_ROOT points at a tflite-micro checkout with microlite built)
                      # build and run the host TFLM benchmark, then bench/compare_tflm_host.py
```
Board projects are in `firmware/tflm/README.md`. The per-image comparison is
`bench/compare_tflm_host.py`, which `make m8-tflm` runs last and which fails the target if any
int8 logit element differs.

`make m8-tflm` now builds and runs every model in `M8_MODELS` (`mnist_cnn cifar_mobilenet`) and
writes each run to `results/logs/host/tflm_host_<model>.log`, so the two committed logs above are
regenerated rather than left as one-off captures. Re-running changes the `cycles_*` / `us_*`
lines — they are wall-clock on a shared laptop — but not `correct`, `accuracy` or `arena_bytes`.

## Review pass (post-M8)

Re-verified on this machine, from the committed artefacts:

* `python3 bench/collect_static.py` reproduces every committed static cell byte for byte from
  `results/sizes/**.size`; `python3 firmware/parse_uart.py results/logs/host/*.log` parses both
  TFLM logs with no flags, i.e. the `MCUGRAD_RESULT` contract really is shared with
  `firmware/common/bench_main.c`.
* Rebuilt and re-ran the host TFLM benchmark for both models
  (`TFLM_ROOT=… firmware/tflm/build_host.sh <model>`): `correct=982` / `arena_bytes=10368` for
  `mnist_cnn` and `correct=333` (of 400) / `arena_bytes=46800` for `cifar_mobilenet`, matching
  the tables.
* The two exporter-bug regression tests were checked by reintroducing each bug. The depthwise one
  failed as intended. **The FC one did not**: `test_structure_roundtrip` asserted only the
  transposed *shape* and quant axis, so restoring the `[K,N]` byte order silently passed. Added
  `test_fc_weights_are_transposed_not_reshaped`, which reads the weight buffer back and now fails
  on reintroduction, matching its depthwise counterpart.

Changes made during review, none of which moved a measured number (the regenerated
`mnist_cnn_model.h` was checked byte-identical to the committed one):

* `bench/export_tflite.py` — dropped the unused `quantize_input` import and the no-op `--n`;
  `n_images` now comes from `testset.h`; an unmapped `BuiltinOperator` raises a named error
  instead of a bare `KeyError`; `--calib` got help text.
* `bench/collect_tflm_static.py` — dropped the `cs.RESERVED |= {".stack1_dummy"}` monkeypatch
  (the section now lives in `bench/collect_static.py`, covered by its `--selftest`); `--help`
  text added.
* `firmware/tflm/build_host.sh` — added the missing `-pedantic` to the generated-C compiles
  (CLAUDE.md requires it; they were `-Wall -Wextra` only, and are clean with it); dropped a
  `DEFS` variable that duplicated the real compile flags and was only echoed.
* `Makefile` — `m8-tflm` added to `.PHONY`, loops over `M8_MODELS`, writes `results/logs/host/`.
* `firmware/tflm/README.md` — removed the stale `<model>_{model,testset}.{h,c}` listing and the
  sentence that compared `firmware/generated/<model>/testset.c` with itself.
* This file — corrected the `emit_testset` claim, the `--n 400` recovery instruction, the
  reference to a "comparison script below" that does not exist, and tightened the
  `cifar_mobilenet` 1-LSB finding so it no longer names a cause that has not been measured.
