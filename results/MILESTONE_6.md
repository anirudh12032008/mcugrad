# Milestone 6 — AOT C99 codegen, host bit-exact

Python 3.14.5, macOS, Apple clang `cc`, git 7ffe60f (+ uncommitted M6 work).

When M6 ran, `arm-none-eabi-gcc` and `xtensa-esp32s3-elf-gcc` were not installed, so every
device cell was `PENDING DEVICE`. Both toolchains (and ESP-IDF v5.5.5) have since been
installed: the *static* device cells are now real, measured from linked ELFs — see
`results/MILESTONE_7.md`, `results/notes/esp32s3_build.md` and `results/device.csv`. What
still needs a board attached (latency, on-device accuracy, stack, clock) remains
`PENDING DEVICE`; no board is attached to this machine.

## Scope delivered
- `bench/bench_codegen.py` (stdlib + `mcugrad.data`): loads `results/weights/mnist-sgd-s0.mcg`
  into `models.mnist_cnn`, `trace -> passes.optimize -> collect_ranges(512 train imgs)
  -> quantize(per_channel=True) -> codegen.emit + emit_testset(1000 MNIST test imgs)`, writes
  `firmware/generated/mnist_cnn/{model.h,model.c,testset.h,testset.c}`, builds `model.c` with
  `cc -O2 -std=c99 -Wall -Wextra -pedantic -Werror` and compares every image byte-for-byte
  against the Python simulator `mcugrad.quant.sim.run_int8` (pure-Python `int8ops`).
- Same pipeline on `models.cifar_mobilenet` with **random-init weights** (64 calib imgs, 200 test
  imgs) into `firmware/generated/cifar_mobilenet_randinit/`, so the depthwise-conv and avgpool
  kernels are covered by a real traced graph. It is labelled `randinit` everywhere; its accuracy
  is chance and is not a result. `cifar_mobilenet` has no residual `add`, so the `add` kernel is
  covered only by the hand-built graphs in `tests/test_codegen.py`.
- Added once the CIFAR-10 checkpoint existed: the same pipeline on the **trained**
  `models.cifar_mobilenet` (`results/weights/cifar10-sgd-s0.mcg`, 512 calib imgs, 1000 verified
  images, **400** of them emitted into `testset.c`) into `firmware/generated/cifar_mobilenet/`
  -- see the section below for its numbers.
- `--n` (host verification) and `--emit-n` (images baked into `testset.c`, i.e. flash) are
  separate flags, because 1000 CIFAR images do not fit either board -- see
  "Flash: the CIFAR test set is 400 images" below.
- `results/host_bitexact.csv` (schema in `results/schema.md`), `make m6-codegen`.

## Host numbers (real, this machine)

`python3 bench/bench_codegen.py` (44 min wall for all three models on the latest run, dominated
by the pure-Python fp32 calibration interpreter and int8 simulator; `n` is images verified
against the simulator, `testset_n` images emitted into `testset.c`):

```
model=mnist_cnn n=1000 testset_n=1000 mismatches=0 int8_acc=0.982 arena=7840 lower_bound=7840 model_c_bytes=51981 weight_bytes=9200 n_ops=7
model=cifar_mobilenet_randinit n=200 testset_n=200 mismatches=0 int8_acc=0.095 arena=20480 lower_bound=20480 model_c_bytes=213403 weight_bytes=40232 n_ops=15
model=cifar_mobilenet n=1000 testset_n=400 mismatches=0 int8_acc=0.829 arena=20480 lower_bound=20480 model_c_bytes=206567 weight_bytes=40232 n_ops=15
```

`results/host_bitexact.csv` (`n_images` is the verified count, not the emitted one):
```
model,n_images,mismatches
mnist_cnn,1000,0
cifar_mobilenet_randinit,200,0
cifar_mobilenet,1000,0
```

| model | ops emitted | arena (planner peak) | planner lower bound | int8 weights+bias | model.c | int8 acc (host, n) |
|---|---|---|---|---|---|---|
| mnist_cnn (trained, int8 per-channel) | 7 (`transpose, conv, maxpool, conv, maxpool, transpose, fc`; flatten aliased) | 7840 B | 7840 B (optimal) | 9200 B | 51,983 B | 0.9820 (1000) |
| cifar_mobilenet_randinit | 15 | 20480 B | 20480 B (optimal) | 40232 B | 213,405 B | chance (200) |

The mnist_cnn fp32 checkpoint reports val_acc 0.9870 on the full 10k test set (M2); int8 on
the first 1000 test images is 0.9820. The two are not directly comparable (different subsets);
the apples-to-apples fp32-vs-int8 drop is M5's job (`results/quant.csv`).

Arena peak equals the liveness lower bound for both graphs, matching `results/planner.csv`
(M4's hand-derived buffer lists gave the same 7840 / 20480), now computed from the real IR.

### Firmware harness, host build (`firmware/README.md` "Host sanity check", generated model instead of the stub)

```
cd firmware/common
cc -std=c99 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=199309L -DBENCH_BOARD='"host"' \
   -I. -I../generated/mnist_cnn host_main.c bench_main.c \
   ../generated/mnist_cnn/model.c ../generated/mnist_cnn/testset.c -o $TMPDIR/bench_mnist
$TMPDIR/bench_mnist | tee host_mnist_cnn.log
python3 ../parse_uart.py host_mnist_cnn.log
```
Compiles warning-free. Output (last lines) and parsed row:
(full log: `results/logs/host/mcugrad_host_mnist_cnn.log`)
```
MCUGRAD_RESULT runs=5
MCUGRAD_RESULT n_images=1000
MCUGRAD_RESULT correct=982
MCUGRAD_RESULT accuracy=0.9820
MCUGRAD_RESULT cycles_run_medians=1935,1933,1941,1935,1942
MCUGRAD_RESULT cycles_median=1935
MCUGRAD_RESULT us_run_medians=1935,1932,1941,1934,1942
MCUGRAD_RESULT us_median=1935
MCUGRAD_RESULT arena_bytes=7840
MCUGRAD_RESULT stack_high_water_bytes=3996
MCUGRAD_RESULT static_ram_bytes=0
MCUGRAD_RESULT flash_bytes=SEE_IDF_SIZE
MCUGRAD_DONE

board,model,quant,n,acc,cycles_median,us_median,arena,static_ram,flash,stack
host,mnist_cnn,int8_pc,1000,0.9820,1935,1935,7840,0,SEE_IDF_SIZE,3996
```
The harness accuracy (982/1000) equals the simulator's, as it must given 0 mismatches.
`cycles_median`/`us_median` on the host are wall-clock microseconds of a laptop and are **not**
device latency; `static_ram`/`flash`/`stack` are the host stubs' placeholders. The reported
median is the median over `BENCH_RUNS` (5) passes of each pass's per-image median.

### No libc / libm dependence (`firmware/generated/mnist_cnn/model.c`)

```
cc -std=c99 -Wall -Wextra -pedantic -Werror -c model.c            # clean
cc -std=c99 -Os -ffreestanding -nostdlib -c model.c -o model_fs.o # clean
nm -u model_fs.o                                                  # (empty) on this host -- see below
nm -g model_fs.o                                                  # T _model_run  (the only export)
size model_fs.o    # __TEXT 10912  __DATA 7840 (= the arena)   dec 18752   (host arm64 code size, not the MCU's)
```
Only `<stdint.h>` and `<stddef.h>` (freestanding headers) are included. `grep` for
`float|double|malloc|free|memcpy|memset|sqrt|exp(` in model.c hits only three comment lines.

**`nm -u` being empty is a property of this host, not of the generated C**, and the earlier
"0 undefined symbols" claim does not survive cross-compilation. `results/MILESTONE_7.md`
re-runs the same proof with `arm-none-eabi-gcc` and `xtensa-esp32s3-elf-gcc`: the honest
statement is **no libc/libm symbols; libgcc integer helpers on ARM/Xtensa**
(`__aeabi_lmul`, `__aeabi_llsl`, `__aeabi_idiv` on Cortex-M0+, `__ashldi3` on Xtensa -- the
64-bit multiply/shift in `mg_mul_hi32` and the integer divides in the shape arithmetic).
arm64/x86-64 do those in hardware, which is why the host link needs nothing.

## cifar_mobilenet (trained) — added after the CIFAR-10 checkpoint landed

`results/weights/cifar10-sgd-s0.mcg` (models.cifar_mobilenet, NHWC, 40 epochs, 83.34% fp32 val
on the full 10k test set, run id `cifar10-sgd-s0`, trained at 7ffe60f). Same pipeline and the
same `--n 1000 --calib 512` defaults as `mnist_cnn`: calibration on the first 512 CIFAR-10
*train* images, verification on the first 1000 *test* images, `quantize(per_channel=True)`,
emitted into `firmware/generated/cifar_mobilenet/` -- with `--emit-n 400`, so `testset.c`
carries the first 400 of those 1000 images (next section). The random-init build is untouched
and still labelled `cifar_mobilenet_randinit`.

```
make m6-codegen            # = python3 bench/bench_codegen.py
```
One run emits all three models; 44 min wall on the latest run (the machine was shared with the
M7/M8 builds, so treat that as an upper bound). Output is the block under "Host numbers" above.

| model | ops emitted | arena (planner peak) | planner lower bound | int8 weights+bias | model.c | int8 acc (host, n) |
|---|---|---|---|---|---|---|
| cifar_mobilenet (trained, int8 per-channel) | 15 (13x `conv2d_fused` + `avgpool2d` + `fc`; `flatten` aliased) | 20480 B | 20480 B (optimal) | 40232 B | 206,569 B | 0.8290 (1000) |

**0 mismatches in 1000 images**: every one of the 1000 int8 logit vectors from the generated C
is byte-identical to `mcugrad.quant.sim.run_int8`. fp32 val_acc is 0.8334 on the full 10k test
set; int8 on the first 1000 test images is 0.8290 — different subsets, so the apples-to-apples
fp32-vs-int8 drop is M5's job (`results/quant.csv`). Arena again equals the liveness lower
bound, and the trained net plans to the same 20480 B as the random-init one (same shapes).

### Firmware harness, host build

Same commands as the mnist_cnn block above, with the model directory swapped:

```
cd firmware/common
cc -std=c99 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=199309L -DBENCH_BOARD='"host"' \
   -I. -I../generated/cifar_mobilenet host_main.c bench_main.c \
   ../generated/cifar_mobilenet/model.c ../generated/cifar_mobilenet/testset.c -o $TMPDIR/bench_cifar
$TMPDIR/bench_cifar | tee ../../results/logs/host/mcugrad_host_cifar_mobilenet.log
python3 ../parse_uart.py ../../results/logs/host/mcugrad_host_cifar_mobilenet.log
```
Compiles warning-free. The harness runs the **flash** test set, which is 400 images here, not
the 1000 the bit-exact check verifies. Output (last lines) and parsed row:
```
MCUGRAD_RESULT runs=5
MCUGRAD_RESULT n_images=400
MCUGRAD_RESULT correct=333
MCUGRAD_RESULT accuracy=0.8325
MCUGRAD_RESULT cycles_run_medians=11075,11074,10990,11071,11118
MCUGRAD_RESULT cycles_median=11074
MCUGRAD_RESULT us_run_medians=11075,11074,10990,11071,11118
MCUGRAD_RESULT us_median=11074
MCUGRAD_RESULT arena_bytes=20480
MCUGRAD_RESULT stack_high_water_bytes=3996
MCUGRAD_RESULT static_ram_bytes=0
MCUGRAD_RESULT flash_bytes=SEE_IDF_SIZE
MCUGRAD_DONE

board,model,quant,n,acc,cycles_median,us_median,arena,static_ram,flash,stack
host,cifar_mobilenet,int8_pc,400,0.8325,11074,11074,20480,0,SEE_IDF_SIZE,3996
```
333/400 on the emitted subset; 829/1000 on the full verified set, which equals the simulator's
accuracy as it must given 0 mismatches. `cycles_median` / `us_median` are host wall-clock
microseconds of a loaded laptop, **not** device latency.

### No libc / libm dependence (`firmware/generated/cifar_mobilenet/model.c`)

```
cc -std=c99 -Wall -Wextra -pedantic -Werror -c model.c            # clean
cc -std=c99 -Os -ffreestanding -nostdlib -c model.c -o model_fs.o # clean
nm -u model_fs.o                                                  # (empty) on this host -- see the mnist_cnn note above
nm -g model_fs.o                                                  # T _model_run  (the only export)
size model_fs.o    # __TEXT 49008  __DATA 20480 (= the arena)   dec 69488   (host arm64 code size, not the MCU's)
```
`grep -E 'float|double|malloc|free|memcpy|memset|sqrt|exp\('` hits three comment lines only,
same as mnist_cnn.

### Re-run after the float32-scale fix

While this was being measured, `mcugrad.quant.quantize` gained `_f32()` — quantization scales
are now rounded to float32 before the Q31 requant multiplier is derived, so that the emitted C
matches what TFLM re-derives from a `.tflite` (`results/notes/tflm_mismatch.md`). Everything
above was re-measured afterwards with `python3 bench/bench_codegen.py`:

* every emitted constant block changed slightly (`model.h` scales; 6 changed lines in
  `mnist_cnn/model.c`, 102 in `cifar_mobilenet_randinit/model.c`), so `firmware/generated/` is
  regenerated for **all three** models, not just the new one;
* **no measured number moved**: mismatches 0/0/0, int8 acc 0.982 / 0.095 / 0.829, arena
  7840 / 20480 / 20480, weight bytes 9200 / 40232 / 40232, all identical to the pre-fix run;
* it is what makes `cifar_mobilenet`'s TFLM cross-check bit-exact — see
  `results/MILESTONE_8.md`, "Root cause of the former 13/10000 mismatch".

`cycles_median` varies between harness runs purely because the host is differently loaded; it
is not a latency measurement either way.

### Flash: the CIFAR test set is 400 images

`testset.c` at 1000 images was 15.6 MB of source holding 1000*3072 + 1000 = **3,073,000 bytes**
of `const` test data. That fits **neither** board:

* RP2040 (2 MB flash): `ld: region 'FLASH' overflowed by 1071796 bytes` (`results/MILESTONE_7.md`);
* ESP32-S3 (`CONFIG_PARTITION_TABLE_SINGLE_APP_LARGE`, app partition 0x177000 = 1,536,000 B):
  `Error: app partition is too small for binary mcugrad_bench.bin size 0x329510` (3,314,960 B)
  (`results/notes/esp32s3_build.md`).

The emitted set is therefore **400 images** (`--emit-n 400`, the default): 400*3072 + 400 =
**1,229,200 bytes** of `const`, `testset.c` 6,265,024 B of source. Both boards now link and
both images fit — RP2040 `flash_bytes` 1,325,640 of 2 MB, ESP32-S3 1,471,427 of 1,536,000
(`results/device.csv`, `results/sizes/{rp2040,esp32s3}_cifar_mobilenet.size`). 400 was the
largest round figure that fits the tighter of the two (the ESP32-S3 partition), and the
decision is the lead's, recorded here. Verification is unaffected: `--n 1000` images still go
through the host bit-exact check, only 400 of them are baked into flash.

`testset.c` for MNIST is 4.9 MB of source but only 1000*784 + 1000 = 785,000 bytes of `const`
data; it has always fitted, and `mnist_cnn` stays at 1000 images.

## Fusion-off variants (M9 ablation)

`bench/bench_codegen.py --fusion off` (included in the default `--fusion both`) emits the same
two trained checkpoints with `ir.passes.fuse` removed, into
`firmware/generated/{mnist_cnn,cifar_mobilenet}_nofuse/`. The fusion-off graph keeps bare
`conv2d`/`matmul` nodes plus `bias_add` and `relu`; `mcugrad.quant.quantize` gives the bare
conv/matmul a zero int32 bias (same kernels, `act_min/act_max = -128/127`) and turns every
`bias_add`/`relu` into one new int8 op, `affine`
(`y = clamp(requant(x - x_zp, mult_c, shift_c) + bias_c + y_zp, act_min, act_max)`, per channel
on the last axis, kernel `mg_affine_s8`). `mcugrad/quant/QUANT.md` has the scheme.

Same weights, same 512 calibration images, same 1000 test images as the fused builds, so the
only variable is the pass:

```
model=mnist_cnn fusion=on n=1000 testset_n=1000 mismatches=0 int8_acc=0.982 arena=7840 lower_bound=7840 model_c_bytes=52425 weight_bytes=9200 n_ops=7
model=cifar_mobilenet fusion=on n=1000 testset_n=400 mismatches=0 int8_acc=0.829 arena=20480 lower_bound=20480 model_c_bytes=207011 weight_bytes=40232 n_ops=15
model=mnist_cnn_nofuse fusion=off n=1000 testset_n=1000 mismatches=0 int8_acc=0.981 arena=12544 lower_bound=12544 model_c_bytes=55629 weight_bytes=9432 n_ops=12
model=cifar_mobilenet_nofuse fusion=off n=1000 testset_n=400 mismatches=0 int8_acc=0.827 arena=32768 lower_bound=32768 model_c_bytes=245038 weight_bytes=46672 n_ops=42
fusion delta cifar_mobilenet: on=0.8290 off=0.8270 (-0.0020)
fusion delta mnist_cnn: on=0.9820 off=0.9810 (-0.0010)
```

| model | fusion | ops emitted | arena | = lower bound | consts (weights+bias) | model.c | int8 acc (1000 imgs) | mismatches |
|---|---|---|---|---|---|---|---|---|
| mnist_cnn | on | 7 | 7840 B | yes | 9200 B | 52,425 B | 0.9820 | 0 |
| mnist_cnn | off | 12 | 12544 B | yes | 9432 B | 55,629 B | 0.9810 | 0 |
| cifar_mobilenet | on | 15 | 20480 B | yes | 40232 B | 207,011 B | 0.8290 | 0 |
| cifar_mobilenet | off | 42 | 32768 B | yes | 46672 B | 245,038 B | 0.8270 | 0 |

**0 mismatches on both fusion-off models too**: all 1000 int8 logit vectors from each emitted
`model.c` are byte-identical to `mcugrad.quant.sim.run_int8`, so `results/host_bitexact.csv` now
carries five rows, all 0. The fusion-off arena again equals the liveness lower bound.

**Accuracy is not free.** Unfused, each node requantizes to its own calibrated output scale, so a
`conv -> bias_add -> relu` chain rounds to int8 three times where the fused node rounds once.
On identical images that costs **-0.10 pp** on `mnist_cnn` (982 -> 981 / 1000) and **-0.20 pp**
on `cifar_mobilenet` (829 -> 827 / 1000). Both are within a couple of images of each other and
neither is a reason to fuse on its own -- the memory and flash numbers are
(`results/ABLATIONS.md`) -- but the arithmetic cost is real and is reported rather than hidden.

Per-row numbers are in `results/codegen.csv` (new; schema in `results/schema.md`), the
side-by-side table in `results/ABLATIONS.md`, and the per-board static sizes in
`results/MILESTONE_7.md`.

### The three fused models were re-emitted and are unchanged

`mg_int8.h` gained the `mg_affine_s8` prototype and its paragraph of rounding documentation, and
`codegen.emit` pastes that header (minus prototypes) into every `model.c`. So re-running
`bench/bench_codegen.py` rewrote all three existing models' `model.c` with **+6 comment lines and
nothing else** (+444 B of source each):

```
$ git diff --stat firmware/generated/
 firmware/generated/cifar_mobilenet/model.c          | 6 ++++++
 firmware/generated/cifar_mobilenet_randinit/model.c | 6 ++++++
 firmware/generated/mnist_cnn/model.c                | 6 ++++++
```
`model.h`, `testset.h` and `testset.c` are byte-identical for all three, and so is the compiled
object: `cc -O2 -std=c99 -Wall -Wextra -pedantic -Werror -c model.c` on the committed and the
regenerated source gives the **same SHA-256** for each of the three models. `emit` only inlines
the kernel *definitions* a model actually calls, so no fused model gained a byte of
`mg_affine_s8` code, and every measured number is unmoved: mismatches 0/0/0, int8 acc
0.982 / 0.095 / 0.829, arena 7840 / 20480 / 20480, weight bytes 9200 / 40232 / 40232, and the
committed `results/sizes/{rp2040,esp32s3}_*.size` files still describe these ELFs.

## Device (PENDING DEVICE)

Superseded by `results/device.csv` and `results/MILESTONE_7.md`: `flash_bytes` and
`static_ram_bytes` for every board/model are now **real**, measured from linked ELFs
(`results/sizes/`). Everything that needs a board attached — `n`, `acc`, `cycles_median`,
`us_median`, `stack_bytes`, `clock_hz` — is still `PENDING DEVICE`.

Exact commands (toolchains per `firmware/README.md`):
```
# RP2040
cd firmware/rp2040
cmake -B build -DMCUGRAD_MODEL_DIR=$PWD/../generated/mnist_cnn -DPICO_SDK_PATH=$HOME/pico-sdk
cmake --build build -j
cp build/mcugrad_bench.uf2 /Volumes/RPI-RP2/          # hold BOOTSEL while plugging in
python3 -m serial.tools.miniterm /dev/tty.usbmodem* 115200 | tee rp2040_mnist_cnn.log
python3 ../parse_uart.py rp2040_mnist_cnn.log         # -> row for results/device.csv

# ESP32-S3
. ~/esp/esp-idf/export.sh
cd firmware/esp32s3
idf.py set-target esp32s3
idf.py -DMCUGRAD_MODEL_DIR=$PWD/../generated/mnist_cnn build
idf.py -p /dev/tty.usbmodem* flash
idf.py -p /dev/tty.usbmodem* monitor | tee esp32s3_mnist_cnn.log
idf.py size                                           # flash_bytes if the log says SEE_IDF_SIZE
python3 ../parse_uart.py esp32s3_mnist_cnn.log

# cross-compile-only proof (no board), same flags the firmware uses:
arm-none-eabi-gcc -mcpu=cortex-m0plus -mthumb -std=c99 -Wall -Wextra -pedantic -Werror -Os -ffreestanding -nostdlib -c firmware/generated/mnist_cnn/model.c && arm-none-eabi-nm -u model.o
xtensa-esp32s3-elf-gcc -std=c99 -Wall -Wextra -pedantic -Werror -Os -ffreestanding -nostdlib -c firmware/generated/mnist_cnn/model.c && xtensa-esp32s3-elf-nm -u model.o
```
Both cross-builds were since run for real: `results/MILESTONE_7.md` (RP2040 + ESP32-S3 static
sizes for all three models, both runtimes) and `results/notes/esp32s3_build.md`.

## Tests

```
python3 -m pytest -q tests/test_codegen.py
....                                                                     [100%]
4 passed in 12.93s
```
(`ruff` is now run through `uvx ruff check .` and the tree is clean; see MILESTONE_7/8.)

## Reproduce
```
make m6-codegen            # = python3 bench/bench_codegen.py  (~45 min for all three models;
                           # rewrites firmware/generated/ and results/host_bitexact.csv)
```
`--emit-n <k>` changes how many CIFAR images land in flash (default 400); `--n <k>` changes how
many are verified against the simulator (default 1000). Changing `--emit-n` means re-running
`python3 bench/export_tflite.py` too, so the TFLM baseline stays paired with the same test set.
