# Milestone 6: AOT C99 codegen, host bit-exact

Python 3.14.5, macOS, Apple clang `cc`, git 7ffe60f (+ uncommitted M6 work).

When M6 ran, `arm-none-eabi-gcc` and `xtensa-esp32s3-elf-gcc` were not installed, so every
device cell was `PENDING DEVICE`. Both toolchains (and ESP-IDF v5.5.5) have since been
installed: the *static* device cells are now real, measured from linked ELFs; see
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

## cifar_mobilenet (trained): added after the CIFAR-10 checkpoint landed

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
set; int8 on the first 1000 test images is 0.8290. These are different subsets, so the apples-to-apples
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

While this was being measured, `mcugrad.quant.quantize` gained `_f32()`: quantization scales
are now rounded to float32 before the Q31 requant multiplier is derived, so that the emitted C
matches what TFLM re-derives from a `.tflite` (`results/notes/tflm_mismatch.md`). Everything
above was re-measured afterwards with `python3 bench/bench_codegen.py`:

* every emitted constant block changed slightly (`model.h` scales; 6 changed lines in
  `mnist_cnn/model.c`, 102 in `cifar_mobilenet_randinit/model.c`), so `firmware/generated/` is
  regenerated for **all three** models, not just the new one;
* **no measured number moved**: mismatches 0/0/0, int8 acc 0.982 / 0.095 / 0.829, arena
  7840 / 20480 / 20480, weight bytes 9200 / 40232 / 40232, all identical to the pre-fix run;
* it is what makes `cifar_mobilenet`'s TFLM cross-check bit-exact; see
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
both images fit: RP2040 `flash_bytes` 1,333,456 of 2 MB, ESP32-S3 1,473,239 of 1,536,000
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

## Kernel optimisation

The int8 kernels in `mcugrad/codegen/kernels/mg_int8.{h,c}` were reference loops. They were
rewritten for speed **without changing a single output bit**: same int32 accumulator value, same
SRDHM/RDBPOT double-rounding requant (`mg_requant` untouched), same clamps. Base: git c7c66f7,
Apple clang 21 on an Apple-silicon laptop that other jobs were sharing (load average 7-13 during
the latency runs below; before/after runs were interleaved to cancel drift).

**Host speedups say nothing reliable about Cortex-M0+ or Xtensa latency.** The laptop has wide
out-of-order cores, caches, and a vectoriser; the RP2040 has none of those, and its weights are
read through a 16 KB XIP cache. The on-device latency cells stay `PENDING DEVICE`. The `-Os`
column (no vectorisation, scalar loops like an MCU build) is the least unrepresentative host
proxy, and it is still only a proxy.
The target-ISA evidence is section 6: retired-instruction counts of the real cross-compiled
firmware under QEMU, before and after.

### 1. Profile first (before the change)

`python3 bench/profile_ops.py firmware/generated/<model> $TMPDIR/prof_<model> -O2 5`: an
instrumented copy of `model.c` with a `clock_gettime` pair around every `op_*` call in
`model_run`, all `testset.c` images x 5 runs, mean us per image per op. Raw output:
`results/logs/host/kernel_opt/profile_final_{before,after}_{-O2,-Os}.txt`.

`cifar_mobilenet`, `-O2`, before (total 1284 us/image):

| op | shape | us | share |
|---|---|---|---|
| conv 3x3 | 32x32x3 -> 16 | 674.0 | 52.5% |
| dw 3x3 s2 | 32x32x16 | 110.8 | 8.6% |
| 6x conv 1x1 | 16x16x16->32 ... 4x4x128->128 | 293.6 | 22.9% |
| 3x dw 3x3 s1 | 16x16x32, 8x8x64, 4x4x128 | 125.2 | 9.7% |
| 2x dw 3x3 s2 | 16x16x32, 8x8x64 | 80.2 | 6.2% |
| avgpool + fc | | 0.45 | 0.0% |

`mnist_cnn`, `-O2`, before (214 us/image): conv 3x3 14x14x8->16 **63.2%**, conv 3x3 28x28x1->8
**35.8%**, everything else (2 transposes, 2 maxpools, fc) 1.0%. In the `_nofuse` variants the
`affine` (unfused bias_add / relu) ops are a further 14% (`mnist_cnn_nofuse`) and 18%
(`cifar_mobilenet_nofuse`) of the time, on top of the same convs.

So: conv is >99% of the fused models. The single worst op, cifar's first conv, has only 3 input
channels, so the old kernel spent its time on per-tap bounds checks and index arithmetic around a
3-iteration channel loop; the depthwise convs had the same overhead around a 1-iteration loop.

### 2. What changed, per kernel

| kernel | change |
|---|---|
| all conv / fc | **zero-point fold at codegen time**: `b_<i>[o] = bias[o] - x_zp * sum_k w[o][k]` (`int8ops.fold_bias`), so inner loops are `acc += x*w`. Exact integer identity; padded taps, which the reference skips, add back exactly `x_zp * w`. `fold_bias` refuses any layer where `\|b\| + K*128*128` could leave int32, which bounds every partial sum. The IR is unchanged (bias const, TFLite export, sim all as before). |
| `mg_conv2d_nhwc_s8` (general) | in-bounds tap range computed once per output pixel, no per-tap checks; for `groups == 1` an interior pixel is `KH` contiguous row dot products of length `KW*C` (the NHWC input row and the OHWI weight row are both contiguous), two output channels per pass (`mg_dot2_s8`); border pixels / grouped convs one channel at a time with the padded-tap correction; no per-output `o / OG` division for `groups == 1`. |
| `mg_conv1x1_nhwc_s8` (new) | `groups == 1`, 1x1, no pad, any stride: one dot over C per (pixel, 2 output channels); no `x_zp`, no bounds logic. |
| `mg_dwconv2d_nhwc_s8` (new) | depthwise multiplier 1: channel-outer, so weights, bias, mult and shift load once per channel; interior pixels unchecked, 3x3 fully unrolled with the 9 weights in locals; border pixels per tap with `x_zp * w` for padding. |
| `mg_fc_s8` | folded bias, one `mg_dot_s8`; `x_zp` argument dropped. |
| output stage | `restrict` on every rewritten kernel's `y` (an `int8_t` store may otherwise alias the int32 bias/mult/shift arrays and force reloads); shared `mg_out_s8` = requant + y_zp + clamp. |
| `mg_affine_s8`, pools, add, softmax, pad, transpose | unchanged. A channel-outer `mg_affine_s8` was tried; one `-O2` profile on the loaded host had it ~3x **slower** (18 -> 56 us on `mnist_cnn_nofuse`'s first affine), so it was reverted. |

Kernel choice is one rule (`int8ops.conv_kernel`) used by both `codegen.emit` and
`int8ops.load_c()`, so `sim.run_int8(..., ops=load_c())` exercises exactly the C that a model
runs. The Python mirror keeps the unfolded reference formula on purpose: it is the spec the
folded C is proven equal to. Plain C99 loops, no SIMD, no intrinsics, no attributes.

### 3. Nothing moved

* `tests/test_int8_kernels.py`: every C conv path against the unfolded Python reference on random
  inputs and 16 edge-case shapes x 3 input zero points (-128, 0, 127): padding on every border,
  3x3 on 1x1 and 3x3 inputs, pad >= kernel (windows entirely in padding), stride 2 and 3, SH != SW,
  PH != PW, odd H/W, C = 1/3/5/7/13, odd O (the two-channel loop's tail), batch 2, grouped
  non-depthwise, 1x1 with stride, depthwise 5x3; the general kernel is also forced onto every
  1x1 and depthwise shape. `test_fold_bias_is_the_exact_zero_point_identity` checks the identity
  on 200 random rows and that the overflow guard fires.
* `python3 bench/bench_codegen.py` (all five models, `--fusion both`), regenerated in the worktree:
  ```
  model=mnist_cnn fusion=on n=1000 testset_n=1000 mismatches=0 int8_acc=0.982 arena=7840 lower_bound=7840 model_c_bytes=56048 weight_bytes=9200 n_ops=7
  model=cifar_mobilenet_randinit fusion=on n=200 testset_n=200 mismatches=0 int8_acc=0.095 arena=20480 lower_bound=20480 model_c_bytes=225524 weight_bytes=40232 n_ops=15
  model=cifar_mobilenet fusion=on n=1000 testset_n=400 mismatches=0 int8_acc=0.829 arena=20480 lower_bound=20480 model_c_bytes=215886 weight_bytes=40232 n_ops=15
  model=mnist_cnn_nofuse fusion=off n=1000 testset_n=1000 mismatches=0 int8_acc=0.981 arena=12544 lower_bound=12544 model_c_bytes=59381 weight_bytes=9432 n_ops=12
  model=cifar_mobilenet_nofuse fusion=off n=1000 testset_n=400 mismatches=0 int8_acc=0.827 arena=32768 lower_bound=32768 model_c_bytes=256641 weight_bytes=46672 n_ops=42
  ```
  `results/host_bitexact.csv` is byte-identical to before (five rows, mismatches 0). In
  `results/codegen.csv` only `model_c_bytes` changed; `int8_acc`, `mismatches`, `arena`,
  `weight_bytes`, `n_ops` are identical. In `firmware/generated/` only the five `model.c` files
  changed (kernel code and the folded `b_<i>` values); `model.h`, `testset.[ch]` are
  byte-identical, and the `w_`/`mult_`/`shift_` arrays are identical.
* TFLM cross-check, `TFLM_ROOT=$TMPDIR/tflite-micro python3 bench/compare_tflm_host.py mnist_cnn cifar_mobilenet`:
  ```
  model=mnist_cnn n=1000 argmax_agree=1000/1000 identical_images=1000/1000 differing_elements=0/10000 max_abs_diff=0 mcugrad_correct=982 tflm_correct=982
  model=cifar_mobilenet n=400 argmax_agree=400/400 identical_images=400/400 differing_elements=0/4000 max_abs_diff=0 mcugrad_correct=333 tflm_correct=333
  ```
* `bench/bench_scale_rounding.py` (which runs the simulator on the C kernels via
  `int8ops.load_c()`) re-run for `--weights results/weights/{mnist-sgd-s0,cifar10-sgd-s0}.mcg
  --randinit mnist_cnn:0 cifar_mobilenet:0 cifar_resnet_tiny:0 --fusion both`: all 10 re-measured
  rows of `results/scale_rounding.csv` came out identical (the merge only reordered them; the file
  was restored to the committed order).

### 4. Host latency, before vs after

`firmware/README.md` "Host sanity check" harness with the generated model (`host_main.c` +
`bench_main.c`, `BENCH_RUNS=5`, the whole `testset.c` each run; `us_median` = median over the 5
runs of each run's per-image median), exactly the MILESTONE_6 command above plus the `-O` flag
shown. Each cell is the median of 3 interleaved harness runs (before, after, before, ...); raw:
`results/logs/host/kernel_opt/latency_interleaved.txt`. `-O0` is the flag-less documented command.

| model | `-O0` us before -> after | `-O2` us before -> after | `-Os` us before -> after |
|---|---|---|---|
| mnist_cnn | 1925 -> 1287 (1.50x) | 219 -> 116 (1.89x) | 380 -> 251 (1.51x) |
| mnist_cnn_nofuse | 2386 -> 1765 (1.35x) | 253 -> 153 (1.65x) | 473 -> 344 (1.38x) |
| cifar_mobilenet | 10969 -> 7657 (1.43x) | 1232 -> 519 (2.37x) | 2385 -> 1347 (1.77x) |
| cifar_mobilenet_nofuse | 14186 -> 10949 (1.30x) | 1527 -> 777 (1.97x) | 3121 -> 2098 (1.49x) |
| cifar_mobilenet_randinit | 11080 -> 7617 (1.45x) | 1230 -> 503 (2.45x) | 2191 -> 1317 (1.66x) |

Harness accuracy is unchanged in every cell (0.9820 / 0.9810 / 0.8325 / 0.8300 / 0.0950 on the
flash test sets).

Per-op, `cifar_mobilenet` (us/image, profile totals are not the harness median):

| op | `-O2` before -> after | `-Os` before -> after |
|---|---|---|
| conv 3x3 32x32x3->16 | 674.0 -> 155.1 | 602.9 -> 334.2 |
| dw 3x3 s2 32x32x16 | 110.8 -> 37.7 | 97.1 -> 44.4 |
| 6x conv 1x1 (sum) | 293.6 -> 183.2 | 1175.0 -> 730.1 |
| 3x dw 3x3 s1 (sum) | 125.2 -> 136.8 | 325.9 -> 190.3 |
| 2x dw 3x3 s2 16x16, 8x8 (sum) | 80.2 -> 29.8 | 69.1 -> 40.7 |

Not everything got faster on the host at `-O2`: the stride-1 depthwise convs are ~9% **slower**
(125 -> 137 us) and `mnist_cnn`'s C=1 first conv is ~7% slower (77 -> 82 us). The old
pixel-outer loop let clang vectorise across channels there; the new channel-outer depthwise loop
and the 3-long row dots do not vectorise. At `-Os`, where nothing is vectorised, both are faster
(dw s1 326 -> 190 us; mnist conv1 120 -> 71 us). They were kept because a Cortex-M0+ has no
vector unit, but that is a judgment, not a measurement: only a board can settle it.

### 5. Code size and the compile-only proof

`model.c` characters (`results/codegen.csv`) and cross-compiled sizes, compile-only, with
`arm-none-eabi-gcc` 15.3.1 (`-mcpu=cortex-m0plus -mthumb`) and `xtensa-esp32s3-elf-gcc` 16.1.0,
both `-std=c99 -Wall -Wextra -pedantic -Werror -Os -ffreestanding -nostdlib -c model.c`
(clean for all five, before and after). `text` is Berkeley `size` (code + `.rodata` weights);
`code` is the `.text` section alone (`.text` + `.literal` on Xtensa); `.rodata` is identical
before and after for every model.

| model | model.c chars | arm `text` | arm `code` | xtensa `text` | xtensa `code` |
|---|---|---|---|---|---|
| mnist_cnn | 52425 -> 56048 | 10588 -> 10996 | 1116 -> 1524 | 10659 -> 11074 | 1187 -> 1602 |
| mnist_cnn_nofuse | 55629 -> 59381 | 11612 -> 12040 | 1444 -> 1872 | 11692 -> 12160 | 1524 -> 1992 |
| cifar_mobilenet | 207011 -> 215886 | 48472 -> 49204 | 1760 -> 2492 | 48587 -> 49486 | 1875 -> 2774 |
| cifar_mobilenet_nofuse | 245038 -> 256641 | 69208 -> 69896 | 3176 -> 3864 | 69267 -> 70174 | 3235 -> 4142 |
| cifar_mobilenet_randinit | 213847 -> 225524 | 48472 -> 49204 | 1760 -> 2492 | 48587 -> 49486 | 1875 -> 2774 |

The price is +408 to +732 B of code on Cortex-M0+ (+415 to +907 B on Xtensa), from the two
extra conv kernels and the two-channel / unrolled loops: +1.0% to +4.0% of each object's
Berkeley `text` (the cifar models' weights dwarf their code, the mnist models' do not).
`.data` is 0 and `.bss` is the arena (7840 / 12544 / 20480 / 32768 / 20480 B), unchanged.

`nm -u` (undefined symbols): no libc, no libm, before or after. After:
`__aeabi_llsl __aeabi_lmul` (+ `__aeabi_idiv` for the three cifar models) on Cortex-M0+,
`__ashldi3` on Xtensa -- libgcc integer helpers for the 64-bit SRDHM multiply/shift and the shape
divisions, as before (MILESTONE_7). The two mnist models no longer need `__aeabi_idiv`.
`grep -E 'float|double|malloc|free|memcpy|memset|sqrt|exp\('` on `model.c` still hits only three
comment lines.

### 6. Target-ISA instruction counts (QEMU), before vs after

This, not the host timing, is the evidence that applies to the MCUs. `bench/run_emulated.py`
(`results/notes/emulation.md`) runs the cross-compiled firmware: ARMv6-M on QEMU's Cortex-M0
model, `-O3` like the RP2040 Release build, with exact retired-instruction counts from a TCG
plugin; and the real ESP-IDF v5.5.5 ESP32-S3 app on Espressif's `qemu-system-xtensa`, counted as
25 x CCOUNT under `-icount shift=0` (+/-25, includes about 0.02% FreeRTOS tick-ISR work).
Per-image `model_run()` median over the whole flash test set. "Before" is the committed
`results/emulated.csv` from 918cdfd; "after" is the re-run on the new `model.c`. Every row, before
and after, has `logits_identical_vs_host` = N/N.

| ISA | model | instr before | instr after | before / after | TFLM-ref / mcugrad before -> after |
|---|---|---|---|---|---|
| ARMv6-M | mnist_cnn | 3,948,157 | 3,917,679 | 1.008x (-0.8%) | 2.52x -> 2.54x |
| ARMv6-M | mnist_cnn_nofuse | 6,242,806 | 6,214,705 | 1.005x (-0.5%) | |
| ARMv6-M | cifar_mobilenet | 22,649,513 | 18,213,356 | 1.244x (-19.6%) | 2.17x -> 2.70x |
| ARMv6-M | cifar_mobilenet_nofuse | 38,695,018 | 34,154,677 | 1.133x (-11.7%) | |
| Xtensa LX7 | mnist_cnn | 5,751,400 | 3,223,100 | 1.784x (-44.0%) | 4.22x -> 7.54x |
| Xtensa LX7 | mnist_cnn_nofuse | 7,180,775 | 4,646,100 | 1.546x (-35.3%) | |
| Xtensa LX7 | cifar_mobilenet | 33,324,800 | 18,889,200 | 1.764x (-43.3%) | 4.28x -> 7.55x |
| Xtensa LX7 | cifar_mobilenet_nofuse | 43,401,850 | 28,941,150 | 1.500x (-33.3%) | |

The TFLM-ref rows (9,951,694 / 49,151,339 on ARMv6-M, 24,290,625 / 142,616,525 on LX7) were not
re-run for the table: they do not compile `model.c`, and an ARMv6-M re-run of both into a scratch
directory reproduced them exactly. `cifar_mobilenet_randinit` is not in the emulator's model list.

What this says, and what it does not:

* On Xtensa LX7 the new kernels retire 35-44% fewer instructions on every model. On ARMv6-M the
  gain is 12-20% on the cifar models and under 1% on `mnist_cnn` (both fusion settings). Why the
  M0 build of `mnist_cnn` barely moved was not diagnosed here.
* Instructions are not cycles. There is no flash wait-state, XIP-cache, bus or pipeline model,
  and the new kernels change the load/branch/multiply mix, so the cycle ratio can differ from the
  instruction ratio. The on-device latency cells stay `PENDING DEVICE`.
* Stack high-water mark (same runs) grew on three rows: ARMv6-M `cifar_mobilenet` 560 -> 808 B and
  `cifar_mobilenet_nofuse` 608 -> 1072 B, Xtensa `mnist_cnn` 1528 -> 1656 B.

Firmware images, re-linked on both boards (`results/sizes/`, `results/device.csv`): flash grew
by +160 / +240 / +7,816 / +5,000 / +7,808 B on RP2040 (`mnist_cnn`, `mnist_cnn_nofuse`,
`cifar_mobilenet`, `cifar_mobilenet_nofuse`, `cifar_mobilenet_randinit`) and by +780 / +804 /
+1,812 / +1,780 / +1,812 B on ESP32-S3. The RP2040 cifar growth is larger than the `-Os`
compile-only delta in section 5 because the firmware is the pico-sdk Release (`-O3`) link.
`static_ram_bytes` is unchanged on all ten rows.

### Reproduce

```
python3 bench/bench_codegen.py                         # regenerate + host bit-exact (~1 h here)
python3 bench/run_emulated.py                          # section 6 (QEMU); make m7-firmware for sizes
TFLM_ROOT=$TMPDIR/tflite-micro python3 bench/compare_tflm_host.py mnist_cnn cifar_mobilenet
python3 bench/profile_ops.py firmware/generated/cifar_mobilenet $TMPDIR/prof -O2 5
cd firmware/common && cc -std=c99 -O2 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=199309L \
   -DBENCH_BOARD='"host"' -I. -I../generated/cifar_mobilenet host_main.c bench_main.c \
   ../generated/cifar_mobilenet/model.c ../generated/cifar_mobilenet/testset.c -o $TMPDIR/b && $TMPDIR/b
arm-none-eabi-gcc -mcpu=cortex-m0plus -mthumb -std=c99 -Wall -Wextra -pedantic -Werror -Os \
   -ffreestanding -nostdlib -c firmware/generated/cifar_mobilenet/model.c -o m.o \
   && arm-none-eabi-size m.o && arm-none-eabi-size -A m.o && arm-none-eabi-nm -u m.o
xtensa-esp32s3-elf-gcc -std=c99 -Wall -Wextra -pedantic -Werror -Os -ffreestanding -nostdlib \
   -c firmware/generated/cifar_mobilenet/model.c -o x.o \
   && xtensa-esp32s3-elf-size x.o && xtensa-esp32s3-elf-size -A x.o && xtensa-esp32s3-elf-nm -u x.o
```
The "before" numbers use the `model.c` files at c7c66f7 (`git show c7c66f7:firmware/generated/<model>/model.c`)
with the same commands.

## Device (PENDING DEVICE)

Superseded by `results/device.csv` and `results/MILESTONE_7.md`: `flash_bytes` and
`static_ram_bytes` for every board/model are now **real**, measured from linked ELFs
(`results/sizes/`). Everything that needs a board attached (`n`, `acc`, `cycles_median`,
`us_median`, `stack_bytes`, `clock_hz`) is still `PENDING DEVICE`.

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
