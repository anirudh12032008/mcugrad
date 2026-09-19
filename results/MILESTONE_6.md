# Milestone 6 — AOT C99 codegen, host bit-exact

Python 3.14.5, macOS, Apple clang `cc`, git 7ffe60f (+ uncommitted M6 work).
`arm-none-eabi-gcc` and `xtensa-esp32s3-elf-gcc` are **not installed on this machine**; every
device cell below is `PENDING DEVICE` and the exact commands to fill it are given.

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
- `results/host_bitexact.csv` (schema in `results/schema.md`), `make m6-codegen`.

## Host numbers (real, this machine)

`python3 bench/bench_codegen.py` (10 min wall, dominated by the pure-Python fp32 calibration
interpreter and int8 simulator):

```
model=mnist_cnn n=1000 mismatches=0 int8_acc=0.982 arena=7840 lower_bound=7840 model_c_bytes=51981 weight_bytes=9200 n_ops=7
model=cifar_mobilenet_randinit n=200 mismatches=0 int8_acc=0.095 arena=20480 lower_bound=20480 model_c_bytes=213403 weight_bytes=40232 n_ops=15
```

`results/host_bitexact.csv`:
```
model,n_images,mismatches
mnist_cnn,1000,0
cifar_mobilenet_randinit,200,0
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
```
MCUGRAD_RESULT n_images=1000
MCUGRAD_RESULT correct=982
MCUGRAD_RESULT accuracy=0.9820
MCUGRAD_RESULT cycles_median=2011
MCUGRAD_RESULT arena_bytes=7840
MCUGRAD_RESULT stack_high_water_bytes=3996
MCUGRAD_RESULT static_ram_bytes=0
MCUGRAD_RESULT flash_bytes=SEE_IDF_SIZE
MCUGRAD_DONE

board,model,quant,n,acc,cycles_median,us_median,arena,static_ram,flash,stack
host,mnist_cnn,int8_pc,1000,0.9820,2011,2011,7840,0,SEE_IDF_SIZE,3996
```
The harness accuracy (982/1000) equals the simulator's, as it must given 0 mismatches.
`cycles_median`/`us_median` on the host are wall-clock microseconds of a laptop and are **not**
device latency; `static_ram`/`flash`/`stack` are the host stubs' placeholders.

### No libc / libm dependence (`firmware/generated/mnist_cnn/model.c`)

```
cc -std=c99 -Wall -Wextra -pedantic -Werror -c model.c            # clean
cc -std=c99 -Os -ffreestanding -nostdlib -c model.c -o model_fs.o # clean
nm -u model_fs.o                                                  # (empty) -> 0 undefined symbols
nm -g model_fs.o                                                  # T _model_run  (the only export)
size model_fs.o    # __TEXT 10912  __DATA 7840 (= the arena)   dec 18752   (host x86-64/arm64 code size, not the MCU's)
```
Only `<stdint.h>` and `<stddef.h>` (freestanding headers) are included. `grep` for
`float|double|malloc|free|memcpy|memset|sqrt|exp(` in model.c hits only three comment lines.

## Device (PENDING DEVICE)

| board | model | quant | n | acc | cycles_median | us_median | arena | static_ram | flash | stack |
|---|---|---|---|---|---|---|---|---|---|---|
| rp2040 | mnist_cnn | int8_pc | 1000 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 7840 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mnist_cnn | int8_pc | 1000 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 7840 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |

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
`testset.c` for MNIST is 4.9 MB of source but only 1000*784 + 1000 = 785,000 bytes of `const`
data; it fits RP2040's 2 MB flash next to the 9.2 KB of weights.

## Tests

```
python3 -m pytest -q tests/test_codegen.py
....                                                                     [100%]
4 passed in 12.93s
```
(`ruff` is not installed here; `ruff check` not run.)

## Reproduce
```
make m6-codegen            # = python3 bench/bench_codegen.py  (~10 min; rewrites firmware/generated/ and results/host_bitexact.csv)
```
