# firmware/tflm/ — TFLite Micro baseline (M8)

The same trained int8 graphs, the same quantised test set and the same UART contract as
`firmware/`, run by TensorFlow Lite for Microcontrollers instead of mcugrad's generated C.
Everything here differs from `firmware/` in exactly one place: the inference call.

```
common/tflm_main.cc   replaces firmware/common/bench_main.c (same MCUGRAD_RESULT keys)
models/               bench/export_tflite.py output: <model>.tflite + <model>_model.{h,c}
                      (no test-set copy: the builds compile firmware/generated/<model>/testset.c)
build_host.sh         host build + run, no board
rp2040/               pico-sdk project, TFLM via raspberrypi/pico-tflmicro
esp32s3/              ESP-IDF project, TFLM via the esp-tflite-micro managed component
```

The board hook files are **not duplicated**: `rp2040/CMakeLists.txt` compiles
`../../rp2040/main.c` and `esp32s3/main/CMakeLists.txt` compiles
`../../../esp32s3/main/main.c`, the same files the mcugrad firmware uses. `tflm_main.cc`
supplies `mcugrad_bench_run()`, `bench_stack_paint()` and `bench_stack_untouched()`
(normally in `bench_main.c`, which is not linked here).

Logs from either runtime parse with `python3 firmware/parse_uart.py` unchanged; rows land in
`results/device.csv` with `runtime=tflm` (see `results/schema.md`).

## Generating the models

```
make m8-tflm          # export_tflite.py (~20 min: fp32 calibration), then
                      # collect_static.py, then — if TFLM_ROOT is a tflite-micro
                      # checkout with microlite built — the host build + run of every
                      # M8_MODELS into results/logs/host/tflm_host_<model>.log, then
                      # compare_tflm_host.py (per-image agreement vs the generated C)
```

Writes `models/<model>.tflite` (hand-encoded flatbuffer, **no TensorFlow** — see
`bench/tflite_export/`), the same bytes as a 16-byte-aligned C array in
`<model>_model.c`, and the `MODEL_*` macros plus the exact `MicroMutableOpResolver` op list in
`<model>_model.h`.

The test set is **not** copied here. Every TFLM build compiles
`firmware/generated/<model>/testset.c` (via `firmware/common/testset_api.h`) — the same file the
mcugrad firmware compiles — so both runtimes see the same quantised images by construction
rather than by comparison. `bench/export_tflite.py` therefore does not take an `--n`: the image
count belongs to `bench/bench_codegen.py --n`, which owns that file.

## Host build (no board)

Needs a `tflite-micro` checkout with the host library built. GNU make >= 3.82 is required by
their Makefile; macOS ships 3.81, so use `gmake` (`brew install make`).

```
git clone --depth 1 https://github.com/tensorflow/tflite-micro ~/tflite-micro
cd ~/tflite-micro
gmake -f tensorflow/lite/micro/tools/make/Makefile microlite -j8
#   -> gen/<target>/lib/libtensorflow-microlite.a

cd /path/to/mcugrad
TFLM_ROOT=~/tflite-micro firmware/tflm/build_host.sh mnist_cnn
$TMPDIR/bench_tflm_mnist_cnn | tee host_tflm_mnist_cnn.log
python3 firmware/parse_uart.py host_tflm_mnist_cnn.log
```

`build_host.sh` passes `-DTF_LITE_STATIC_MEMORY` (and the rest of the library's
`COMMON_FLAGS`). This is not optional: that macro changes the `TfLiteTensor` layout, so a
caller compiled without it reads the wrong fields — `tensor->type` comes back as `FLOAT32`
and `tensor->dims` segfaults.

Add `-DTFLM_DUMP_ARGMAX` to also print `MCUGRAD_ARGMAX <i> <pred> <label> <10 int8 logits>`
per image, which is how `results/MILESTONE_8.md` compares TFLM against mcugrad's C output.

## RP2040

Needs `arm-none-eabi-gcc` with newlib, cmake and pico-sdk (see `firmware/README.md`).

```
git clone --depth 1 https://github.com/raspberrypi/pico-tflmicro ~/pico-tflmicro
cd firmware/tflm/rp2040
cmake -B build-mnist_cnn -DPICO_SDK_PATH=$HOME/pico-sdk \
      -DPICO_TFLMICRO_PATH=$HOME/pico-tflmicro \
      -DMCUGRAD_TFLM_MODEL=mnist_cnn \
      -Dpicotool_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool
cmake --build build-mnist_cnn -j
arm-none-eabi-size -A build-mnist_cnn/mcugrad_tflm_bench.elf
cp build-mnist_cnn/mcugrad_tflm_bench.uf2 /Volumes/RPI-RP2/     # hold BOOTSEL
python3 -m serial.tools.miniterm /dev/tty.usbmodem* 115200 | tee rp2040_tflm_mnist_cnn.log
```

Omit `-DPICO_TFLMICRO_PATH` to let CMake `FetchContent` the repo into the build directory.

## ESP32-S3

**Requires a flash module >= 4 MB.** `partitions.csv` here is identical to
`firmware/esp32s3/partitions.csv` — a single 3 MB `factory` app partition (`nvs` 0x6000,
`phy_init` 0x1000, `factory` 0x300000 at 0x10000) in place of IDF's default `SINGLE_APP_LARGE`
table (1,536,000 B), which was too small for this project's `cifar_mobilenet` build (400-image
test set): 1,597,120 B, 61,120 B over. `sdkconfig.defaults` selects it
(`CONFIG_PARTITION_TABLE_CUSTOM=y`, `CONFIG_ESPTOOLPY_FLASHSIZE_4MB=y`) so both TFLM models and
both partner mcugrad builds are measured against the same layout — see
`results/notes/esp32s3_build.md`.

```
. ~/esp/esp-idf/export.sh
cd firmware/tflm/esp32s3
idf.py set-target esp32s3
idf.py -DMCUGRAD_TFLM_MODEL=mnist_cnn build     # pulls espressif/esp-tflite-micro
idf.py -p /dev/tty.usbmodem* flash
idf.py -p /dev/tty.usbmodem* monitor | tee esp32s3_tflm_mnist_cnn.log
idf.py size
```

A build dir created before this partition table landed must be deleted (or `idf.py fullclean`)
before rebuilding.

## Arena

`TFLM_ARENA_BYTES` in `<model>_model.h` is a *capacity*, set to `4 * mcugrad_planner_peak +
16 KiB` — a guess, not a measurement. The benchmark reports the real figure as
`arena_bytes=interpreter.arena_used_bytes()` and the capacity as `arena_capacity_bytes`.
Once the used figure is known, `-DTFLM_ARENA_BYTES=<n>` tightens it.
