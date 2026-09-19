# firmware/ — on-device benchmark harness (M7)

Runs the compiler-generated int8 model over a test set stored in flash and prints
latency, RAM, flash and accuracy over UART/USB as `MCUGRAD_RESULT key=value` lines.

```
common/   bench_main.c (portable loop), platform.h (board hooks), model_api.h, testset_api.h
common/stub/   fake model.[ch] + testset.[ch] so everything builds before codegen exists
common/host_main.c   host build of the same loop (sanity check, no hardware)
rp2040/   pico-sdk project        esp32s3/   ESP-IDF v5 project
parse_uart.py   log -> CSV row
```

## Dropping in a generated model

The compiler emits four files: `model.h`, `model.c`, `testset.h`, `testset.c`
(contract in `common/model_api.h` and `common/testset_api.h`). Put them in one directory
and pass it as `MCUGRAD_MODEL_DIR`; default is `common/stub`.

## Host sanity check (no toolchain needed)

```
cd firmware/common
cc -std=c99 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=199309L -DBENCH_BOARD='"host"' \
   -I. -Istub host_main.c bench_main.c stub/model.c stub/testset.c -o /tmp/bench && /tmp/bench
python3 ../parse_uart.py --selftest
```

## RP2040 (Raspberry Pi Pico)

Needs `arm-none-eabi-gcc`, cmake, and pico-sdk (`export PICO_SDK_PATH=~/pico-sdk`, or
`-DPICO_SDK_FETCH_FROM_GIT=1`).

```
cd firmware/rp2040
cmake -B build -DMCUGRAD_MODEL_DIR=/abs/path/to/generated    # omit for the stub
cmake --build build -j
# flash: hold BOOTSEL, plug in, then
cp build/mcugrad_bench.uf2 /Volumes/RPI-RP2/            # macOS; Linux: /media/$USER/RPI-RP2
# or: picotool load -f build/mcugrad_bench.uf2 && picotool reboot
# monitor (USB CDC or UART0 GP0/GP1 @115200), save the log:
python3 -m serial.tools.miniterm /dev/tty.usbmodem* 115200 | tee rp2040_<model>.log
# or: screen -L -Logfile rp2040_<model>.log /dev/tty.usbmodem* 115200
```
The board prints results ~2 s after boot and then idles; press the reset (or re-plug) to rerun.
Cycles on RP2040 are derived from the 1 MHz timer x 125 (Cortex-M0+ has no DWT), so
`cycles_*` has 125-cycle granularity.

## ESP32-S3

Needs ESP-IDF v5.x (`. ~/esp/esp-idf/export.sh`).

```
cd firmware/esp32s3
idf.py set-target esp32s3
idf.py -DMCUGRAD_MODEL_DIR=/abs/path/to/generated build     # omit for the stub
idf.py -p /dev/tty.usbmodem* flash
idf.py -p /dev/tty.usbmodem* monitor | tee esp32s3_<model>.log     # Ctrl-] to quit
idf.py size            # if the log says flash_bytes=SEE_IDF_SIZE, paste "Total image size" from here
```

## Collecting the number

```
python3 firmware/parse_uart.py rp2040_<model>.log
```
prints a header and one CSV row:
`board,model,quant,n,acc,cycles_median,us_median,arena,static_ram,flash,stack`.
Paste back the row (and the last ~25 lines of the raw log, from `MCUGRAD_BEGIN` to
`MCUGRAD_DONE`, plus `idf.py size` output for ESP32 when flash is `SEE_IDF_SIZE`); the row goes
into `results/m7_device.csv`.

## Output keys

| key | meaning |
|---|---|
| `clock_hz` | CPU clock actually running |
| `n_images`, `correct`, `accuracy` | argmax accuracy over the flash test set |
| `cycles_{min,median,mean,max}`, `us_*` | per-image `model_run()` latency, first image warm-up untimed |
| `arena_bytes` | `MODEL_ARENA_BYTES` from model.h |
| `stack_high_water_bytes` | RP2040: stack painted 0xA5 at boot and scanned; ESP32: `uxTaskGetStackHighWaterMark` |
| `static_ram_bytes` | `.data + .bss` from linker symbols (includes the arena and stdio buffers) |
| `flash_bytes` | RP2040: `__flash_binary_end - __flash_binary_start`; ESP32: running app image length |
| `heap_free_bytes` | ESP32 only, informational |
