# firmware/ — on-device benchmark harness (M7)

Runs the compiler-generated int8 model over a test set stored in flash and prints
latency, RAM, flash and accuracy over UART/USB as `MCUGRAD_RESULT key=value` lines.

```
common/   bench_main.c (portable loop), platform.h (board hooks), model_api.h, testset_api.h
common/stub/   fake model.[ch] + testset.[ch] so everything builds before codegen exists
common/host_main.c   host build of the same loop (sanity check, no hardware)
rp2040/   pico-sdk project        esp32s3/   ESP-IDF v5 project      esp8266/   arduino-cli sketch (MNIST)
parse_uart.py   log -> CSV row
qemu/     ARMv6-M bare-metal port + instruction-count TCG plugin for QEMU (bench/run_emulated.py,
          results/notes/emulation.md): target-ISA correctness + instruction counts, NOT latency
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

Needs `arm-none-eabi-gcc` **with newlib**, cmake, and pico-sdk
(`export PICO_SDK_PATH=~/pico-sdk`, or `-DPICO_SDK_FETCH_FROM_GIT=1`).
Homebrew's `arm-none-eabi-gcc` has no newlib (`cannot read spec file 'nosys.specs'`) — use Arm's
own release (`brew install --cask gcc-arm-embedded`, or the tarball; see `results/MILESTONE_7.md`).
`pico_add_extra_outputs()` fetches and builds picotool; to use an installed one instead add
`-Dpicotool_DIR=<prefix>/lib/cmake/picotool`.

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

**Requires a flash module >= 4 MB** (e.g. ESP32-S3-DevKitC-1; not the base 2 MB module some
minimal boards ship). `firmware/esp32s3/partitions.csv` replaces IDF's default
`SINGLE_APP_LARGE` table with a single 3 MB `factory` app partition so the TFLM baseline build
of `cifar_mobilenet` (`firmware/tflm/esp32s3/`, same partition table) fits alongside the
mcugrad build of the same model and test set — see `results/notes/esp32s3_build.md`:

| Name | Type | SubType | Offset | Size |
|---|---|---|---|---|
| `nvs` | data | nvs | 0x9000 (auto) | 0x6000 |
| `phy_init` | data | phy | 0xf000 (auto) | 0x1000 |
| `factory` | app | factory | 0x10000 | 0x300000 (3 MB) |

`sdkconfig.defaults` selects it (`CONFIG_PARTITION_TABLE_CUSTOM=y`,
`CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions.csv"`) and sets
`CONFIG_ESPTOOLPY_FLASHSIZE_4MB=y` to match. `firmware/tflm/esp32s3/` uses the identical
`partitions.csv`, so both benchmarks are measured against the same layout.

```
cd firmware/esp32s3
idf.py set-target esp32s3
idf.py -DMCUGRAD_MODEL_DIR=/abs/path/to/generated build     # omit for the stub
idf.py -p /dev/tty.usbmodem* flash
idf.py -p /dev/tty.usbmodem* monitor | tee esp32s3_<model>.log     # Ctrl-] to quit
idf.py size            # if the log says flash_bytes=SEE_IDF_SIZE, paste "Total image size" from here
```

A build dir created before this partition table landed must be deleted (or `idf.py fullclean`)
before rebuilding — sdkconfig changes like `CONFIG_PARTITION_TABLE_CUSTOM` don't apply to a
build dir that was already configured.

## ESP8266 (MNIST only)

Needs `arduino-cli` (`brew install arduino-cli`) with the ESP8266 Arduino core 3.1.2:
```
arduino-cli config init --additional-urls https://arduino.esp8266.com/stable/package_esp8266com_index.json
arduino-cli core update-index && arduino-cli core install esp8266:esp8266
```
The core's toolchain (xtensa-lx106 gcc 10.3) is x86_64 only, so on Apple Silicon it runs under Rosetta.
The core's pre-build hook writes into `~/Library/Arduino15`, so a sandboxed shell can't run the build.

`esp8266/mcugrad_bench/` is a sketch that wraps the shared loop without editing generated files:
`board_esp8266.cpp` has the hooks (CCOUNT cycles, `micros64()`, the 4 KB cont-stack high water, no
marker pin), and three `*_esp8266.c` shims `#include` `bench_main.c`, `model.c` and `testset.c` from
the `-I` path. The model's weights stay in `.rodata`, which the ESP8266 keeps in DRAM. DRAM is about
80 KB and flash only allows aligned 32-bit reads, so the shim moves `testset_images` (784 KB) into
flash (`.irom.text`). `bench_main.c` is built with `BENCH_FETCH_IMAGE`, and the board copies each
image to RAM with `memcpy_P` (and feeds the watchdog) before the timer starts. This only takes
effect under that `#ifdef`, so other boards build exactly as before. The test set fills most of the
1 MB flash window the CPU can map (irom 97% used, about 19 KB left), so the 10k-image set would not fit.

```
python3 bench/device_run_esp8266.py --build-only [--mhz 160] [--board nodemcuv2]   # build only
python3 bench/device_run_esp8266.py --port /dev/cu.usbserial-XXXX [--mhz 160]       # build, flash, capture
```
Logs go to `results/logs/device/esp8266/esp8266_<model>.log` (80 MHz, the chip default), or to
`.../esp8266/clock160/` for 160 MHz. Boards with a NodeMCU/Wemos-style auto-reset circuit (RTS to
EN, DTR to GPIO0) flash and reset unattended. A bare ESP-01/ESP-12 module on a plain USB-serial
adapter needs GPIO0 held low (FLASH button) while reset is pressed to flash, then GPIO0 released
and reset pressed again to run. macOS 11+ ships drivers for CH340 and CP2102 (and FTDI), so the board
appears as `/dev/cu.usbserial-*` (on older macOS with WCH's own driver, `/dev/cu.wchusbserial*`).

## Collecting the number

```
python3 firmware/parse_uart.py rp2040_<model>.log
```
prints a header and one CSV row:
`board,model,quant,n,acc,cycles_median,us_median,arena,static_ram,flash,stack`.
`cycles_median`/`us_median` are the median over `BENCH_RUNS` (default 5, `-DBENCH_RUNS=N`) passes
of each pass's per-image median; the per-pass values are printed as `*_run_medians`.
Paste back the row (and the last ~25 lines of the raw log, from `MCUGRAD_BEGIN` to
`MCUGRAD_DONE`, plus `idf.py size` output for ESP32 when flash is `SEE_IDF_SIZE`).

`results/device.csv` (schema in `results/schema.md`) is not written from that row by hand:
save the log as `results/logs/device/<board>_<model>.log` and the cross compiler's
`size -A <elf>` output as `results/sizes/<board>_<model>.size`, then run

```
python3 bench/collect_static.py      # merges both into results/device.csv
```
which fills `flash_bytes`/`static_ram_bytes` from the ELF, the timing/accuracy cells from the
log, and writes `PENDING DEVICE` for whatever is missing.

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
| `runtime` | `firmware/tflm/` only (`tflm`); the mcugrad loop does not print it |
| `arena_capacity_bytes` | `firmware/tflm/` only: the static `TFLM_ARENA_BYTES` buffer, of which `arena_bytes` was used |

`firmware/tflm/common/tflm_main.cc` (M8) prints the same keys in the same order plus those two,
so `parse_uart.py` and `bench/collect_{static,tflm_static}.py` read both runtimes unchanged.
