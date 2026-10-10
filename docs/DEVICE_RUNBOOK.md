# Device runbook: from nothing to a filled `results/device.csv`

**Following this with a board in hand? Start at [`HARDWARE_TODO.md`](../HARDWARE_TODO.md)**: wiring, the exact
`make measure` sequence per board, the expected console output, the validity gate and the energy runs. This file is
the reference behind it: the printed contract (section 1, **harness v2**) and the by-hand commands `bench/measure.py` runs.

## 0. Fast path: `make measure`

One board on USB, toolchain env vars exported as in the block below (`bench/measure.py` reads the same `ARM_TOOLCHAIN`,
`PICO_SDK_PATH`, `PICO_TFLMICRO_PATH`, `PICOTOOL_DIR`, `IDF_PATH`) and `python3 -m pip install pyserial`. It does sections 2-5:
build, `size -A`, flash, serial capture to `MCUGRAD_DONE`, `bench/collect_static.py`. With exactly one `/dev/cu.usbmodem*`,
`cu.usbserial*` or `cu.SLAB*` present the port is auto-discovered, otherwise pass `PORT=`.

```sh
make measure BOARD=rp2040 RUNTIME=mcugrad MODEL=mnist_cnn MEASURE_ARGS=--dry-run          # print every command, touch nothing
make measure BOARD=rp2040  RUNTIME=mcugrad  MODEL=mnist_cnn                                # Pico: picotool reflashes (BOOTSEL once)
make measure BOARD=esp32s3 RUNTIME=tflm_ref MODEL=cifar_mobilenet PORT=/dev/cu.usbserial-0 # ESP32-S3: the UART port
make measure-all BOARD=rp2040             # every runtime x model, keeps going on failure, prints a summary
make measure-selftest                     # no board: fake serial, pty, command construction
```

`RUNTIME` is `mcugrad|tflm|tflm_ref|onnx2c`; `MEASURE_ARGS` takes `--skip-build --skip-flash --runs N --timeout S --tight-arena`
and the recorded overrides `--allow-dirty --allow-unpinned --force --force-stale`. `BENCH_RUNS` is always passed explicitly (default 5;
RP2040 `-DBENCH_RUNS=N`, ESP32-S3 `-DMCUGRAD_EXTRA_DEFS="BENCH_RUNS=N[;TFLM_ARENA_BYTES=n]"`, never `CMAKE_C_FLAGS`).

- **Flash / port**: RP2040 is one `picotool load -f -x <uf2>`; before the port is opened (also with `--skip-flash`) `picotool reboot -f`
  restarts the Pico so the `MCUGRAD_BEGIN` header is not lost, and both boards drop the input buffer after open (ESP32-S3 pulses RTS first).
  If picotool cannot find the board, hold BOOTSEL, plug in, copy the `.uf2` to `/Volumes/RPI-RP2` and rerun with `--skip-build --skip-flash`.
  Ports: `cu.usbmodem*`, `cu.usbserial*`, `cu.wchusbserial*`, `cu.SLAB*`; on ESP32-S3 a lone `usbmodem` is the native USB-JTAG port, plug the UART connector.
- **Refused before anything is written**: a dirty `mcugrad/ firmware/ bench/` tree (`--allow-dirty`); an RP2040 TFLM build whose
  `$PICO_TFLMICRO_PATH` (default `$HOME/pico-tflmicro`) is not at `dfea53b` (`--allow-unpinned`); with `--skip-build`, an ELF older than
  `model.c/testset.c/model.h` (or the `.tflite` / onnx2c model dir) or whose `CMakeCache.txt` disagrees with the request on
  `MCUGRAD_MODEL_DIR/MCUGRAD_TFLM_MODEL/MCUGRAD_ONNX2C_MODEL/TFLM_KERNELS/BENCH_RUNS` (`--force-stale`). Every override is recorded in meta.
- **Log validation** (`validate_log`, gate = validity only): from the last `MCUGRAD_BEGIN`; `board`, `model`, `quant` (the `MODEL_QUANT` of the
  header the image is built from: `int8_pc`, onnx2c `int8_qdq`), `runs` = requested, `n_images` = `TESTSET_N` of `firmware/generated/<model>/testset.h`
  (missing header = error), `clock_hz` = 125000000 / 240000000, `harness_version=2`, the key set `firmware/parse_uart.py` needs plus
  `out_hash out_hash_runs_equal stack_infer_bytes clock_measured_khz marker_pin us_run_medians correct`; mcugrad and onnx2c logs carry no
  `runtime=` key, tflm logs carry `runtime=tflm` and `tflm_kernels=optimized|reference` (the right one) and `arena_capacity_bytes`. A log
  with `MCUGRAD_ARGMAX`, `EMU_CALIB_CCOUNT`, `Guru Meditation`, `panic`, `MCUGRAD_ERROR` or `MCUGRAD_WARN` is rejected. A rejected or timed-out
  capture is kept at `results/logs/device/failed/<utc>_<board>_<runtime>_<model>.log` (never read by `collect_static.py`); `.size`, `.log` and
  `.log.meta.json` are written together only after a valid capture; an existing log is copied to `<log>.prev` first unless `--force`.
- **Timeout**: 3 x the QEMU floor (`results/emulated.csv` `instr_median * runs * n / clock_hz`), at least 600 s; 3 h for the runtimes with no
  emulated row (`tflm` optimized, `onnx2c`); `--timeout` overrides.
- **`--tight-arena`** (`tflm`, `tflm_ref`): pass 1 builds with the default arena and is kept at `results/logs/device/<rt>/loose/<board>_<model>.log`;
  pass 2 rebuilds with `arena_bytes` rounded up to 16 (RP2040 `-DMCUGRAD_TFLM_ARENA_BYTES=n`, ESP32-S3 `TFLM_ARENA_BYTES=n` in `MCUGRAD_EXTRA_DEFS`),
  must report `arena_capacity_bytes == n` and the same `arena_bytes`, and only its log and `.size` are evidence.
- **meta.json** adds `inputs_sha256`, `elf_sha256`, `log_sha256`, `compiler`, `tool_versions` (cmake, idf.py, picotool, pyserial),
  `pico_tflmicro_rev` / `dependencies_lock_sha256`, `opt_flags` (`-O`/`-DNDEBUG` of `model.c`, `testset.c`, one TFLM kernel from
  `compile_commands.json`), `console`, `tight_arena`, and `checks` (`correct_vs_host`, `out_hash_vs_host`, `out_hash_runs_equal`, `run_spread`,
  `clock_measured`: pass/fail/warn/skip, recorded and never gating).

Files that appear, at the paths `collect_static.py` reads (table in section 2): `results/logs/device/[<runtime>/]<board>_<model>.log` plus
`<log>.meta.json`, `results/sizes/[<runtime>/]<board>_<model>.size` from the fresh ELF, and `results/device.csv`, rewritten by
`collect_static.py` (the script prints that board's rows and never types a number). Then review the `results/` diff, apply the section 5 sanity
checks, commit. Not yet run on a board: only `--dry-run`, the fake-serial and pty tests. The manual procedure below is unchanged.

`make sizes` (= `bench/measure.py --sizes-only`, no board; not with `--tight-arena` or `--skip-build`) rebuilds every image and
refreshes only `results/sizes/**.size`, then runs `collect_static.py` and `collect_linkmap.py`.

Fills the `PENDING DEVICE` device cells of `results/device.csv` for the 22 rows (11 per board): the 12 columns
`n, acc, cycles_median, us_median, stack_bytes, clock_hz, correct, us_run_medians, out_hash, stack_infer_bytes,
clock_measured_khz, harness_version`, plus `arena_bytes` for the 8 TFLM rows (264 + 8 = 272 cells), for RP2040 and
ESP32-S3, for the runtimes `mcugrad`, `tflm` (+ `tflm_ref`) and `onnx2c`.
Nothing here has been run on a board: no board has been attached to the development machine.
What *was* run is listed in "Dry runs done" at the end. Never type a number into a CSV: the only
path is *log file -> `bench/collect_static.py` -> `device.csv`*.

All commands run from the repo root. Paths below are the defaults of the top of the `Makefile`.

```sh
export ARM_TOOLCHAIN=$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi
export PICO_SDK_PATH=$HOME/pico-sdk
export PICOTOOL_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool   # or `brew --prefix picotool`/lib/cmake/picotool
export IDF_PATH=$HOME/esp/esp-idf                                           # ESP-IDF v5.5.5 (results/notes/esp32s3_build.md)
export PATH=$ARM_TOOLCHAIN/bin:$PATH                                        # NOT Homebrew's arm-none-eabi-gcc: no newlib, cannot link
mkdir -p results/logs/device/{tflm,tflm_ref,onnx2c} results/sizes/{tflm,tflm_ref,onnx2c}
```

`XTENSA_TOOLCHAIN=$HOME/.espressif-toolchain/xtensa-esp-elf` is only used by `make m7-firmware`'s
compile-only proof; ESP-IDF builds use their own pinned xtensa gcc 14.2.0 under `$HOME/.espressif`.
Host tools: cmake >= 3.13, picotool 2.3.1 (`brew install picotool`), `pyserial` (`python3 -m pip install pyserial`, or
use the IDF environment, which has it). TFLM images additionally need `git clone --depth 1
https://github.com/raspberrypi/pico-tflmicro .deps/pico-tflmicro && git -C .deps/pico-tflmicro checkout dfea53b` (RP2040; pinned
`dfea53b`, `results/MILESTONE_8.md`; `bench/measure.py` and the `Makefile` prefer `.deps/pico-tflmicro` over `$HOME/pico-tflmicro`)
and network access for the ESP-IDF managed component `espressif/esp-tflite-micro ~1.3.0` (ESP32-S3).

## 0. Hardware prerequisites

- **RP2040**: Raspberry Pi Pico (2 MB flash, 264 KB SRAM), USB cable with data lines.
- **ESP32-S3**: a devkit with **>= 4 MB flash** (e.g. ESP32-S3-DevKitC-1). The 2 MB variants cannot hold
  the 3 MB `factory` partition of `firmware/esp32s3/partitions.csv`.
- One board at a time on the bus makes serial-port discovery unambiguous.

## 1. What the firmware prints (the contract the parser reads): harness v2

Every image (mcugrad: `firmware/common/bench_main.c`; TFLM: `firmware/tflm/common/tflm_main.cc`; onnx2c reuses
`bench_main.c`) prints, in this order, with `bench_print` = `vprintf` (RP2040: USB CDC and UART0; ESP32-S3: the
console UART). `harness_version=2` (tag `fin-m2`); `bench/measure.py` rejects a log without it. Exact format strings,
in print order:

```
(ESP32-S3 only)  MCUGRAD_RESULT heap_free_bytes=%lu\n      informational, before BEGIN
MCUGRAD_BEGIN\n
MCUGRAD_RESULT board=%s\n          MCUGRAD_RESULT model=%s\n          MCUGRAD_RESULT quant=%s\n
MCUGRAD_RESULT runtime=tflm\n      (tflm_main.cc only)
MCUGRAD_RESULT clock_hz=%lu\n
   ... stack repaint, one warm-up image (untimed), then BENCH_RUNS passes over the whole flash test set;
       each timed inference is bracketed by bench_mark(1) / bench_mark(0) (energy marker), the output hash is
       updated outside the timer, nothing is printed ...
MCUGRAD_RESULT runs=%d\n           MCUGRAD_RESULT n_images=%d\n       MCUGRAD_RESULT correct=%d\n
MCUGRAD_RESULT accuracy=%lu.%04lu\n                       (integer 4-decimal, e.g. 0.9820)
for key in cycles, us:
  MCUGRAD_RESULT <key>_min=%lu\n   <key>_mean=%lu\n   <key>_max=%lu\n   (last pass only)
  MCUGRAD_RESULT <key>_run_medians=a,b,c,d,e\n              (median of each pass)
  MCUGRAD_RESULT <key>_median=%lu\n                         (median over passes of the per-pass median)
MCUGRAD_RESULT arena_bytes=%d\n    (tflm: %lu, interpreter.arena_used_bytes())
MCUGRAD_RESULT arena_capacity_bytes=%lu\n   (tflm only)
MCUGRAD_RESULT stack_high_water_bytes=%lu\n               (whole boot; kept for peak RAM)
MCUGRAD_RESULT static_ram_bytes=%lu\n
MCUGRAD_RESULT flash_bytes=%lu\n   or   MCUGRAD_RESULT flash_bytes=SEE_IDF_SIZE\n
MCUGRAD_RESULT harness_version=%d\n                       (2)
MCUGRAD_RESULT marker_pin=%s\n                            (GP15 | GPIO4 | none)
MCUGRAD_RESULT clock_measured_khz=%lu\n                   (RP2040: frequency_count_khz of clk_sys; ESP32-S3: the clock tree's configured CPU frequency / 1000)
MCUGRAD_RESULT stack_infer_bytes=%lu\n                    (stack repainted before the warm-up, read right after the loop, before any print)
MCUGRAD_RESULT out_hash=%08lx\n                           (FNV-1a over every output byte of pass 0)
MCUGRAD_RESULT out_hash_runs_equal=%d\n                   (1 = every pass hashed the same)
MCUGRAD_RESULT tflm_kernels=%s\n   (tflm_main.cc only: optimized | reference; printed last)
MCUGRAD_DONE\n
```

New in v2 relative to the M7/M8 images: `harness_version`, `marker_pin`, `clock_measured_khz`, `stack_infer_bytes`,
`out_hash`, `out_hash_runs_equal`, and (TFLM) `tflm_kernels`. The parser needs no order, but `bench/measure.py`
requires all of them (`validate_log`). The RP2040 `cycles_*` keys are still printed, derived from the 1 MHz timer x 125
(no DWT on the M0+); no RP2040 `cycles` macro is emitted. Also new in v2: the TFLM image copies its input inside the
timer (flash input to logits, as for mcugrad), the marker pins are GP15 (RP2040) and GPIO4 (ESP32-S3), and every
ESP32-S3 image is built `-O3` with assertions off (`NDEBUG`, `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y` in
`firmware/esp32s3/sdkconfig.defaults`; `-O3` in the mcugrad and onnx2c component CMake files; the TFLM component is built `-O3` by the
`esp-tflite-micro` component itself, DECISIONS "Plan attack outcomes" item 1), the same as the RP2040 Release build. Nothing to pass for it.

Error lines: `MCUGRAD_ERROR ...` (TFLM: schema version, missing op, arena too small, I/O mismatch) and
`MCUGRAD_WARN stack overflowed below __StackBottom` (RP2040). **A log with a `MCUGRAD_ERROR` or `MCUGRAD_WARN`,
without `MCUGRAD_DONE`, or with `MCUGRAD_ARGMAX` / `EMU_CALIB_CCOUNT` (emulator builds) / `Guru Meditation` / `panic`
is not a measurement** (`bench/measure.py` sends it to `results/logs/device/failed/`; `firmware/parse_uart.py` also
exits with an error on a missing `MCUGRAD_DONE`).

`BENCH_RUNS` (default 5) is the number of full passes over the test set, MLPerf-Tiny style; the reported
`cycles_median`/`us_median` is the median of the per-pass medians. `bench/measure.py` **always passes it explicitly**
(`--runs N`, default 5) and then checks `runs=` in the log. Setting it by hand, say so when quoting numbers:

| image | how to set `BENCH_RUNS=N` |
|---|---|
| RP2040 (any runtime) | `-DBENCH_RUNS=N` on the `cmake` configure line: a CMake cache variable (`set(BENCH_RUNS 5 CACHE STRING ...)` in each `CMakeLists.txt`) that becomes the compile definition. **Not** `-DCMAKE_C_FLAGS=-DBENCH_RUNS=N`: that earlier advice is obsolete; `bench/measure.py` verifies `BENCH_RUNS` in `CMakeCache.txt` |
| ESP32-S3 (any runtime) | `-DMCUGRAD_EXTRA_DEFS="BENCH_RUNS=N"` on the `idf.py` line (`;`-separated list: `BENCH_RUNS=N;TFLM_ARENA_BYTES=n` for a tight-arena TFLM build) |

`tflm_kernels` is the proof of which kernel set was linked: `bench/measure.py` requires `reference` for `tflm_ref` and
`optimized` for `tflm`, so a mix-up of the two build directories cannot become a row.

## 2. Port discovery, baud, capture (macOS)

- Baud **115200** everywhere (`CONFIG_ESP_CONSOLE_UART_BAUDRATE=115200` in `firmware/esp32s3/sdkconfig.defaults`;
  USB CDC on the Pico ignores the rate but UART0 GP0/GP1 uses it).
- Use the `cu.` nodes (`tty.` nodes block waiting for carrier detect).

```sh
ls /dev/cu.usbmodem* /dev/cu.usbserial* /dev/cu.SLAB* 2>/dev/null
python3 -m serial.tools.list_ports -v          # VID:PID: Pico CDC 2E8A:000A, ESP32-S3 native USB 303A:1001, CP210x 10C4:EA60
system_profiler SPUSBDataType | grep -B2 -A8 -i 'pico\|espressif\|cp210'
```

- **Pico**: enumerates as `/dev/cu.usbmodem<N>` once the benchmark image runs (USB CDC; also on UART0 GP0/GP1).
- **ESP32-S3 devkit**: the console is UART0 (IDF default; the `sdkconfig.defaults` does not switch it to USB-Serial-JTAG), so
  use the port labelled **UART** (CP210x/CH34x, `/dev/cu.usbserial-*` or `cu.SLAB_USBtoUART`). The port labelled USB
  (`/dev/cu.usbmodem*`) is used for flashing on some boards and for the console on none of these builds; if `monitor` on the
  UART port prints nothing, run `ls` again and try the other one before suspecting the firmware.

Capture to the file `collect_static.py` reads, **opening the port before the board boots** (the result header
`board/model/quant/clock_hz` is printed at the start of the run and is gone if the port is opened later). This
capture ends by itself at `MCUGRAD_DONE`:

```sh
PORT=/dev/cu.usbmodemXXXX                    # from the discovery step
LOG=results/logs/device/rp2040_mnist_cnn.log # naming table below
python3 - "$PORT" "$LOG" <<'EOF'
import sys, serial
port, log = sys.argv[1:3]
with serial.Serial(port, 115200, timeout=1) as s, open(log, "w") as f:
    while True:
        line = s.readline().decode(errors="replace")
        if line:
            sys.stdout.write(line); f.write(line); f.flush()
            if "MCUGRAD_DONE" in line or "MCUGRAD_ERROR" in line: break
EOF
```

(Alternatives: `screen -L -Logfile $LOG $PORT 115200`; `idf.py -p $PORT monitor | tee $LOG` (Ctrl-] to quit).)
Then reset/re-plug the board to start a run if it already finished (the loop runs once and idles).
A log captured by hand has **no validity gate and no `.meta.json`**: before it goes under `results/logs/device/`, check
by eye what `bench/measure.py` would check (section 0): one `MCUGRAD_BEGIN` ... `MCUGRAD_DONE`, no `MCUGRAD_ERROR` /
`MCUGRAD_WARN`, `harness_version=2`, `board`/`model`/`runs`/`n_images`/`clock_hz` as built (and `tflm_kernels` for TFLM).
Prefer `make measure`.

### Log and size file names (what `bench/collect_static.py` reads)

| runtime | log | `size -A` file |
|---|---|---|
| mcugrad | `results/logs/device/<board>_<model>.log` | `results/sizes/<board>_<model>.size` |
| mcugrad, fusion off | `results/logs/device/<board>_<model>_nofuse.log` | `results/sizes/<board>_<model>_nofuse.size` |
| tflm (optimized kernels) | `results/logs/device/tflm/<board>_<model>.log` | `results/sizes/tflm/<board>_<model>.size` |
| tflm_ref (reference kernels) | `results/logs/device/tflm_ref/<board>_<model>.log` | `results/sizes/tflm_ref/<board>_<model>.size` |
| onnx2c | `results/logs/device/onnx2c/<board>_<model>.log` | `results/sizes/onnx2c/<board>_<model>.size` |

`<board>` is `rp2040` or `esp32s3`; `<model>` is a directory of `firmware/generated/` (`mnist_cnn`, `cifar_mobilenet`,
`cifar_mobilenet_randinit`, `*_nofuse`) or of `firmware/tflm/models` / `firmware/onnx2c/models` (`mnist_cnn`,
`cifar_mobilenet`). The `.size` files are already committed; the logs are what is missing.

Extra files `bench/measure.py` writes next to the evidence (none is read by `collect_static.py`, which takes the exact
`<board>_<model>.log` / `.size` names only): `<log>.meta.json` (provenance and `checks`), `<log>.prev` (the log it replaced),
`results/logs/device/<runtime>/loose/<board>_<model>.log` (`--tight-arena` pass 1), and
`results/logs/device/failed/<UTC>_<board>_<runtime>_<model>.log` (a rejected or timed-out capture).

## 3. RP2040

Build and flash (repeat for every model; `M` = model directory name). The BOOTSEL step: hold BOOTSEL, plug in, release.

```sh
# --- mcugrad (also *_nofuse and cifar_mobilenet_randinit) -------------------------------------
for M in mnist_cnn mnist_cnn_nofuse cifar_mobilenet cifar_mobilenet_nofuse cifar_mobilenet_randinit; do
  cmake -S firmware/rp2040 -B firmware/rp2040/build-$M -DMCUGRAD_MODEL_DIR=$PWD/firmware/generated/$M \
        -Dpicotool_DIR=$PICOTOOL_DIR >/dev/null && cmake --build firmware/rp2040/build-$M -j
done
#   -> firmware/rp2040/build-$M/mcugrad_bench.{elf,uf2}
#   BENCH_RUNS is a cache variable (default 5): add -DBENCH_RUNS=N to the cmake line above, never -DCMAKE_C_FLAGS=...
M=mnist_cnn
picotool load -f -x firmware/rp2040/build-$M/mcugrad_bench.uf2                   # board in BOOTSEL (or running a previous image); -x runs it
picotool reboot -f                                                               # what measure.py does right before opening the port
#   or: cp firmware/rp2040/build-$M/mcugrad_bench.uf2 /Volumes/RPI-RP2/          # BOOTSEL mass-storage
# capture as in section 2:   LOG=results/logs/device/rp2040_$M.log     (nofuse: rp2040_${M}.log with M=mnist_cnn_nofuse)

# --- TFLM: optimized (CMSIS-NN) = tflm, reference = tflm_ref ----------------------------------
TFLMICRO=$PWD/.deps/pico-tflmicro                      # must be at dfea53b (measure.py refuses another revision)
for M in mnist_cnn cifar_mobilenet; do
  cmake -S firmware/tflm/rp2040 -B firmware/tflm/rp2040/build-$M -DPICO_TFLMICRO_PATH=$TFLMICRO \
        -DMCUGRAD_TFLM_MODEL=$M -Dpicotool_DIR=$PICOTOOL_DIR >/dev/null && cmake --build firmware/tflm/rp2040/build-$M -j
  cmake -S firmware/tflm/rp2040 -B firmware/tflm/rp2040/buildref-$M -DPICO_TFLMICRO_PATH=$TFLMICRO \
        -DMCUGRAD_TFLM_MODEL=$M -DTFLM_KERNELS=reference -Dpicotool_DIR=$PICOTOOL_DIR >/dev/null && cmake --build firmware/tflm/rp2040/buildref-$M -j
done
#   -> .../build-$M/mcugrad_tflm_bench.{elf,uf2};  flash with picotool as above; logs -> results/logs/device/tflm/ and tflm_ref/
#   Tight arena (what `--tight-arena` does): capture once, read arena_bytes from the log, round it up to a multiple of 16 (= N),
#   rebuild the same directory with the extra  -DMCUGRAD_TFLM_ARENA_BYTES=N , flash and capture again; the second log must print
#   arena_capacity_bytes=N and the same arena_bytes. Only the second log and .size are evidence; keep the first as loose/.

# --- onnx2c ------------------------------------------------------------------------------------
for M in mnist_cnn cifar_mobilenet; do
  cmake -S firmware/onnx2c/rp2040 -B firmware/onnx2c/rp2040/build-$M -DPICO_SDK_PATH=$PICO_SDK_PATH \
        -DMCUGRAD_ONNX2C_MODEL=$M -Dpicotool_DIR=$PICOTOOL_DIR >/dev/null && cmake --build firmware/onnx2c/rp2040/build-$M -j
done
#   -> .../build-$M/mcugrad_onnx2c_bench.{elf,uf2};  logs -> results/logs/device/onnx2c/
```

The binary appears ~2 s after boot (`sleep_ms(2000)` in `firmware/rp2040/main.c` plus a 3 s USB-connect wait,
`PICO_STDIO_USB_CONNECT_WAIT_TIMEOUT_MS=3000`), then prints once and idles. `cycles_*` on the M0+ are
the 1 MHz timer x 125 (no DWT), so they have 125-cycle granularity; `us_*` is the primary latency. The energy marker is
GP15 (driven low from boot, high around each timed inference); `frequency_count_khz` supplies `clock_measured_khz`.

Static sizes (already committed; re-capture only after rebuilding):
`arm-none-eabi-size -A firmware/rp2040/build-$M/mcugrad_bench.elf > results/sizes/rp2040_$M.size`.

## 4. ESP32-S3

```sh
export SSL_CERT_FILE=/etc/ssl/cert.pem; . $IDF_PATH/export.sh        # puts idf.py, xtensa gcc, esptool on PATH
PORT=/dev/cu.usbserial-XXXX                                          # the UART port, section 2

# --- mcugrad (also *_nofuse, cifar_mobilenet_randinit) ------------------------------------------
M=mnist_cnn; B=firmware/esp32s3/build-$M
( cd firmware/esp32s3 && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_MODEL_DIR=$PWD/../generated/$M set-target esp32s3 \
  && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_MODEL_DIR=$PWD/../generated/$M build \
  && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -p $PORT flash )
# capture, section 2 (LOG=results/logs/device/esp32s3_$M.log), or: ( cd firmware/esp32s3 && idf.py -B build-$M -p $PORT monitor ) | tee $LOG

# --- TFLM: managed component espressif/esp-tflite-micro (ESP-NN kernels) = tflm; reference = tflm_ref ---
M=mnist_cnn
( cd firmware/tflm/esp32s3 && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_TFLM_MODEL=$M set-target esp32s3 \
  && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_TFLM_MODEL=$M build \
  && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -p $PORT flash )
#   reference kernels: the same with -B buildref-$M, -DSDKCONFIG=buildref-$M/sdkconfig and -DTFLM_KERNELS=reference

# --- onnx2c ------------------------------------------------------------------------------------
M=mnist_cnn
( cd firmware/onnx2c/esp32s3 && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_ONNX2C_MODEL=$M set-target esp32s3 \
  && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_ONNX2C_MODEL=$M build \
  && idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -p $PORT flash )
```

`BENCH_RUNS` and the tight arena travel in `-DMCUGRAD_EXTRA_DEFS="BENCH_RUNS=5;TFLM_ARENA_BYTES=N"` (what `bench/measure.py`
passes; `N` = the first capture's `arena_bytes` rounded up to 16, only for the second TFLM pass; see section 3 for the two
passes). The `-O3` / `NDEBUG` settings that make the ESP32-S3 images like-for-like with the RP2040 Release build are already
in `firmware/esp32s3/sdkconfig.defaults` and the component CMake files (section 1); nothing to add on the command line. The
energy marker is GPIO4, set up in `app_main()` before the 500 ms start-up delay.

Repeat for every model. A build directory created before a `sdkconfig.defaults` / partition-table change must be
deleted (`rm -rf build-$M`). Static sizes (already committed) come from
`xtensa-esp32s3-elf-size -A <build>/mcugrad_bench.elf` (`mcugrad_tflm_bench.elf`, `mcugrad_onnx2c_bench.elf`).
`flash_bytes=SEE_IDF_SIZE` in a log means `esp_image_verify()` was unavailable; that is fine, `flash_bytes` comes from the
`.size` file.

## 5. Merge into `results/device.csv`

```sh
python3 firmware/parse_uart.py results/logs/device/rp2040_mnist_cnn.log     # sanity: header + one CSV row of that log
python3 bench/collect_static.py                                             # rewrites results/device.csv from sizes/ and logs/device/
python3 -m pytest -q tests/test_bench.py tests/test_device_logs.py           # evidence tests
python3 bench/make_tables.py && git diff --stat results/device.csv paper/tables
```

No new parser is needed: `bench/collect_static.py` already reads captured logs through `firmware/parse_uart.py`
(`MCUGRAD_RESULT key=value` lines, last run in the log wins) and maps `n_images->n`, `accuracy->acc`,
`cycles_median`, `us_median`, `stack_high_water_bytes->stack_bytes`, `clock_hz`, the harness-v2 keys `correct`,
`us_run_medians` (commas become `;` in the one CSV cell), `out_hash`, `stack_infer_bytes`, `clock_measured_khz`,
`harness_version`, and for `tflm` / `tflm_ref` `arena_bytes`. Anything the log does not contain stays `PENDING DEVICE`; `flash_bytes` / `static_ram_bytes` come from
the `.size` files and only fall back to the log when no `.size` exists. `tests/test_device_logs.py` feeds it a
synthetic log built from the format strings above.

Sanity checks before committing a log: `accuracy` must be near the int8 accuracy on the same images in
`results/emulated.csv` (`acc` column of the same model, host-bit-exact) or `results/codegen.csv`; `n_images` equal to
`TESTSET_N` (`mnist_cnn` 1000, `cifar_mobilenet` 400, `cifar_mobilenet_randinit` 200); `clock_hz` 125000000 on the
Pico and 240000000 on the ESP32-S3 (`sdkconfig.defaults`). A mismatch is a bug to explain, not a number to commit.
`bench/measure.py` does the gate part of this for you (validity: `board`, `model`, `quant`, `runs`, `n_images`, `clock_hz`,
`harness_version`) and records the rest in `meta.json` `checks` without discarding anything: `correct` against the host
count (`mnist_cnn` 982 of 1000, `cifar_mobilenet` 333 of 400, `results/emulated.csv`), `out_hash` against the host log
(skipped while `results/logs/host/*.log` carry none), `out_hash_runs_equal`, run spread of `us_run_medians` (< 2 %),
`clock_measured_khz` within 1 % of `clock_hz`. Compare `correct`, not the 4-decimal `accuracy`.

## 6. Risks and mitigations

| risk | where | mitigation |
|---|---|---|
| Test set does not fit flash | RP2040 2 MB, ESP32-S3 3 MB `factory` partition. Linked images are committed as `.size` files: the largest, TFLM `cifar_mobilenet`, is 1,456,800 B flash on rp2040 and 1,597,003 B on esp32s3 (`results/device.csv`) | the CIFAR test set is 400 images by design (`bench/bench_codegen.py --emit-n`); the link fails loudly (`make m7-firmware`); the 3 MB partition table is mandatory for ESP32-S3 TFLM; a 2 MB ESP32-S3 module cannot run this |
| Stack overflow | RP2040 core-0 stack is 4 KB (`PICO_STACK_SIZE=0x1000`); ESP main task 16 KB (`CONFIG_ESP_MAIN_TASK_STACK_SIZE=16384`) | the stack is painted at boot and `stack_high_water_bytes` is reported (v2 also repaints before the warm-up and reports `stack_infer_bytes`); `MCUGRAD_WARN stack overflowed below __StackBottom` invalidates the run. Emulated high-water marks (`results/emulated.csv`, `stack_bytes`) are a lower-bound sanity check, not the device value. TFLM uses more stack and a bigger static arena (`arena_capacity_bytes` vs `arena_bytes` in the log): tighten with `-DMCUGRAD_TFLM_ARENA_BYTES=<n>` only after reading the used figure |
| UART / USB buffering and lost lines | all output is printed after timing; a late port-open loses the start of the log (incl. `clock_hz`); USB CDC drops bytes if the host does not read | open the capture before reset (section 2); the capture script stops at `MCUGRAD_DONE`; `parse_uart.py` refuses a log without it; rerun by reset. Never print inside the timed region (the loop does not) |
| Timer resolution | RP2040 `cycles` = `time_us_64() * MHz`, 125-cycle steps; `us` is 1 us | quote `us_median` as the latency; per-image time is well above the resolution; `cycles` wrap mod 2^32 on purpose (a single image never exceeds it) |
| RTOS / interrupt interference | ESP32-S3 FreeRTOS tick, other core, flash-cache misses; RP2040 TinyUSB IRQs | task watchdogs off, main task pinned to CPU0 (`sdkconfig.defaults`); first image is an untimed warm-up (XIP cache); median over `BENCH_RUNS`=5 passes and the per-pass `*_min/_mean/_max` expose jitter; do not touch the USB/serial port while it runs; same `BENCH_RUNS` for every runtime |
| Wrong board clock | RP2040 `set_sys_clock_khz(125000, true)` | `clock_hz` is logged and checked in section 5 |
| Different kernels, unfair comparison | TFLM optimized (CMSIS-NN / ESP-NN) vs reference vs mcugrad scalar C | each flavour is its own `runtime` row (`tflm`, `tflm_ref`); never average them |
| Stale build directory | cached cmake/sdkconfig | delete the build dir after any CMake, `sdkconfig.defaults` or model change |

## Dry runs done (this machine, no board)

These predate harness v2 (images built from the pre-freeze firmware); `make measure-selftest` and `--dry-run` are the
current no-board checks. Run on 2026-10-03 in a scratch directory under `$TMPDIR`; sizes compared to the committed `.size` / `.idfsize` files.

| build | command (from sections 3 and 4) | result |
|---|---|---|
| RP2040 mcugrad `mnist_cnn` | `cmake -S firmware/rp2040 ...` + `cmake --build` with Arm GNU 15.3.rel1, pico-sdk 2.1.1, picotool 2.3.1 | built `mcugrad_bench.uf2` (`picotool info` reads it, family `rp2040`); every allocated section of `size -A` equals `results/sizes/rp2040_mnist_cnn.size` (only `.debug_*` differ, they depend on the build path) |
| RP2040 onnx2c `mnist_cnn` | `cmake -S firmware/onnx2c/rp2040 ...` + build | built `mcugrad_onnx2c_bench.uf2` |
| ESP32-S3 mcugrad `mnist_cnn` | `idf.py ... set-target esp32s3 / build / size` with ESP-IDF v5.5.5 | built; `Total image size: 989967 bytes`, equal to `results/sizes/esp32s3_mnist_cnn.idfsize` and `device.csv` |
| `tests/test_device_logs.py` | synthetic log -> `collect_static.row` | passes |

Not dry-run, with the exact missing piece: **TFLM RP2040 and ESP32-S3 builds** (`firmware/tflm/*`) and the
`tflm_ref` flavour need network access this agent did not use: `raspberrypi/pico-tflmicro` is not cloned
(neither `$HOME/pico-tflmicro` nor the Makefile default `$TMPDIR/pico-tflmicro` exists) and the ESP-IDF managed
component `espressif/esp-tflite-micro` is fetched at configure time. The onnx2c ESP32-S3 and the remaining mcugrad
models were not rebuilt (same commands as above). Flashing and capture were not attempted: no board, and
`ls /dev/cu.usb*` is empty.
