# HARDWARE_TODO: everything that needs a board or an instrument

**Nothing below has been run on hardware.** No board has ever been attached to the development
machine (`docs/ENVIRONMENT.md`, "Serial devices"). Every command here was written from the source
and the dry-run output of `bench/measure.py`; the first real run is yours. Anything that goes wrong
is information: do not patch a number, keep the failed log (section 3.6) and read the table there.

This is the single document to follow with the boards in hand. Background and tolerances:
`docs/SPEC.md` (the claim and its refutation rule), `docs/DESIGN.md` (budgets, risks),
`docs/DEVICE_RUNBOOK.md` (the manual commands behind `make measure`), `docs/ENERGY_PROCEDURE.md`.
All commands run from the repository root. The harness described here is **harness v2**
(`harness_version=2`, tag `fin-m2`); `bench/measure.py` rejects a log from an older image. Before
anything else check the checkout has it:

```sh
grep -c 'MCUGRAD_RESULT harness_version' firmware/common/bench_main.c   # expect 1; 0 = the harness freeze is not merged yet
```

Rules that never bend: a number enters `results/` only through *log or raw export -> script -> CSV*;
**never edit a CSV by hand** (`results/device.csv`, `results/energy.csv`); never type a measured
value into `paper/`; a cell that could not be measured stays `PENDING DEVICE` / `\todo{MEASURE}`.

## 0. Status: what is measured, what is not

| | what | where it lives | state |
|---|---|---|---|
| measured | static flash and static RAM, all 22 rows | `results/device.csv` columns `flash_bytes`, `static_ram_bytes`; evidence `results/sizes/**/*.size` (`size -A` of the linked ELF) | real. The ESP32-S3 `.size` files predate the `-O3`/`NDEBUG` change (DECISIONS "Plan attack outcomes" item 1) until the images are rebuilt; `make sizes` (no board) or any `make measure` re-captures them from a fresh ELF |
| measured | linker-map split model / runtime / platform / testset | `results/sizes/linkmap.csv`, `paper/tables/linkmap.tex` | real; feeds leg F |
| measured | F-leg verdicts | `\DevClaimRpMnistCnnF`, `\DevClaimRpCifarMobilenetF`, `\DevClaimEspMnistCnnF`, `\DevClaimEspCifarMobilenetF` in `paper/tables/numbers.tex` | all four read `holds` in the committed `numbers.tex` (`\DevClaimLegsHolds` = 4, `\DevClaimLegsPending` = 12) |
| measured (emulation, not latency) | QEMU instruction counts per inference | `results/emulated.csv` (`instr_median`) -> `\Emu*` macros | real, never joins `device.csv` (SPEC rule 3) |
| measured (host) | bit-exactness of generated C vs the int8 simulator and vs TFLM | `results/host_bitexact.csv`, `results/logs/host/*.log` | real |
| **pending** | latency, accuracy, stack, clock, output hash, run medians: 12 columns x 22 rows | `results/device.csv`: `n, acc, cycles_median, us_median, stack_bytes, clock_hz, correct, us_run_medians, out_hash, stack_infer_bytes, clock_measured_khz, harness_version` | 264 of the 272 `PENDING DEVICE` cells in the file; the other 8 are `arena_bytes` of the four `tflm` and four `tflm_ref` rows (the other 14 rows have a real static arena) |
| **pending** | paper macros those cells feed | `\Dev<Rp\|Esp><Mcugrad\|Tflm\|TflmRef\|OnnxTwoc><Model>{UsMedian,MsMedian,CyclesMedian,Acc,N,StackBytes,StackInferBytes,ClockMhz,ClockMeasuredMhz,ArenaKb,Correct,RunSpreadPct,OutHash}`, `\DevPeakRam...`, `\DevLatRatio...`, the 12 undecided `\DevClaim<Rp\|Esp><Model>{L,R,A}`, `\DevTflmOptOutputDiffers...` and `\DevClaimOverall` | `\todo{MEASURE}` today. `CyclesMedian` is emitted for ESP32-S3 only (RP2040 cycles are derived from the microsecond timer) |
| **pending** | energy per inference, 16 rows | `results/energy.csv` (header only today), macros `\Energy<Rp\|Esp><Mcugrad\|Tflm\|TflmRef\|OnnxTwoc><MnistCnn\|CifarMobilenet>{Uj,Mw}` | `\todo{MEASURE}`; needs an instrument (H3). Reported, not part of the claim |

The 22 device rows: per board 5 `mcugrad` (`mnist_cnn`, `mnist_cnn_nofuse`, `cifar_mobilenet`,
`cifar_mobilenet_nofuse`, `cifar_mobilenet_randinit`) + 2 `tflm` + 2 `tflm_ref` + 2 `onnx2c`
(`mnist_cnn`, `cifar_mobilenet`) = 11, times RP2040 and ESP32-S3.

## 1. Hardware: what to buy, borrow and wire

| item | requirement | why |
|---|---|---|
| Raspberry Pi Pico | RP2040, 2 MB flash, 264 KB SRAM. **The plain Pico, not the Pico W, is what the images are built for** (`PICO_BOARD pico` in `firmware/rp2040/CMakeLists.txt`) | GP15 (the marker) is free on both. Pico W was not tested: the image should run, but do not use one for the energy runs (the wireless module's draw would be inside the figure) |
| ESP32-S3 devkit | e.g. ESP32-S3-DevKitC-1 with **>= 4 MB flash** | `firmware/esp32s3/partitions.csv` puts a 3 MB (0x300000) `factory` partition at 0x10000 and `sdkconfig.defaults` sets `CONFIG_ESPTOOLPY_FLASHSIZE_4MB`; the largest image (`tflm` `cifar_mobilenet`) is 1,597,003 B (`results/device.csv`), too big for the stock 1.5 MB table. A 2 MB module cannot run this |
| USB cables | data lines, not charge-only. The DevKitC-1 has two connectors: use the one labelled **UART** | the console is UART0 (CP210x/CH34x bridge), not USB-Serial-JTAG; the native USB port enumerates as `cu.usbmodem*` and prints nothing from these images |
| host | macOS, `pyserial` (section 2); one board on the bus at a time | port discovery picks the single `cu.*` candidate |
| (energy only) instrument | Nordic PPK2 (source-meter mode) or Joulescope JS110/JS220, >= 100 kS/s, with a logic input | `docs/ENERGY_PROCEDURE.md` "Equipment" |
| (energy only) USB-UART adapter | 3.3 V logic, 115200 baud, **VCC not connected** | console while the board is off USB |
| (energy only) jumper wires | marker, GND, supply | |

The same two boards do every runtime: only the flashed image changes.

**Marker pin** (energy only; harness v2 always drives it, one register write per edge; confirmed from
`bench_mark()` in the frozen `firmware/rp2040/main.c` and `firmware/esp32s3/main/main.c`, and printed
in every log as `marker_pin=`):

| | RP2040 (Pico) | ESP32-S3 (DevKitC) |
|---|---|---|
| marker | **GP15** | **GPIO4** |
| goes to | instrument logic input (PPK2 `D0`; Joulescope `IN0`), GND shared | same |
| supply point | 3V3(OUT) pin 36; VBUS unplugged; tie 3V3_EN (pin 37) to GND | 3V3 pin; both USB ports unplugged during capture |
| console while off USB | UART0 GP0 (TX) / GP1 (RX) to the adapter's RX / TX | UART0 TXD / RXD to the adapter |

Wiring detail, the DevKitC's on-board USB-UART bridge leak and the "same arrangement for every
runtime on that board" rule are in `docs/ENERGY_PROCEDURE.md` "Wiring". Do the H1 and H2 timing runs
over plain USB first (no marker wiring needed); the marker only matters in H3. On the Pico both
stdio paths are enabled (`pico_enable_stdio_usb(... 1)` and `pico_enable_stdio_uart(... 1)`): USB CDC
is what `make measure` reads, UART0 GP0/GP1 is what the energy runs read.

## 2. One-time host setup

```sh
export ARM_TOOLCHAIN=$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi
export PICO_SDK_PATH=$HOME/pico-sdk
export PICOTOOL_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool   # or $(brew --prefix picotool)/lib/cmake/picotool
export IDF_PATH=$HOME/esp/esp-idf                                           # ESP-IDF v5.5.5
export PATH=$ARM_TOOLCHAIN/bin:$PATH                                        # NOT Homebrew's arm-none-eabi-gcc: no newlib, cannot link
python3 -c "import serial; print(serial.__version__)" || python3 -m pip install pyserial
```

These are the defaults of `bench/measure.py` and the `Makefile`, so a shell that already has the
tools in those places works without them; the exports make it explicit. `bench/measure.py` sources
`$IDF_PATH/export.sh` itself for ESP32-S3 steps, so you do **not** run `export.sh` in your shell.
Tool versions the evidence is built with: `docs/ENVIRONMENT.md` (Arm GNU 15.3.rel1, pico-sdk 2.1.1,
picotool 2.3.1, ESP-IDF v5.5.5 with xtensa gcc 14.2.0).

Third-party sources the TFLM images need:

```sh
# RP2040 TFLM: pinned pico-tflmicro (bench/measure.py refuses any other revision unless --allow-unpinned)
[ -d .deps/pico-tflmicro ] || git clone https://github.com/raspberrypi/pico-tflmicro .deps/pico-tflmicro
git -C .deps/pico-tflmicro checkout dfea53b
git -C .deps/pico-tflmicro rev-parse --short HEAD                           # expect dfea53b
```

`.deps/pico-tflmicro` is gitignored and is the path `bench/measure.py` and the `Makefile` prefer over
`$HOME/pico-tflmicro` (already present on the measurement machine at `dfea53b`, `docs/ENVIRONMENT.md`).
ESP32-S3 TFLM downloads the managed component `espressif/esp-tflite-micro ~1.3.0` at the first
configure, so that first build needs network. If the ESP-IDF component cache is not writable (a
sandbox), point it somewhere that is: `export IDF_COMPONENT_CACHE_PATH=$TMPDIR/idf-component-cache`
(it is inherited by `idf.py`).

**Pre-flight, no board attached:**

```sh
make measure-selftest                                   # fake serial, a pty, command construction, log -> collect_static
make measure BOARD=rp2040 RUNTIME=mcugrad MODEL=mnist_cnn MEASURE_ARGS=--dry-run          # prints every command, touches nothing
make measure BOARD=esp32s3 RUNTIME=tflm_ref MODEL=mnist_cnn MEASURE_ARGS="--dry-run --tight-arena"
make sizes                                              # optional: rebuild every image and refresh results/sizes/**.size, no board
```

Commit your work first: `bench/measure.py` refuses to record evidence when `mcugrad/`, `firmware/`
or `bench/` have uncommitted changes (`--allow-dirty` overrides and is recorded in `meta`; prefer
committing). `results/` and `paper/` do not count.

## 3. H1: RP2040 (fills the 11 `rp2040` rows of `results/device.csv`)

**Setup.** Pico on USB, nothing else on the bus. `picotool load -f` flashes a running or blank board;
if `picotool` cannot find it, hold **BOOTSEL**, plug in, release, copy the `.uf2` to `/Volumes/RPI-RP2`
and rerun with `MEASURE_ARGS="--skip-build --skip-flash"` (the fallback `make measure` prints on a flash failure).

### 3.1 Commands

`make measure` builds, records `size -A`, flashes (`picotool load -f -x`), reboots the Pico so the
header is not lost (`picotool reboot -f`), captures to `MCUGRAD_DONE`, validates, writes the files and
runs `bench/collect_static.py`. The claim cells first (SPEC section 2: `mcugrad` vs `tflm_ref` vs
`tflm`, both models), then ablations and the second code generator:

```sh
# mcugrad, the claim cells
make measure BOARD=rp2040 RUNTIME=mcugrad  MODEL=mnist_cnn
make measure BOARD=rp2040 RUNTIME=mcugrad  MODEL=cifar_mobilenet
# TFLM reference kernels (legs L, A) and CMSIS-NN kernels (legs R, F), tight arena: two passes each
make measure BOARD=rp2040 RUNTIME=tflm_ref MODEL=mnist_cnn       MEASURE_ARGS=--tight-arena
make measure BOARD=rp2040 RUNTIME=tflm_ref MODEL=cifar_mobilenet MEASURE_ARGS=--tight-arena
make measure BOARD=rp2040 RUNTIME=tflm     MODEL=mnist_cnn       MEASURE_ARGS=--tight-arena
make measure BOARD=rp2040 RUNTIME=tflm     MODEL=cifar_mobilenet MEASURE_ARGS=--tight-arena
# ablation and coverage rows of the same compiler
make measure BOARD=rp2040 RUNTIME=mcugrad  MODEL=mnist_cnn_nofuse
make measure BOARD=rp2040 RUNTIME=mcugrad  MODEL=cifar_mobilenet_nofuse
make measure BOARD=rp2040 RUNTIME=mcugrad  MODEL=cifar_mobilenet_randinit
# second code generator (reported, not claimed)
make measure BOARD=rp2040 RUNTIME=onnx2c   MODEL=mnist_cnn
make measure BOARD=rp2040 RUNTIME=onnx2c   MODEL=cifar_mobilenet
```

That is 11 runs. `make measure-all BOARD=rp2040` iterates the same runtimes and models but
**without** `--tight-arena`, so use the list above for evidence. `--runs N` is not needed:
`BENCH_RUNS` is always passed explicitly (default 5; RP2040 `-DBENCH_RUNS=5`, a CMake cache variable,
never `CMAKE_C_FLAGS`). A different `N` must be used for every runtime and quoted.

### 3.2 What `--tight-arena` does (tflm and tflm_ref only)

TFLM's shipped arena is generous (`arena_capacity_bytes`), which would inflate its RAM in leg R.
`bench/measure.py` therefore runs two passes:

1. **Pass 1**: builds with the default arena, flashes, captures. The log goes to
   `results/logs/device/<runtime>/loose/rp2040_<model>.log`. It is **not evidence**:
   `bench/collect_static.py` never reads `loose/`. It supplies `arena_bytes` (what TFLM actually
   used, `interpreter.arena_used_bytes()`).
2. **Pass 2**: rebuilds with `-DMCUGRAD_TFLM_ARENA_BYTES=<arena_bytes rounded up to 16>`, flashes,
   captures. The run is rejected unless the log reports `arena_capacity_bytes` equal to that value
   and the same `arena_bytes`. Only this log and its `.size` are written to the normal paths
   (3.4); the pass-1 path is recorded in `meta.tight_arena`.

Expect about twice the capture time. The tight `static_ram_bytes` is what the paper compares.

### 3.3 What the console prints (the contract)

`make measure` echoes the lines as they arrive. Nothing prints while timing: after the four header
lines there is silence for as long as the whole run takes (3.5), then the rest arrives at once. The
Pico's output starts ~5 s after boot (`sleep_ms(2000)` in `firmware/rp2040/main.c` plus up to 3 s of
USB-connect wait). Key order of `mcugrad` and `onnx2c` images (`firmware/common/bench_main.c`);
`<int>` is an integer, `<hex8>` eight lowercase hex digits, no value is shown:

```
MCUGRAD_BEGIN
MCUGRAD_RESULT board=rp2040
MCUGRAD_RESULT model=<name>
MCUGRAD_RESULT quant=<str>
MCUGRAD_RESULT clock_hz=<int>
MCUGRAD_RESULT runs=<int>
MCUGRAD_RESULT n_images=<int>
MCUGRAD_RESULT correct=<int>
MCUGRAD_RESULT accuracy=<int>.<4 digits>
MCUGRAD_RESULT cycles_min=<int>            (also _mean, _max; RP2040: derived from the us timer, ignore)
MCUGRAD_RESULT cycles_run_medians=<int>,<int>,<int>,<int>,<int>
MCUGRAD_RESULT cycles_median=<int>
MCUGRAD_RESULT us_min=<int>                (also _mean, _max)
MCUGRAD_RESULT us_run_medians=<int>,<int>,<int>,<int>,<int>
MCUGRAD_RESULT us_median=<int>
MCUGRAD_RESULT arena_bytes=<int>
MCUGRAD_RESULT stack_high_water_bytes=<int>
MCUGRAD_RESULT static_ram_bytes=<int>
MCUGRAD_RESULT flash_bytes=<int>           (may be SEE_IDF_SIZE on ESP32-S3)
MCUGRAD_RESULT harness_version=<int>
MCUGRAD_RESULT marker_pin=GP15
MCUGRAD_RESULT clock_measured_khz=<int>
MCUGRAD_RESULT stack_infer_bytes=<int>
MCUGRAD_RESULT out_hash=<hex8>
MCUGRAD_RESULT out_hash_runs_equal=<0|1>
MCUGRAD_DONE
```

`tflm` / `tflm_ref` images (`firmware/tflm/common/tflm_main.cc`) differ in three places:
`MCUGRAD_RESULT runtime=tflm` right after `quant=`; `MCUGRAD_RESULT arena_capacity_bytes=<int>` right
after `arena_bytes=`; and `MCUGRAD_RESULT tflm_kernels=<optimized|reference>` as the last key before
`MCUGRAD_DONE`. The ESP32-S3 images also print `MCUGRAD_RESULT heap_free_bytes=<int>` once, before
`MCUGRAD_BEGIN`. Lines that make a log invalid: `MCUGRAD_ERROR ...` (TFLM: schema, missing op, arena
too small, I/O mismatch), `MCUGRAD_WARN stack overflowed below __StackBottom`, `MCUGRAD_ARGMAX`,
`EMU_CALIB_CCOUNT`, `Guru Meditation`, `panic`.

### 3.4 Files produced (per successful run)

| runtime | log | meta | size |
|---|---|---|---|
| mcugrad | `results/logs/device/rp2040_<model>.log` | `results/logs/device/rp2040_<model>.log.meta.json` | `results/sizes/rp2040_<model>.size` |
| tflm | `results/logs/device/tflm/rp2040_<model>.log` | `.../tflm/rp2040_<model>.log.meta.json` | `results/sizes/tflm/rp2040_<model>.size` |
| tflm_ref | `results/logs/device/tflm_ref/rp2040_<model>.log` | `.../tflm_ref/rp2040_<model>.log.meta.json` | `results/sizes/tflm_ref/rp2040_<model>.size` |
| onnx2c | `results/logs/device/onnx2c/rp2040_<model>.log` | `.../onnx2c/rp2040_<model>.log.meta.json` | `results/sizes/onnx2c/rp2040_<model>.size` |

`<model>` is the full name, `_nofuse` and `_randinit` included (`rp2040_mnist_cnn_nofuse.log`). The
three files are written together, only after a valid capture; an unchanged `.size` is left alone.
Extras: `<log>.prev` (the earlier log, copied before an overwrite; `--force` skips the copy),
`<runtime>/loose/` (tight-arena pass 1), `results/logs/device/failed/` (3.6). `bench/collect_static.py`
then rewrites `results/device.csv` and `make measure` prints that board/model's rows. `meta.json`
records git SHA and dirty flag, UTC time, host, port, build dir, compiler and tool versions,
`pico_tflmicro_rev`, `inputs_sha256`, `elf_sha256`, `log_sha256`, `opt_flags` (`-O`/`-DNDEBUG` per
translation unit from `compile_commands.json`), `bench_runs`, `tight_arena` and `checks` (3.6).

### 3.5 Time budget (a timeout budget, NOT a latency prediction)

From `docs/DESIGN.md` section 3.4: QEMU retired instructions per image (`results/emulated.csv`,
`instr_median`) x (n x 5 passes + warm-up) / clock, assuming IPC <= 1, so it is a **floor** on wall
time, not a forecast. `bench/measure.py` sets the capture timeout to 3 x that floor, at least 600 s,
and prints it (`capture: ... timeout Ns`); `tflm` (CMSIS-NN) and `onnx2c` have no emulated count and
get 3 h.

| model | runtime | floor, 5 passes (s) | DESIGN deadline = 3 x floor (s) |
|---|---|---|---|
| mnist_cnn | mcugrad | 109 | 330 (measure.py: 600 minimum) |
| mnist_cnn | tflm_ref | 398 | 1,200 |
| cifar_mobilenet | mcugrad | 258 | 780 |
| cifar_mobilenet | tflm_ref | 787 | 2,370 |

The four RP2040 claim cells sum to 1,552 s of floor; `--tight-arena` roughly doubles the `tflm_ref`
captures. If a run times out, rerun with `MEASURE_ARGS="--timeout <seconds>"`; a timeout is a
capture failure, not a data point. Builds add minutes each (not measured).

### 3.6 Validity gate and what to do when a run is rejected

The gate is validity only (SPEC rule 6). `bench/measure.py` rejects a capture, prints
`measure: error: ...`, exits non-zero, writes **nothing** to the evidence paths, and keeps the
partial text at `results/logs/device/failed/<UTC>_<board>_<runtime>_<model>.log`, when:

- there is no `MCUGRAD_BEGIN` (port opened after boot) or no `MCUGRAD_DONE` after the last one, the deadline passes, or the serial port fails mid-run;
- the log contains `MCUGRAD_ERROR`, `MCUGRAD_WARN`, `MCUGRAD_ARGMAX`, `EMU_CALIB_CCOUNT`, `Guru Meditation` or `panic`;
- `harness_version` is not 2, a required key is missing, or a TFLM log has no `tflm_kernels`;
- `board`, `model`, `quant` (the `MODEL_QUANT` of the header the image was built from), `runs`,
  `n_images` (the `TESTSET_N` of `firmware/generated/<model>/testset.h`) or `clock_hz` (125000000 on
  RP2040, 240000000 on ESP32-S3) differ from the request; a `runtime=` key appears in a non-TFLM log;
  `tflm_kernels` is the wrong flavour; or, with `--tight-arena`, pass 2 does not report the requested capacity.

Before building it also refuses: a dirty `mcugrad/ firmware/ bench/` tree (`--allow-dirty`); a
pico-tflmicro checkout not at `dfea53b` (`--allow-unpinned`); with `--skip-build`, an ELF older than
its sources or whose `CMakeCache.txt` disagrees with the request (`--force-stale`). Every override is
written into `meta`.

| symptom | action |
|---|---|
| `no MCUGRAD_BEGIN` / header lost | rerun; measure.py reboots the Pico (`picotool reboot -f`) and flushes the input buffer after opening the port |
| `no serial port found` / `N candidates` | replug, or add `PORT=/dev/cu.usbmodemXXXX` |
| `picotool` cannot see the board | BOOTSEL fallback (start of section 3) |
| `MCUGRAD_WARN stack overflowed` | the stack region is too small; enlarging `PICO_STACK_SIZE` changes every runtime and invalidates the earlier rows. Stop and decide before touching it |
| `MCUGRAD_ERROR arena too small` / `missing op` | read the `failed/` log; do not work around it by editing the model |
| timeout | `--timeout`; check the board is not stuck (reset it) |
| `harness_version ... need 2` | the image predates the harness freeze: rebuild without `--skip-build` |

Result checks are **recorded, never gating**, in `meta.checks` (`pass|fail|warn|skip`):
`correct_vs_host` (host count: `mnist_cnn` 982 of 1000, `cifar_mobilenet` 333 of 400, from
`results/emulated.csv`; `correct` is compared, not the 4-decimal accuracy), `out_hash_vs_host`
(`skip` while the host logs in `results/logs/host/` carry no `out_hash`), `out_hash_runs_equal`,
`run_spread` (warn at >= 2 %) and `clock_measured` (`clock_measured_khz` within 1 % of `clock_hz`). A
`fail` is a result to explain in the paper, not a reason to rerun until it passes.

### 3.7 After H1

```sh
python3 bench/collect_static.py        # make measure already ran it; idempotent
make -C paper tables                   # regenerates paper/tables/*.tex including numbers.tex
grep -c 'todo{MEASURE}' paper/tables/numbers.tex
```

Macros that change from `\todo{MEASURE}`: all `\DevRp*` (for example `\DevRpMcugradMnistCnnUsMedian`,
`\DevRpTflmRefCifarMobilenetUsMedian`, and the `...Acc`, `...StackBytes`, `...ClockMhz`, `...Correct`,
`...OutHash`, `...RunSpreadPct`, `...StackInferBytes`, `...ClockMeasuredMhz` fields; `...ArenaKb` for the
`tflm` rows), `\DevPeakRamRp*`, `\DevLatRatioRp*`, `\DevClaimRp<Model>{L,R,A}` and
`\DevTflmOptOutputDiffersRp<Model>`, plus `paper/tables/device.tex`, `device_latency.tex`,
`device_memory.tex`. `\DevClaimOverall` stays `\todo{MEASURE}` until the ESP32-S3 legs are in too.
(`\DevRp...CyclesMedian` does not exist, by design.)

## 4. H2: ESP32-S3 (fills the 11 `esp32s3` rows)

**Setup.** DevKitC-1 (>= 4 MB flash) on USB, the **UART** connector; everything else as in 3.
`bench/measure.py` looks for `cu.usbserial*`, `cu.wchusbserial*`, `cu.SLAB*`, `cu.usbmodem*`; if the only
candidate is a `cu.usbmodem*` it warns that this is the native USB-JTAG port, on which these images
print nothing. `ls /dev/cu.*` and pass `PORT=` when several show up. Each build is
`idf.py ... set-target esp32s3 build` in its own directory (`firmware/esp32s3/build-<model>`,
`firmware/tflm/esp32s3/build-<model>` and `buildref-<model>`, `firmware/onnx2c/esp32s3/build-<model>`);
`set-target` wipes the directory first, so a stale configuration cannot leak in. Flashing is
`idf.py -p <port> flash`; the port is then opened and an RTS pulse resets the chip so the header is
not lost.

**Flags (you do nothing).** `firmware/esp32s3/sdkconfig.defaults` carries `CONFIG_COMPILER_OPTIMIZATION_PERF=y`
and `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y` (`-DNDEBUG`), and the mcugrad / onnx2c
components add `-O3`, matching the TFLM component's own `-O3` and the RP2040 Release build (DECISIONS
item 1). Also set there: 240 MHz, main-task stack 16384 B pinned to CPU0, task watchdogs off, console
UART at 115200, 4 MB flash and the 3 MB partition table. `meta.opt_flags` records the level per
translation unit; a mismatch within the board is a footnote, not a discard.

### 4.1 Commands

```sh
PORT=/dev/cu.usbserial-XXXX            # the UART port; drop PORT=$PORT below if only one cu.* device exists

make measure BOARD=esp32s3 RUNTIME=mcugrad  MODEL=mnist_cnn       PORT=$PORT
make measure BOARD=esp32s3 RUNTIME=mcugrad  MODEL=cifar_mobilenet PORT=$PORT
make measure BOARD=esp32s3 RUNTIME=tflm_ref MODEL=mnist_cnn       PORT=$PORT MEASURE_ARGS=--tight-arena
make measure BOARD=esp32s3 RUNTIME=tflm_ref MODEL=cifar_mobilenet PORT=$PORT MEASURE_ARGS=--tight-arena
make measure BOARD=esp32s3 RUNTIME=tflm     MODEL=mnist_cnn       PORT=$PORT MEASURE_ARGS=--tight-arena
make measure BOARD=esp32s3 RUNTIME=tflm     MODEL=cifar_mobilenet PORT=$PORT MEASURE_ARGS=--tight-arena
make measure BOARD=esp32s3 RUNTIME=mcugrad  MODEL=mnist_cnn_nofuse         PORT=$PORT
make measure BOARD=esp32s3 RUNTIME=mcugrad  MODEL=cifar_mobilenet_nofuse   PORT=$PORT
make measure BOARD=esp32s3 RUNTIME=mcugrad  MODEL=cifar_mobilenet_randinit PORT=$PORT
make measure BOARD=esp32s3 RUNTIME=onnx2c   MODEL=mnist_cnn       PORT=$PORT
make measure BOARD=esp32s3 RUNTIME=onnx2c   MODEL=cifar_mobilenet PORT=$PORT
```

`--tight-arena` is handled by `bench/measure.py`: pass 2 rebuilds with
`-DMCUGRAD_EXTRA_DEFS="BENCH_RUNS=5;TFLM_ARENA_BYTES=<n>"` (you never type it; on this board
`BENCH_RUNS` also travels through `MCUGRAD_EXTRA_DEFS`). Pass 1 lands in
`results/logs/device/<runtime>/loose/esp32s3_<model>.log` (not evidence), pass 2 on the normal paths,
exactly as in 3.2 and 3.4 with `esp32s3` for `rp2040`.

### 4.2 Console contract, files, budget, gate

Same key list as 3.3 with `board=esp32s3`, `marker_pin=GPIO4`, `clock_hz` 240000000, and:
`heap_free_bytes` before `MCUGRAD_BEGIN`; `cycles_*` are real CPU cycles (Xtensa `CCOUNT`;
`CyclesMedian` macros exist for this board only); `flash_bytes` may be `SEE_IDF_SIZE` (fine, the value
comes from the `.size` file); `clock_measured_khz` is the clock tree's own configured frequency, not
an independent counter. The header appears ~0.5 s after the reset (`vTaskDelay(500 ms)` in
`firmware/esp32s3/main/main.c`). Files: the table in 3.4 with `esp32s3_<model>`. Gate and failure
table: 3.6. Port problems here are mostly the USB-JTAG-vs-UART mix-up above; a
`MCUGRAD_WARN` stack overflow would mean the 16384 B main-task stack is too small.

| model | runtime | floor, 5 passes (s) | DESIGN deadline = 3 x floor (s) |
|---|---|---|---|
| mnist_cnn | mcugrad | 60 | 190 (measure.py: 600 minimum) |
| mnist_cnn | tflm_ref | 506 | 1,520 |
| cifar_mobilenet | mcugrad | 159 | 480 |
| cifar_mobilenet | tflm_ref | 1,189 | 3,570 |

(`docs/DESIGN.md` section 3.4; budgets, not predictions. `tflm` and `onnx2c`: 3 h timeout.) The four
ESP32-S3 claim cells sum to 1,914 s of floor; with the RP2040 cells and the doubled `tflm_ref` captures
plan an evening, not an hour.

### 4.3 After H2

```sh
python3 bench/collect_static.py
make -C paper tables
grep 'DevClaim' paper/tables/numbers.tex
```

Everything in 3.7 for `\DevEsp*`, `\DevPeakRamEsp*`, `\DevLatRatioEsp*`, `\DevClaimEsp<Model>{L,R,A}`,
plus `\DevEsp<Runtime><Model>CyclesMedian`. With both boards in, `\DevClaimOverall` becomes `holds`,
`refuted` or `inconclusive` (any refuted leg wins; `holds` needs all 16 legs;
`\DevClaimLegsHolds/Refuted/Inconclusive/Pending` count them). If the ESP32-S3 `.size` files changed
(the `-O3`/`NDEBUG` rebuild), `python3 bench/collect_linkmap.py` (`make sizes` runs it) refreshes
`results/sizes/linkmap.csv`; review the F verdicts in the diff.

## 5. H3: energy per inference (the instrument part)

Procedure, equipment, wiring, instrument settings and raw formats: **`docs/ENERGY_PROCEDURE.md`**
(follow it; this section lists the work and the commands). Energy is integrated over the marker-high
windows (`bench_mark()`: GP15 / GPIO4 high just before the timer start, low just after the stop, timed
passes only), so a clean capture holds exactly `n x runs` windows (`n` is 1000 for `mnist_cnn`, 400 for
`cifar_mobilenet`; `runs` 5). Fused models only (no `_nofuse`, no `randinit`): 4 runtimes x 2 models x
2 boards = **16 rows**:

| board | runtime | models |
|---|---|---|
| rp2040 | mcugrad, tflm, tflm_ref, onnx2c | mnist_cnn, cifar_mobilenet |
| esp32s3 | mcugrad, tflm, tflm_ref, onnx2c | mnist_cnn, cifar_mobilenet |

Per row, in this order (board unpowered while wiring):

1. Flash the image you measured in H1/H2 (its build directory still holds the evidence build; for
   `tflm` / `tflm_ref` that is the tight-arena pass 2). Programming needs USB; do it, then unplug.
   ```sh
   # RP2040: firmware/rp2040/build-<model>, firmware/tflm/rp2040/{build,buildref}-<model>, firmware/onnx2c/rp2040/build-<model>
   picotool load -f -x firmware/rp2040/build-mnist_cnn/mcugrad_bench.uf2
   # ESP32-S3 (mcugrad shown; tflm: firmware/tflm/esp32s3 and buildref-<model> for tflm_ref; onnx2c: firmware/onnx2c/esp32s3)
   bash -c '. "$IDF_PATH/export.sh" >/dev/null && idf.py -C firmware/esp32s3 -B firmware/esp32s3/build-mnist_cnn -DSDKCONFIG=$PWD/firmware/esp32s3/build-mnist_cnn/sdkconfig -p /dev/cu.usbserial-XXXX flash'
   git rev-parse --short HEAD        # the commit you pass as --commit
   ```
2. Open the console on the UART adapter first, logging to `results/logs/energy/<board>_<runtime>_<model>.serial.log`:
   ```sh
   mkdir -p results/logs/energy
   python3 -m serial.tools.miniterm /dev/cu.usbserial-XXXX 115200 | tee results/logs/energy/rp2040_mcugrad_mnist_cnn.serial.log
   ```
3. Start the instrument capture, then power the board; wait for `MCUGRAD_DONE` in the serial log;
   stop the capture; export the raw CSV to `results/logs/energy/<board>_<runtime>_<model>.csv`.
4. Read `us_median` from the serial log, then ingest (look first with `--dry-run`):
   ```sh
   python3 bench/energy.py --board rp2040 --runtime mcugrad --model mnist_cnn \
       --raw results/logs/energy/rp2040_mcugrad_mnist_cnn.csv --instrument ppk2 \
       --supply-v 3.3 --expect-n 1000 --expect-runs 5 --us-median <us_median from the serial log> \
       --commit <short sha from step 1> --dry-run
   # the same without --dry-run writes the row to results/energy.csv and <raw>.summary.json
   ```
   `--instrument joulescope` for a Joulescope; `--expect-n 400` for `cifar_mobilenet`.

Raw files per row: `results/logs/energy/<board>_<runtime>_<model>.csv` (the instrument export, can
be hundreds of MB: decide before committing), `results/logs/energy/<board>_<runtime>_<model>.serial.log`,
and the script's `<raw>.summary.json`. The `ppk2` and `joulescope` parsers are **unverified against
a real export**: on the first capture use `--dry-run`; if the header is refused, convert the file to
`--format generic` (`t_s,i_a[,v_v],marker`) and say so in the run note.

**Cross-checks against the same session's serial log** (the script enforces the first, warns on the second):

- window count == `n x runs` (the script writes nothing otherwise);
- median window width within 1 % of the serial `us_median` (`--us-median`);
- the serial `accuracy` / `correct` equal the committed `device.csv` row of that image (H1/H2);
- `power_mw_mean` plausible against the instrument's own average over the active period.

Do not subtract idle power from the headline figure; idle power (>= 10 s, marker low, after
`MCUGRAD_DONE`) is reported separately in the table template at the end of `docs/ENERGY_PROCEDURE.md`.
After ingesting, `make -C paper tables` fills `\Energy<Rp|Esp><Runtime><Model>{Uj,Mw}`.

## 6. After measuring

```sh
make test                      # whole suite, long-running
make reproduce                 # paper tables + figures (needs matplotlib) + doc-number check
git status --short results paper
```

`make reproduce` regenerates every table, macro and figure from `results/*.csv` and fails if the
figures cannot be built. The verdict macros recompute: `\DevClaimRp...`, `\DevClaimEsp...`,
`\DevClaimOverall`. Whatever they read, the paper states it plainly (SPEC section 2: energy and the
vendor-optimised `tflm` latency are reported, not claimed; ESP-NN is likely faster than scalar C on the
LX7 and the paper must say so if it is).

**Commit** (conventional messages, no attribution lines), evidence first so it is reviewable on its own:

```sh
git add results/logs/device results/sizes results/device.csv
git add -f results/logs/energy results/energy.csv      # only if you ran H3
git commit -m "bench(device): on-device logs, meta and sizes from <board>, <date>"
git add paper/tables
git commit -m "docs(paper): regenerate device tables and verdict macros from the new logs"
```

That includes each `.log`, `.log.meta.json`, `loose/` (pass 1 is referenced by `meta.tight_arena`) and
the updated `.size` files. Leave out `failed/` and `*.prev` unless you want the history (nothing reads
them). **Never edit `results/device.csv`, `results/energy.csv` or `paper/tables/numbers.tex` by hand.**
A wrong cell is fixed by removing its cause and rerunning `make measure` (the old log becomes `.prev`)
or, for a stale derived table, by rerunning `bench/collect_static.py` / `make -C paper tables`.

## 7. Known limitations: expect these

- **RP2040 cycles are not cycles.** The Cortex-M0+ has no DWT; `cycles_*` is `time_us_64() x MHz`, a
  multiple of 125. `us_median` is the latency; `cycles_median` is printed and stored but no RP2040
  `CyclesMedian` macro exists. ESP32-S3 cycles are the real `CCOUNT`.
- **Stack numbers are not comparable across boards.** RP2040: a 4 KB region (`PICO_STACK_SIZE=0x1000`)
  painted at boot and repainted before the warm-up (`stack_infer_bytes`); it includes USB/IRQ frames
  and over-reports by a margin equally for every runtime. ESP32-S3: the FreeRTOS high-water mark of
  the main task only, ISRs run elsewhere. Compare runtimes within a board, never across.
- **Interrupts run during timing**: USB CDC and UART stdio on the Pico, the FreeRTOS tick on the
  ESP32-S3. The effect is proportional for every runtime (same `main.c`, same stdio config);
  `run_spread` and the per-pass `us_min/_mean/_max` expose it. Do not touch the port during a run.
- **Static RAM includes harness buffers** (`s_cycles`, `s_us`, `TESTSET_N x 8` B: 8,000 B for MNIST,
  3,200 B for CIFAR) in every runtime; the paper reports RAM next to the linker-map platform group.
- **TFLM's input copy is inside the timer**, so both runtimes time flash input to logits (DECISIONS item 13).
- **ESP-NN will probably beat scalar C on the LX7** (SIMD kernels, `docs/PRIOR_ART.md`); the claim is
  scoped to TFLM's reference kernels for exactly that reason. A `tflm` latency win is not a refutation
  and this is not a claim that it will or will not happen.
- **A 2 MB ESP32-S3 module does not fit** (3 MB partition, 4 MB flash assumed).
- **The ppk2 / joulescope energy parsers are unchecked** against real exports (section 5); an
  `n x runs` window count that does not match is a wiring or marker-pin problem, not a rounding one.
- **onnx2c runs soft-float on the FPU-less M0+**: expect it to be slow; its timeout is 3 h.
- `out_hash_vs_host` shows `skip` until the host logs in `results/logs/host/` carry an `out_hash`;
  leg A (mcugrad against `tflm_ref`) does not depend on it.
