# Measurement path: architecture, budgets, risks, test plan

Status: design only (nothing here is measured); `docs/SPEC.md` is authoritative and this file follows it
(DECISIONS 2026-10-10 "Plan attack outcomes"). Scope: from a firmware `printf` on a real board to a `\Macro` in
`paper/main.tex`. Every number is read from the file named next to it; cells stay `PENDING DEVICE` until a board
produces a log.

**Claim under test.** On an RP2040 (Cortex-M0+, 125 MHz) and an ESP32-S3 (LX7, 240 MHz), same int8
`mnist_cnn` and `cifar_mobilenet`, same flash-resident test images, same compiler flags: mcugrad's
generated C99 has (L) lower median per-inference latency than TFLM with reference kernels (`tflm_ref`),
(R) lower peak RAM (`static_ram_bytes + stack_bytes`, TFLM arena right-sized on device) and (F) lower
model+runtime flash (linker map, `paper/tables/linkmap.tex`) than `tflm_ref` **and** `tflm` (CMSIS-NN / ESP-NN), at
(A) identical output (`correct` and `out_hash`) against the reference kernels. `tflm` latency and `onnx2c` are
reported, not claimed.

## 1. Architecture

```
 board                                                host (macOS)                                   paper
 firmware/common/bench_main.c      (mcugrad, onnx2c)
 firmware/tflm/common/tflm_main.cc (tflm, tflm_ref)     bench_print = vprintf
   RP2040: USB CDC + UART0 | ESP32-S3: console UART0, 115200 | GPIO marker (`marker_pin`) high while timing
   | "MCUGRAD_RESULT key=value\n" ... "MCUGRAD_DONE\n"                               (contract A, 2.2)
   v
 bench/measure.py (new): preflight -> build -> size -> flash -> capture (pyserial) -> validate (validity only)
   |--> results/sizes/[<rt>/]<board>_<model>[_nofuse].size        sysv `size -A <elf>`      (B)
   |--> results/logs/device/[<rt>/]<board>_<model>[_nofuse].log   raw bytes, verbatim       (C)
   '--> results/logs/device/[<rt>/]<board>_<model>[_nofuse].meta.json                      (D, 2.3)
        <rt> = "" for mcugrad, else tflm | tflm_ref | onnx2c;  stem = collect_static.size_stem()
   v
 firmware/parse_uart.py  parse(): MCUGRAD_RESULT\s+(\w+)=(\S+), last run wins, exit if no MCUGRAD_DONE
   v
 bench/collect_static.py row(): FROM_LOG {n<-n_images, acc<-accuracy, cycles_median, us_median,
   |   stack_bytes<-stack_high_water_bytes, clock_hz}; arena_bytes from the log for tflm*;
   |   flash/static RAM from the .size (log is fallback only); missing -> "PENDING DEVICE"
   v
 results/device.csv  board,runtime,model,quant,fusion,planner,n,acc,cycles_median,us_median,        (E)
   |   arena_bytes,static_ram_bytes,flash_bytes,stack_bytes,clock_hz   (schema.md, unchanged;
   |   per-run medians / `correct` / `out_hash` / `runs` stay in the .log, re-read through parse_uart)
   |    results/emulated.csv (QEMU) never joins device.csv, only Emu* macros
   |    results/energy.csv <- bench/energy.py <- instrument raw export (2.4) --+
   v                                                                          v
 bench/make_tables.py: device(), device_latency(), device_memory(), extra_numbers(), + Dev*/Energy*/DevClaim* (M5b)
   |   any macro with a PENDING DEVICE input prints \todo{MEASURE}; flash legs read paper/tables/linkmap.tex
   v
 paper/tables/{device,device_latency,device_memory}.tex, paper/tables/numbers.tex (\newcommand{\Name}{v})
   v   \input{tables/numbers} (paper/main.tex l.16)  ->  \DevRpMcugradMnistCnnUsMedian ...
```

Contracts: A = one `MCUGRAD_RESULT <key>=<value>` per line, ASCII: integers, `0.xxxx` accuracy, `a,b,c,d,e`
run medians; plus `MCUGRAD_BEGIN/DONE/ERROR/WARN`. B = `size -A` verbatim, rows with addr != 0 only
(`parse_size`). C = the log is evidence: never edited, never regenerated from a CSV. D = provenance.
E = `results/schema.md`. **Macro naming** (implemented `camel()` convention, digits spelled out, appended once to
`numbers.tex`): `\Dev<Rp|Esp><Mcugrad|Tflm|TflmRef|OnnxTwoc><CamelModel><Field>`, Field in `UsMedian|MsMedian|
CyclesMedian|Acc|N|StackBytes|ClockMhz|ArenaKb|StaticRamKb|FlashKb`. `CyclesMedian` exists for ESP32-S3 only: RP2040
cycles are derived from the microsecond timer and not emitted. Also `\DevLatRatio<Board><Baseline><Model>`,
`\DevPeakRam...`, `\Energy<Board><Runtime><Model>{Uj,Mw}`, and (scheduled, M5b) `\DevClaim<Board><Model><Leg>`
(Leg `L|R|F|A`; `holds|refuted|inconclusive|\todo{MEASURE}`), `\Dev...Correct`, `\Dev...RunSpreadPct`.
Emulation keeps `Emu*`.

## 2. Interfaces

### 2.1 `bench/measure.py` and `make measure`

```
python3 bench/measure.py --board {rp2040,esp32s3} --runtime {mcugrad,tflm,tflm_ref,onnx2c}
    --model {mnist_cnn,cifar_mobilenet,...} [--fusion {on,off}] [--port DEV] [--baud 115200]
    [--benchruns 5] [--timeout SEC] [--boot-wait 30] [--console {uart,usb-jtag}] [--tight-arena]
    [--skip-build] [--skip-flash] [--capture-only LOG] [--force] [--dry-run] [--selftest]
make measure BOARD=rp2040 RUNTIME=tflm_ref MODEL=mnist_cnn [PORT=...]     # wrapper, same flags
```
Steps: (1) preflight: env from the runbook (`ARM_TOOLCHAIN`, `PICO_SDK_PATH`, `PICOTOOL_DIR`, `IDF_PATH`), pins
(section 4), one board on the bus; (2) build with the exact commands of `docs/DEVICE_RUNBOOK.md` sections 3-4;
(3) `size -A` to the `.size` path; (4) flash (`picotool load -f` + `reboot`; `idf.py flash`); (5) open the port,
wait for `MCUGRAD_BEGIN` (`--boot-wait`), capture until `MCUGRAD_DONE`. Trailer (v2, appended before `MCUGRAD_DONE`, in this order): `harness_version=2`, `marker_pin` (GP15 / GPIO4 / none), `clock_measured_khz` (RP2040 `frequency_count_khz`; ESP32-S3 CCOUNT against `esp_timer` over 100 ms), `stack_infer_bytes` (repainted before the warm-up, read after the loop, before any print), `out_hash` (FNV-1a 32-bit, 8 lowercase hex digits, over every output byte of every pass, outside the timer, same function in `host_main.c`), `out_hash_runs_equal`. Readers (`parse_uart`, `collect_static`, `measure.py`) key on names, not positions, `MCUGRAD_ERROR` or the deadline (3.4 table
x3 unless `--timeout`); (6) validate (6.3, validity only; result checks go to `meta.checks`); (6b) `--tight-arena` (`tflm`, `tflm_ref`): read
`arena_bytes` from the first capture, rebuild with it 16-byte aligned, recapture; only the second log and `.size` are
evidence and they take the normal paths, pass 1 is recorded in `meta.tight_arena`; (7) write `<stem>.log.part`, rename on success; an existing log needs
`--force` and is renamed `<stem>.<utc>.old` (collect_static reads exact names only); (8) run
`bench/collect_static.py`; `make_tables.py` stays a separate step. A capture that fails validity (no BEGIN/DONE,
ERROR/WARN, wrong board/model/clock) goes to `results/logs/device/failed/<stem>.<utc>.log`, never the evidence
path; nothing is moved there for a result reason. Exit codes: 0 ok, 2 build, 3 flash,
4 no/ambiguous port, 5 no BEGIN / deadline, 6 `MCUGRAD_ERROR`, 7 validation, 8 preflight refused (pin
mismatch, flash < 4 MB). A deadline is a capture failure, not a data point.

### 2.2 Serial contract (from `firmware/common/bench_main.c`; `*` = tflm only, `firmware/tflm/common/tflm_main.cc`)

`MCUGRAD_BEGIN`; `board`, `model`, `quant`, `runtime=tflm`*, `tflm_kernels`*, `clock_hz`; (silence: nothing prints inside the timed region); `runs`, `n_images`, `correct`, `accuracy` (`%lu.%04lu`); for key in `cycles`, `us`: `<key>_min`, `_mean`, `_max` (last pass), `_run_medians` (`a,b,c,d,e`), `_median` (RP2040 `cycles` are derived from the µs timer and `make_tables.py` emits no RP2040 `CyclesMedian` macro); `arena_bytes`,
`arena_capacity_bytes`*, `stack_infer_bytes` (stack repainted before the warm-up, read right after the loop before any
print), `stack_high_water_bytes` (whole boot, kept for R), `static_ram_bytes`, `flash_bytes` (number or `SEE_IDF_SIZE`);
`MCUGRAD_DONE`. ESP32-S3 also prints `heap_free_bytes`
before `MCUGRAD_BEGIN`. Optional `MCUGRAD_WARN stack overflowed below __StackBottom` (RP2040) invalidates the run.
Lines that mark a log as **not a device log**: `MCUGRAD_ARGMAX` (`BENCH_DUMP_ARGMAX`), `EMU_CALIB_CCOUNT`.

### 2.3 `<stem>.meta.json`

`schema`=1; `board`, `runtime`, `model`, `fusion`, `bench_runs`; `git_sha`, `git_dirty`; `toolchain`
{`cc` (`--version` line), `cmake`, `pico_sdk` | `idf`, `picotool` | `esptool`}; `third_party` {`pico_tflmicro_rev`,
`esp_tflite_micro`, `esp_nn` (from `dependencies.lock`)}; `flags` {per TU `model`, `testset`, `tflm_kernel`: `-O` level,
`-mcpu`/`-mlongcalls`, defines, from `compile_commands.json`}; `inputs_sha256` {`testset_c`, `model_c` | `tflite`, `elf`};
`port` {`device`, `vid_pid`, `serial_number`, `baud`, `console`, and the console/port topology: USB CDC + UART stdio
both on, FreeRTOS tick on}; `tight_arena` {`pass1_arena_bytes`, `final_arena_bytes`, `rebuilt`} (tflm*);
`flash_size_detected` (ESP32-S3); `t_start_utc`,
`t_end_utc`, `deadline_s`, `timed_out`, `bytes_captured`, `log_sha256`; `host` {`platform`, `python`, `pyserial`};
`checks` {name: pass|fail|warn + detail}.

### 2.4 Where energy enters

Not over serial and never typed. The firmware drives a GPIO marker (`bench_mark(int)`: RP2040 GP15, ESP32-S3 GPIO4;
no-op on host/QEMU; pin printed as `marker_pin`), high just before the timer start and low just after the stop on
timed passes only. The user records supply current and the marker with a bench instrument and saves the raw export
under `results/logs/energy/`; `bench/energy.py` integrates it over the marker-high windows and writes
`results/energy.csv` (procedure: `docs/ENERGY_PROCEDURE.md`, `HARDWARE_TODO.md`). There are no typed columns: energy
per inference and mean power come only from that script, and make_tables rejects a row whose window count differs
from `n*runs` of the matching device log or whose mean window differs by > 10 % from that log's `us_mean` (an
independent check of the board timer). Missing row -> `\todo{MEASURE}`. Energy is reported, not part of the claim.
`results/schema.md` gains an `energy.csv` section.

## 3. Budgets

### 3.1 Flash

| quantity | value | source |
|---|---|---|
| RP2040 flash | 2 MB = 2,097,152 B | `docs/DEVICE_RUNBOOK.md` section 0 (Pico); QEMU machine `microbit+2MB/264KB` in `results/emulated.csv` |
| ESP32-S3 `factory` partition | 0x300000 = 3,145,728 B at 0x10000; table ends 0x310000 = 3,211,264 B; module >= `CONFIG_ESPTOOLPY_FLASHSIZE_4MB` = 4,194,304 B | `firmware/esp32s3/partitions.csv` (diff-identical in `firmware/tflm/esp32s3/`), `sdkconfig.defaults` |
| largest image today | `tflm` cifar_mobilenet: 1,456,800 B (rp2040), 1,597,003 B (esp32s3) | `results/device.csv` `flash_bytes` |
| test sets | `mnist_cnn` 1000 x (784+1) = 785,000 B; `cifar_mobilenet` 400 x (3072+1) = 1,229,200 B; `_randinit` 200 = 614,600 B | `TESTSET_N` in `firmware/generated/*/testset.h`, `MODEL_INPUT_BYTES` in `*/model.h`; `testset_bytes()` in `bench/make_tables.py` |

Flash is a link-time bound (`ld: region FLASH overflowed`, `results/MILESTONE_7.md`), so a size problem fails at
build, not at capture. Headroom is 640,352 B (30.5 %) on RP2040 and 1,548,725 B (49.2 %) in the partition for the
largest image; `n` stays 400 for every runtime.

### 3.2 RAM and stack

| quantity | value | source |
|---|---|---|
| RP2040 stack painted | `PICO_STACK_SIZE=0x1000` = 4,096 B (all SCRATCH_Y); paint stops 128 B below `main`'s frame | `firmware/rp2040/CMakeLists.txt`, `firmware/rp2040/main.c` |
| ESP32-S3 main-task stack | `CONFIG_ESP_MAIN_TASK_STACK_SIZE=16384` B; FreeRTOS 0xA5 fill, `uxTaskGetStackHighWaterMark` in bytes | `firmware/esp32s3/sdkconfig.defaults`, `firmware/esp32s3/main/main.c` |
| emulated stack (not device values) | ARM mcugrad 560-604 B, TFLM 1,128 B; Xtensa mcugrad 1,528 B, TFLM 2,128 B (27.5 % of 4,096; 13.0 % of 16,384) | `results/emulated.csv` `stack_bytes` |
| static RAM (link) | rp2040 mnist/cifar: mcugrad 23,880/31,720, tflm_ref 66,468/112,228; esp32s3: mcugrad 29,956/37,796, tflm_ref 69,852/115,612 (TFLM figures carry the shipped generous arena) | `results/device.csv` |
| harness buffers in static RAM | `s_cycles` and `s_us`, `TESTSET_N * 8` B: 8,000 B (mnist), 3,200 B (cifar), in every runtime's number | `firmware/common/bench_main.c`, `TESTSET_N` in `firmware/generated/*/testset.h` |
| TFLM arena, host-measured tight | rp2040 mnist: 10,368 B, static RAM 29,160 B (shipped 66,536) | `results/MILESTONE_8.md:276` |

**Why R needs hardware.** Against the shipped generous arena R looks decided even with a full stack region for
mcugrad (RP2040 mnist 23,880 + 4,096 = 27,976 < 66,468). That is not the compared quantity: R is judged with TFLM's
arena right-sized on the device (`make measure --tight-arena`, two passes, 2.1), and then the margin is small: RP2040
mnist, mcugrad worst case 27,976 against the host-measured tight `tflm` static RAM alone, 29,160
(`results/MILESTONE_8.md:276`), leaves ~1.2 KB (1,184 B) before TFLM's own stack. The device `arena_bytes` may differ from the host figure (32-bit pointers shrink TFLM's metadata), so the
stack run and the second pass can each flip R; no cell is pre-decided, and tight figures for the other cells do not
exist yet (PENDING until pass 1). Leg F is judged on the linker-map model+runtime split, not total `flash_bytes`.
Heap is outside the peak-RAM definition (only ESP32-S3 prints `heap_free_bytes`, once). On RP2040 the unpainted top
(>= 128 B + `main`'s frame) counts as used: `stack_bytes` is over-reported equally for every runtime (one `main.c`).

### 3.3 Timer

`us_median` (RP2040 1 MHz timer, 1 us steps; ESP `esp_timer`) is the primary latency. RP2040 cycles would be
`time_us_64()*125`, 125-cycle steps (the M0+ has no DWT), so harness v2 does not emit them and no RP2040
`CyclesMedian` macro exists; `cycles_median` is ESP32-S3 only.

### 3.4 Serial-capture time budget (a timeout budget, NOT a latency prediction)

Inputs: `instr_median` per image from `results/emulated.csv` (QEMU: retired instructions; Xtensa
`insn=25xCCOUNT@icount0`), `n` images, `BENCH_RUNS=5` passes plus one untimed warm-up image, clocks 125 / 240 MHz.
**Assumption: IPC <= 1** (single-issue in-order M0+ and LX7). That makes `instr/f` a *floor* on wall time, not a
ceiling, so the deadline is floor x 3, a guessed CPI cap (M0+: loads/stores and taken branches cost 2 cycles,
`results/notes/emulation.md` "Fidelity limits", plus XIP cache misses QEMU does not model). The 3 is an assumption;
`--timeout` overrides it and a tripped deadline is retried once at 2x. The firmware prints nothing while timing, so an
idle-line timeout is impossible: only this deadline works.

| board | model | runtime | instr/image | floor, 5 passes (s) | deadline = 3x floor (s) |
|---|---|---|---|---|---|
| rp2040 | mnist_cnn | mcugrad | 2,732,632 | 109 | 330 |
| rp2040 | mnist_cnn | tflm_ref | 9,951,694 | 398 | 1,200 |
| rp2040 | cifar_mobilenet | mcugrad | 16,101,414 | 258 | 780 |
| rp2040 | cifar_mobilenet | tflm_ref | 49,151,339 | 787 | 2,370 |
| esp32s3 | mnist_cnn | mcugrad | 2,889,975 | 60 | 190 |
| esp32s3 | mnist_cnn | tflm_ref | 24,290,625 | 506 | 1,520 |
| esp32s3 | cifar_mobilenet | mcugrad | 19,031,475 | 159 | 480 |
| esp32s3 | cifar_mobilenet | tflm_ref | 142,616,525 | 1,189 | 3,570 |

floor = `instr * (n*5 + 1) / f`. The eight claim cells sum to 3,466 s (58 min) of floor and 10,397 s (2.9 h) of
deadlines. `tflm` (optimized) has no emulated row; assumed <= its `tflm_ref` count, so it reuses that deadline
(unverified). `onnx2c` has no count and runs soft-float on the FPU-less M0+: default `--timeout 3600`, likely to need
more. `--tight-arena` doubles the `tflm*` capture time. Add boot-to-BEGIN: RP2040 up to 3 s USB-connect wait + 2 s
`sleep_ms` (`firmware/rp2040/main.c`); ESP32-S3 500 ms. The result block (< 3 KB) takes < 0.3 s at 115200 baud. A
plausibility check, not a model: for `mcugrad` and `tflm_ref`, `us_median` below 0.5 x (instr/f) is a WARN (the floor
is soft: QEMU uses libgcc, the Pico hardware divide / ROM wrappers).

## 4. Like-for-like rules

| must be identical | enforced today | where a mismatch could creep in |
|---|---|---|
| test images and labels | every runtime compiles the same `firmware/generated/<model>/testset.c` via `firmware/common/testset_api.h`; no copy exists (`firmware/tflm/README.md`) | none by construction. Data guard: `meta.inputs_sha256.testset_c` equal across the runtimes of a model (checked in the verdict) |
| board hooks, timer, stack paint | one `firmware/rp2040/main.c`, one `firmware/esp32s3/main/main.c`, referenced by path from the tflm/onnx2c CMake | none |
| `BENCH_RUNS`, warm-up, median protocol | default 5 in `bench_main.c` and `tflm_main.cc`; one untimed warm-up on image 0; accuracy from pass 0; median of per-pass medians | the loop and `stats()` are **duplicated** in `tflm_main.cc`, so they can drift: test 6.1(g) compares key list and default. A non-default `BENCH_RUNS` must reach every runtime (`CMAKE_C_FLAGS`/`MCUGRAD_EXTRA_DEFS`) and is checked as `runs` |
| compiler | RP2040: Arm GNU 15.3.rel1 (gcc 15.3.1) for all runtimes; ESP32-S3: IDF v5.5.5 pinned gcc 14.2.0 (`results/MILESTONE_7.md`) | Homebrew's `arm-none-eabi-gcc` on PATH (no newlib, fails loudly); pico-tflmicro pins 13.3 but is built with 15.3 minus `detection_postprocess` (`firmware/tflm/rp2040/CMakeLists.txt`) |
| `-O` level and assertions | RP2040 unchanged: `CMAKE_BUILD_TYPE=Release` = `-O3 -DNDEBUG` in all CMake files. ESP32-S3 (DECISIONS "Plan attack outcomes" item 1): every image `-O3` and `NDEBUG` (IDF assertions disabled), matching the RP2040 build and TFLM's own component choice; `partitions.csv` identical | **Unverified, check at first build.** (a) pico-tflmicro is `add_subdirectory`'d, so it inherits Release `-O3` unless its own `CMakeLists.txt` overrides. (b) The `esp-tflite-micro` and `esp-nn` components may add per-target options. Mitigation: `meta.flags` records the `-O` level and `NDEBUG` per TU; a mismatch within a board is a `meta.checks` footnote, not a discard (SPEC 3, rule 6) |
| third-party revisions | pico-tflmicro `dfea53b` (FetchContent pinned; `PICO_TFLMICRO_PATH` defaults to `$HOME/pico-tflmicro`); `esp-tflite-micro ~1.3.0` with `dependencies.lock` committed | a checkout at another revision. Preflight refuses unless the checkout is at `dfea53b` and the lock file matches; both land in `meta.third_party` |
| TFLM arena | `make measure --tight-arena` right-sizes it on the device (two passes, 2.1); `arena_bytes` of the second log is the compared value | the shipped generous arena would inflate TFLM's RAM, so a non-tight `tflm` log is not used for R |
| timed region | both time flash input to logits: mcugrad `model_run(testset_images[i], s_out)`; TFLM input copy then `Invoke()` | the TFLM input copy now sits inside the timer (DECISIONS item 13; < 1 % effect, stated in the paper) |
| reference kernels | `TFLM_KERNELS=reference`: 4 upstream `.cc` downloaded with `EXPECTED_HASH` (RP2040), component's own `.cc` restored (ESP32-S3) | a failed download breaks the build; there is no fallback to optimized kernels |

## 5. Risks

| risk | effect | mitigation |
|---|---|---|
| USB CDC port reappears after `picotool load/reboot` under a new `/dev/cu.usbmodemN` | stale or missing port; BEGIN (with `clock_hz`) printed once ~2 s after boot is lost | select by VID:PID `2E8A:000A`, poll up to `--boot-wait`, open immediately (window >= the 2 s `sleep_ms`); no BEGIN -> `picotool reboot`, retry twice, then exit 5; `serial_number` in meta; several matches -> exit 4 unless `--port` |
| ESP32-S3 console is UART0 (default; `sdkconfig.defaults` does not pick USB-Serial-JTAG) but the native USB port (`303A:1001`) is plugged | silent capture that looks like a firmware hang | prefer CP210x `10C4:EA60` / CH34x ports; if only `303A:1001` is present, warn and offer `--console usb-jtag` (adds the Kconfig switch for every runtime, recorded in `meta.port.console`); open UART bridges with `dtr=False, rts=False`, then pulse RTS so the run starts after the port is open |
| pico-tflmicro checkout missing; FetchContent needs network and floats on `main` | build fails, or builds a different TFLM | preflight pin check (section 4), print the clone command, exit 8 |
| ESP-IDF managed component download at configure time (`esp-tflite-micro ~1.3.0`, `esp-nn`) | no network = no tflm build; version float | build once online, commit `dependencies.lock`, record versions; later `--skip-build` works offline |
| QEMU numbers mistaken for latency | emulated figure presented as device data | `emulated.csv` never feeds `device.csv`; `Emu*` macros only; measure.py rejects logs with `MCUGRAD_ARGMAX` / `EMU_CALIB_CCOUNT`, `runs != benchruns`, or no real USB port; evidence only under `results/logs/device/`; the 3.4 table is labelled a timeout budget |
| stack paint margin / overflow | overstated or invalid `stack_bytes` | `MCUGRAD_WARN` invalidates; `stack_bytes` > 75 % of the region (3,072 B RP2040, 12,288 B ESP32-S3) is a `meta.checks` warning: enlarge `PICO_STACK_SIZE` / `CONFIG_ESP_MAIN_TASK_STACK_SIZE` for **all** runtimes and redo every row. USB IRQ frames share the M0+ stack for every runtime |
| 2 MB ESP32-S3 module (table needs 3,211,264 B; module must be >= 4 MB) | flash or boot failure | preflight `esptool flash_id`, parse the detected size, refuse < 4 MB (exit 8), store `meta.flash_size_detected`; larger modules work (config says 4 MB) |
| wrong image or clock on the board | mislabelled cells | log `board`, `model`, `quant`, `clock_hz` (125000000 / 240000000) must equal the request |
| deadline too tight (`onnx2c` soft-float, CPI > 3) | false timeout | retry at 2x, record `timed_out`; never publish a partial log |
| two boards on the bus | log from the wrong device | one board at a time (runbook section 0) or `--port` |
| USB/UART IRQs and the FreeRTOS tick run during timing | jitter and a few % of CPU time inside the timed region | proportional for both runtimes (same `main.c`, same stdio config, topology in `meta.port`); threat to validity, stated in the paper; the run-spread check exposes it |
| static RAM includes harness buffers `s_cycles`/`s_us` (`TESTSET_N*8` B: 8,000 mnist, 3,200 cifar) | RAM ratios look better or worse than the runtimes alone | identical in every runtime; the paper reports RAM next to the linker-map platform group, not as a bare ratio |

## 6. Test plan

### 6.1 Unit tests (`tests/test_measure.py`; no hardware, no new CI dependency)

`pyserial` is imported lazily inside `open_port()` and the opener is injectable, so CI needs nothing new. (a) **Fake
serial**: `readline()` fed from `tests/test_device_logs.synthetic_log` in arbitrary chunks, with boot noise, a partial
last line and an injected clock. (b) **pty**: `os.openpty()` plus a writer thread, covering the real `serial.Serial`
path (`pytest.importorskip("serial")`). (c) DONE ends capture; ERROR gives exit 6; no BEGIN gives exit 5; deadline; a
log without DONE never reaches the evidence path; an existing log needs `--force`; the log is verbatim (sha256). (d) Port
selection from injected `list_ports` rows. (e) Naming for all runtime flavours and `--fusion off` equals
`collect_static.size_stem()` plus the runtime dir, and `collect_static.row()` reads the produced log. (f) `meta.json`
has every field of 2.3 (incl. `bench_runs`, `tight_arena`, `checks`). (g) Protocol drift: the `MCUGRAD_RESULT <key>` set
and `BENCH_RUNS` default in `bench_main.c` and `tflm_main.cc` are equal. (h) make_tables: PENDING gives
`\todo{MEASURE}`; verdict logic on hand-built rows (holds, each inequality refuted, overlapping run-median ranges
inconclusive, `out_hash` mismatch refutes A); energy rows with a wrong window count or mean window are rejected; a
result-check failure lands in `meta.checks` and the log stays evidence.

### 6.2 CI selftest

`python3 bench/measure.py --selftest` runs 6.1(a), (c), (e) on an in-memory fake, plus `--dry-run` for one board x
runtime pair asserting the printed build/flash lines match the runbook's. In the CI `tests` job; no board, no toolchain.

### 6.3 On-device acceptance (validity gate, then recorded checks)

**Gate (validity only; failing one sends the capture to `failed/`):**
1. `MCUGRAD_BEGIN` and `MCUGRAD_DONE` present; no `MCUGRAD_ERROR`, no `MCUGRAD_WARN`.
2. `board`, `model`, `quant` match the request; `runs` = `bench_runs` as built (5); `n_images` = `TESTSET_N` (1000 / 400).
3. `clock_hz` = 125000000 (rp2040) or 240000000 (esp32s3).

**Checks (recorded in `meta.checks` as pass|fail|warn, shown as footnotes; nothing is discarded):**
4. `correct` equals the host count over the same images: `mnist_cnn` 982/1000 (0.9820), `cifar_mobilenet` 333/400
   (0.8325), from `results/emulated.csv` (`n`, `correct`; logits identical to host 1000/1000 and 400/400) and
   `results/logs/host/{mcugrad,tflm}_host_*.log`; and `out_hash` equals the host build's (`out_hash_runs_equal` = 1). Not
   from `results/codegen.csv` for CIFAR: its `int8_acc` 0.8290 is over 1000 images while the flash set holds 400.
   Compare `correct`, not the 4-decimal `accuracy`.
5. Run-median spread `(max - min) / median` of `us_run_medians` < 2 % (also `\Dev...RunSpreadPct`).
6. `static_ram_bytes` in the log equals the `.size`-derived value exactly (schema.md); `flash_bytes` within 1 % or
   `SEE_IDF_SIZE`; `stack_infer_bytes` and `stack_high_water_bytes` <= 75 % of their region.
7. ESP32-S3: `cycles_median / clock_hz * 1e6` within 2 % of `us_median`. Both boards: `clock_measured_khz` within 1 % of
   `clock_hz`.
8. `meta.flags` `-O` levels and `NDEBUG` equal within the board; `inputs_sha256.testset_c` equal across the model's runtimes.
9. Floor sanity (WARN only), 3.4.

### 6.4 Refutation rule (pre-registered)

Per board in {rp2040, esp32s3} x model in {mnist_cnn, cifar_mobilenet} (4 cells), `peak = static_ram_bytes + stack_bytes` (TFLM from its tight-arena second pass); verdicts feed `\DevClaim*`:

| leg | holds if | refuted if |
|---|---|---|
| L | `us_median(mcugrad) < us_median(tflm_ref)` and `max(us_run_medians(mcugrad)) < min(us_run_medians(tflm_ref))` | `us_median(mcugrad) >= us_median(tflm_ref)` in any cell. Ordered medians with overlapping run-median ranges are **inconclusive** (a verdict of its own, not a refutation; take more passes), not "holds" |
| R | `peak(mcugrad) < peak(tflm_ref)` and `< peak(tflm)` | any cell, either comparison |
| F | model+runtime flash from the linker map (`paper/tables/linkmap.tex`, test set excluded) of mcugrad `<` that of `tflm_ref` and `<` that of `tflm` | any cell, either comparison (not total `flash_bytes`) |
| A | scoped to reference kernels: `correct` and `out_hash` identical for mcugrad and `tflm_ref`, equal to the host values in 6.3(4) | any difference vs `tflm_ref`. Optimized kernels are not promised bit-exact: a differing `tflm` is a reported finding, not a refutation |

The claim is refuted if any cell fails any leg: no averaging across cells or runtimes. `tflm` latency and `onnx2c` go in tables only. If L fails although the QEMU instruction ratio is
3.05x-8.41x (`results/emulated.csv`), first look for a measurement fault (clock, flags, XIP cache, deadline), then report it.
