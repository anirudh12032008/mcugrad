# Measurement path: architecture, budgets, risks, test plan

Status: design only (nothing here is implemented or measured). Scope: from a firmware `printf` on a real
board to a `\Macro` in `paper/main.tex`. Every number is read from the file named next to it; cells stay
`PENDING DEVICE` until a board produces a log.

**Claim under test.** On an RP2040 (Cortex-M0+, 125 MHz) and an ESP32-S3 (LX7, 240 MHz), same int8
`mnist_cnn` and `cifar_mobilenet`, same flash-resident test images, same compiler flags: mcugrad's
generated C99 has (L) lower median per-inference latency than TFLM with reference kernels (`tflm_ref`),
(R) lower peak RAM (`static_ram_bytes + stack_bytes`) and (F) lower model+runtime flash than `tflm_ref`
**and** `tflm` (CMSIS-NN / ESP-NN), at (A) identical top-1 accuracy. `tflm` latency and `onnx2c` are
reported, not claimed.

## 1. Architecture

```
 board                                                host (macOS)                                   paper
 firmware/common/bench_main.c      (mcugrad, onnx2c)
 firmware/tflm/common/tflm_main.cc (tflm, tflm_ref)     bench_print = vprintf
   RP2040: USB CDC + UART0 | ESP32-S3: console UART0, 115200
   | "MCUGRAD_RESULT key=value\n" ... "MCUGRAD_DONE\n"                               (contract A, 2.2)
   v
 bench/measure.py (new): preflight -> build -> size -> flash -> capture (pyserial) -> validate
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
   |   per-run medians / `correct` / `runs` stay in the .log, re-read through parse_uart)
   |    results/emulated.csv (QEMU) never joins device.csv, only Emu* macros
   |    results/energy.csv (instrument, 2.4) ---------------------------------+
   v                                                                          v
 bench/make_tables.py: device(), device_latency(), device_memory(), extra_numbers(), + Dev*/Energy* (new)
   |   any macro with a PENDING DEVICE input prints \todo{MEASURE}
   v
 paper/tables/{device,device_latency,device_memory}.tex, paper/tables/numbers.tex (\newcommand{\Name}{v})
   v   \input{tables/numbers} (paper/main.tex l.16)  ->  \DevUsMedianRpMcugradMnistCnn ...
```

Contracts: A = one `MCUGRAD_RESULT <key>=<value>` per line, ASCII: integers, `0.xxxx` accuracy, `a,b,c,d,e`
run medians; plus `MCUGRAD_BEGIN/DONE/ERROR/WARN`. B = `size -A` verbatim, rows with addr != 0 only
(`parse_size`). C = the log is evidence: never edited, never regenerated from a CSV. D = provenance.
E = `results/schema.md`. **Macro naming** (existing `camel()` convention, digits spelled out, appended once to
`numbers.tex`): `Dev<Metric><Board><Runtime><Model>`; Board `Rp|Esp`; Runtime `Mcugrad|Tflm|TflmRef|OnnxTwoc`;
Metric `UsMedian|CyclesMedian|Acc|Correct|StackBytes|PeakRamBytes|ClockMhz|RunSpreadPct`; ratio
`DevRatioUs<Board><Model>` (= tflm_ref / mcugrad); verdicts `DevClaim<Lat|Ram|Flash|Acc><Board><Model>` in
{`holds`, `refuted`, `\todo{MEASURE}`}; energy `EnergyUj<Board><Runtime><Model>`. Emulation keeps `Emu*`.

## 2. Interfaces

### 2.1 `bench/measure.py` and `make measure`

```
python3 bench/measure.py --board {rp2040,esp32s3} --runtime {mcugrad,tflm,tflm_ref,onnx2c}
    --model {mnist_cnn,cifar_mobilenet,...} [--fusion {on,off}] [--port DEV] [--baud 115200]
    [--benchruns 5] [--timeout SEC] [--boot-wait 30] [--console {uart,usb-jtag}]
    [--skip-build] [--skip-flash] [--capture-only LOG] [--force] [--dry-run] [--selftest]
make measure BOARD=rp2040 RUNTIME=tflm_ref MODEL=mnist_cnn [PORT=...]     # wrapper, same flags
```
Steps: (1) preflight: env from the runbook (`ARM_TOOLCHAIN`, `PICO_SDK_PATH`, `PICOTOOL_DIR`, `IDF_PATH`), pins
(section 4), one board on the bus; (2) build with the exact commands of `docs/DEVICE_RUNBOOK.md` sections 3-4;
(3) `size -A` to the `.size` path; (4) flash (`picotool load -f` + `reboot`; `idf.py flash`); (5) open the port,
wait for `MCUGRAD_BEGIN` (`--boot-wait`), capture until `MCUGRAD_DONE`, `MCUGRAD_ERROR` or the deadline (3.4 table
x3 unless `--timeout`); (6) validate (6.3); (7) write `<stem>.log.part`, rename on success; an existing log needs
`--force` and is renamed `<stem>.<utc>.old` (collect_static reads exact names only); (8) run
`bench/collect_static.py`; `make_tables.py` stays a separate step. Failed captures go to
`results/logs/device/failed/<stem>.<utc>.log`, never the evidence path. Exit codes: 0 ok, 2 build, 3 flash,
4 no/ambiguous port, 5 no BEGIN / deadline, 6 `MCUGRAD_ERROR`, 7 validation, 8 preflight refused (pin
mismatch, flash < 4 MB). A deadline is a capture failure, not a data point.

### 2.2 Serial contract (from `firmware/common/bench_main.c`; `*` = tflm only, `firmware/tflm/common/tflm_main.cc`)

`MCUGRAD_BEGIN`; `board`, `model`, `quant`, `runtime=tflm`*, `clock_hz`; (silence: nothing prints inside the timed
region); `runs`, `n_images`, `correct`, `accuracy` (`%lu.%04lu`); for key in `cycles`, `us`: `<key>_min`, `_mean`, `_max`
(last pass), `_run_medians` (`a,b,c,d,e`), `_median`; `arena_bytes`, `arena_capacity_bytes`*, `stack_high_water_bytes`,
`static_ram_bytes`, `flash_bytes` (number or `SEE_IDF_SIZE`); `MCUGRAD_DONE`. ESP32-S3 also prints `heap_free_bytes`
before `MCUGRAD_BEGIN`. Optional `MCUGRAD_WARN stack overflowed below __StackBottom` (RP2040) invalidates the run.
Lines that mark a log as **not a device log**: `MCUGRAD_ARGMAX` (`BENCH_DUMP_ARGMAX`), `EMU_CALIB_CCOUNT`.

### 2.3 `<stem>.meta.json`

`schema`=1; `board`, `runtime`, `model`, `fusion`, `benchruns`; `git_sha`, `git_dirty`; `toolchain`
{`cc` (`--version` line), `cmake`, `pico_sdk` | `idf`, `picotool` | `esptool`}; `third_party` {`pico_tflmicro_rev`,
`esp_tflite_micro`, `esp_nn` (from `dependencies.lock`)}; `flags` {per TU `model`, `testset`, `tflm_kernel`: `-O` level,
`-mcpu`/`-mlongcalls`, defines, from `compile_commands.json`}; `inputs_sha256` {`testset_c`, `model_c` | `tflite`, `elf`};
`port` {`device`, `vid_pid`, `serial_number`, `baud`, `console`}; `flash_size_detected` (ESP32-S3); `t_start_utc`,
`t_end_utc`, `deadline_s`, `timed_out`, `bytes_captured`, `log_sha256`; `host` {`platform`, `python`, `pyserial`};
`checks` {name: pass|fail|warn + detail}.

### 2.4 Where energy enters

Not over serial (the firmware has no GPIO marker). The user measures with a bench instrument while a board runs
the same image, saves the raw trace under `results/logs/energy/`, and appends one row to `results/energy.csv`.
It is the only CSV holding typed raw readings (instrument output); derived numbers are never typed:

`board,runtime,model,instrument,supply_v,idle_ma,active_ma,window_s,n_inferences,log,raw_capture,operator,date`

`window_s` = busy interval (current steps up at the first timed image, down after the last); `n_inferences = n*runs`
of the device log in `log`. make_tables derives `energy_uj_per_inf = supply_v*(active_ma-idle_ma)*window_s*1000/n_inferences`
(V x mA x s = mJ) and rejects the row if `n_inferences != n*runs` of that log, if no such log exists, or if `window_s`
differs by > 10 % from `(n*runs)*us_mean` of the same log (an independent check of the board timer). Missing row ->
`\todo{MEASURE}`. Energy is reported, not part of the claim. `results/schema.md` gains an `energy.csv` section.

## 3. Budgets

### 3.1 Flash

| quantity | value | source |
|---|---|---|
| RP2040 flash | 2 MB = 2,097,152 B | `docs/DEVICE_RUNBOOK.md` section 0 (Pico); QEMU machine `microbit+2MB/264KB` in `results/emulated.csv` |
| ESP32-S3 `factory` partition | 0x300000 = 3,145,728 B at 0x10000; table ends 0x310000 = 3,211,264 B | `firmware/esp32s3/partitions.csv` (diff-identical in `firmware/tflm/esp32s3/`) |
| ESP32-S3 module | `CONFIG_ESPTOOLPY_FLASHSIZE_4MB` = 4,194,304 B minimum | `firmware/esp32s3/sdkconfig.defaults` |
| largest image today | `tflm` cifar_mobilenet: 1,456,800 B (rp2040), 1,597,003 B (esp32s3) | `results/device.csv` `flash_bytes` |
| headroom there | 640,352 B (30.5 %) RP2040; 1,548,725 B (49.2 %) in the partition | arithmetic on the rows above |
| test sets | `mnist_cnn` 1000 x (784+1) = 785,000 B; `cifar_mobilenet` 400 x (3072+1) = 1,229,200 B; `_randinit` 200 = 614,600 B | `TESTSET_N` in `firmware/generated/*/testset.h`, `MODEL_INPUT_BYTES` in `*/model.h`; `testset_bytes()` in `bench/make_tables.py` |
| max CIFAR images | RP2040 + `tflm`: 608; ESP32-S3 + `tflm`: 903 | (flash - (image - 1,229,200)) / 3073 |

Flash is a link-time bound (`ld: region FLASH overflowed`, `results/MILESTONE_7.md`), so a size problem fails at
build, not at capture. The test set is 84 % of the RP2040 `tflm` cifar image (1,229,200 / 1,456,800): `n` stays
400 for every runtime.

### 3.2 RAM and stack

| quantity | value | source |
|---|---|---|
| RP2040 stack painted | `PICO_STACK_SIZE=0x1000` = 4,096 B (all SCRATCH_Y); paint stops 128 B below `main`'s frame | `firmware/rp2040/CMakeLists.txt`, `firmware/rp2040/main.c` |
| ESP32-S3 main-task stack | `CONFIG_ESP_MAIN_TASK_STACK_SIZE=16384` B; FreeRTOS 0xA5 fill, `uxTaskGetStackHighWaterMark` in bytes | `firmware/esp32s3/sdkconfig.defaults`, `firmware/esp32s3/main/main.c` |
| emulated stack (not device values) | ARM mcugrad 560-604 B, TFLM 1,128 B; Xtensa mcugrad 1,528 B, TFLM 2,128 B (27.5 % of 4,096; 13.0 % of 16,384) | `results/emulated.csv` `stack_bytes` |
| static RAM (link) | rp2040 mnist/cifar: mcugrad 23,880/31,720, tflm_ref 66,468/112,228; esp32s3: mcugrad 29,956/37,796, tflm_ref 69,852/115,612 | `results/device.csv` |

**What a stack measurement can change.** Worst case for mcugrad is a full region: RP2040 mnist 23,880 + 4,096 =
27,976 < 66,468 (`tflm_ref` static alone), cifar 35,816 < 112,228; ESP32-S3 mnist 46,340 < 69,852, cifar 54,180 <
115,612. Leg R therefore cannot flip on any stack value the regions allow, and leg F is already decided by the
committed links (mcugrad < `tflm_ref` < `tflm` in all four board x model cells). Only L, A, the clock and the
validity of the stack run need hardware. Heap is outside the claim's peak-RAM definition (only ESP32-S3 prints
`heap_free_bytes`, once, before the run); TFLM heap use would favour TFLM, so the claim stays conservative. On RP2040
the unpainted top (>= 128 B + `main`'s frame) counts as used: `stack_bytes` is over-reported equally for every
runtime because all share one `main.c`.

### 3.3 Timer

`us_median` (RP2040 1 MHz timer, 1 us steps; ESP `esp_timer`) is the primary latency. RP2040 `cycles` is
`time_us_64()*125`, 125-cycle steps (`docs/DEVICE_RUNBOOK.md` section 3), so use `cycles_median` only on ESP32-S3.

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
deadlines. `tflm` (optimized) has no emulated row (QEMU runs use reference kernels only); assumed <= its `tflm_ref`
count, so it reuses that deadline (unverified). `onnx2c` has no count and runs float32 between Quantize/Dequantize,
soft-float on the FPU-less M0+: default `--timeout 3600`, likely to need more. Add boot-to-BEGIN: RP2040 up to 3 s
USB-connect wait (`PICO_STDIO_USB_CONNECT_WAIT_TIMEOUT_MS`) + 2 s `sleep_ms` (`firmware/rp2040/main.c`); ESP32-S3
500 ms `vTaskDelay`. The result block (~45 lines, < 3 KB) takes < 0.3 s at 115200 baud (11,520 B/s). A plausibility
check, not a model: for `mcugrad` and `tflm_ref`, `us_median` below 0.5 x (instr/f) is a WARN (QEMU uses libgcc,
the Pico uses hardware divide / ROM wrappers, so the floor is soft).

## 4. Like-for-like rules

| must be identical | enforced today | where a mismatch could creep in |
|---|---|---|
| test images and labels | every runtime compiles the same `firmware/generated/<model>/testset.c` via `firmware/common/testset_api.h`; no copy exists (`firmware/tflm/README.md`) | none by construction. Data guard: `meta.inputs_sha256.testset_c` equal across the runtimes of a model (checked in the verdict) |
| board hooks, timer, stack paint | one `firmware/rp2040/main.c`, one `firmware/esp32s3/main/main.c`, referenced by path from the tflm/onnx2c CMake | none |
| `BENCH_RUNS`, warm-up, median protocol | default 5 in `bench_main.c` and `tflm_main.cc`; one untimed warm-up on image 0; accuracy from pass 0; median of per-pass medians | the loop and `stats()` are **duplicated** in `tflm_main.cc`, so they can drift: test 6.1(g) compares key list and default. A non-default `BENCH_RUNS` must reach every runtime (`CMAKE_C_FLAGS`/`MCUGRAD_EXTRA_DEFS`) and is checked as `runs` |
| compiler | RP2040: Arm GNU 15.3.rel1 (gcc 15.3.1) for all runtimes; ESP32-S3: IDF v5.5.5 pinned gcc 14.2.0 (`results/MILESTONE_7.md`) | Homebrew's `arm-none-eabi-gcc` on PATH (no newlib, fails loudly); pico-tflmicro pins 13.3 but is built with 15.3 minus `detection_postprocess` (`firmware/tflm/rp2040/CMakeLists.txt`) |
| `-O` level and sdkconfig | RP2040: `CMAKE_BUILD_TYPE=Release` = `-O3 -DNDEBUG` in all CMake files. ESP32-S3: `CONFIG_COMPILER_OPTIMIZATION_PERF` = `-O2` in every `sdkconfig.defaults`; mcugrad vs tflm differ in one line (`CONFIG_COMPILER_CXX_EXCEPTIONS=n`, verified with `diff`); `partitions.csv` identical | **Unverified, check at first build.** (a) pico-tflmicro is `add_subdirectory`'d, so it inherits Release `-O3` unless its own `CMakeLists.txt` overrides; no checkout exists here (`$HOME/pico-tflmicro` absent) and `bench/run_emulated.py` merely assumes `-O3` for the library. (b) The `espressif/esp-tflite-micro` and `esp-nn` components may add per-target options on top of the project `-O2`. Mitigation: `meta.flags` records the `-O` level per TU; measure.py exits 7 if `model`, `testset` and `tflm_kernel` levels differ within a board |
| third-party revisions | pico-tflmicro pinned `dfea53b` by clone (runbook); `esp-tflite-micro ~1.3.0` | no `dependencies.lock` committed; `FetchContent` without `PICO_TFLMICRO_PATH` follows `GIT_TAG main`. Preflight refuses unless `PICO_TFLMICRO_PATH` is a checkout at `dfea53b`; commit `firmware/tflm/esp32s3/dependencies.lock` after the first good build and compare it; both land in `meta.third_party` |
| timed region | mcugrad times `model_run(testset_images[i], s_out)`; TFLM times `Invoke()` | `tflm_main.cc` copies the input into the arena **before** the timer; mcugrad reads the flash array inside it. This flatters TFLM, so it can only weaken the claim; state it with the numbers |
| reference kernels | `TFLM_KERNELS=reference`: 4 upstream `.cc` downloaded with `EXPECTED_HASH` (RP2040), component's own `.cc` restored (ESP32-S3) | a failed download breaks the build; there is no fallback to optimized kernels |

## 5. Risks

| risk | effect | mitigation |
|---|---|---|
| USB CDC port reappears after `picotool load/reboot` under a new `/dev/cu.usbmodemN` | stale or missing port; BEGIN (with `clock_hz`) printed once ~2 s after boot is lost | select by VID:PID `2E8A:000A`, poll up to `--boot-wait`, open immediately (window >= the 2 s `sleep_ms`); no BEGIN -> `picotool reboot`, retry twice, then exit 5; `serial_number` in meta; several matches -> exit 4 unless `--port` |
| ESP32-S3 console is UART0 (default; `sdkconfig.defaults` does not pick USB-Serial-JTAG) but the native USB port (`303A:1001`) is plugged | silent capture that looks like a firmware hang | prefer CP210x `10C4:EA60` / CH34x ports; if only `303A:1001` is present, warn and offer `--console usb-jtag` (adds the Kconfig switch for every runtime, recorded in `meta.port.console`); open UART bridges with `dtr=False, rts=False`, then pulse RTS so the run starts after the port is open |
| pico-tflmicro checkout missing; FetchContent needs network and floats on `main` | build fails, or builds a different TFLM | preflight pin check (section 4), print the clone command, exit 8 |
| ESP-IDF managed component download at configure time (`esp-tflite-micro ~1.3.0`, `esp-nn`) | no network = no tflm build; version float | build once online, commit `dependencies.lock`, record versions; later `--skip-build` works offline |
| QEMU numbers mistaken for latency | emulated figure presented as device data | `emulated.csv` never feeds `device.csv`; `Emu*` macros only; measure.py rejects logs with `MCUGRAD_ARGMAX` / `EMU_CALIB_CCOUNT`, `runs != benchruns`, or no real USB port; evidence only under `results/logs/device/`; the 3.4 table is labelled a timeout budget |
| stack paint margin / overflow | overstated or invalid `stack_bytes` | `MCUGRAD_WARN` invalidates; reject `stack_bytes` > 75 % of the region (3,072 B RP2040, 12,288 B ESP32-S3); if hit, enlarge `PICO_STACK_SIZE` / `CONFIG_ESP_MAIN_TASK_STACK_SIZE` for **all** runtimes and redo every row. USB IRQ frames share the M0+ stack for every runtime |
| 2 MB ESP32-S3 module (table needs 3,211,264 B; module must be >= 4 MB) | flash or boot failure | preflight `esptool flash_id`, parse the detected size, refuse < 4 MB (exit 8), store `meta.flash_size_detected`; larger modules work (config says 4 MB) |
| wrong image or clock on the board | mislabelled cells | log `board`, `model`, `quant`, `clock_hz` (125000000 / 240000000) must equal the request |
| deadline too tight (`onnx2c` soft-float, CPI > 3) | false timeout | retry at 2x, record `timed_out`; never publish a partial log |
| two boards on the bus | log from the wrong device | one board at a time (runbook section 0) or `--port` |

## 6. Test plan

### 6.1 Unit tests (`tests/test_measure.py`; no hardware, no new CI dependency)

`pyserial` is imported lazily inside `open_port()` and the opener is injectable, so CI (`pip install pytest numpy
flatbuffers`) needs nothing new. (a) **Fake serial**: an object with `readline()` fed from
`tests/test_device_logs.synthetic_log` in arbitrary chunks, with boot noise before BEGIN, a partial last line and an
injected clock so deadlines need no sleeping. (b) **pty**: `os.openpty()` with a writer thread emitting the log at
intervals, the slave path as the port, covering the real `serial.Serial` path (`pytest.importorskip("serial")`).
(c) DONE ends capture; ERROR gives exit 6; no BEGIN gives exit 5; deadline; a log without DONE never reaches the evidence
path; an existing log needs `--force`; the log is verbatim (sha256 of bytes sent). (d) Port selection from injected
`list_ports` rows: VID:PID match, ambiguity, none. (e) Naming for all five runtime flavours and `--fusion off` equals
`collect_static.size_stem()` plus the runtime dir, and `collect_static.row()` reads the produced log. (f) `meta.json`
has every field of 2.3. (g) Protocol drift: regex the `MCUGRAD_RESULT <key>` set and the `BENCH_RUNS` default out of
`bench_main.c` and `tflm_main.cc`, assert equal. (h) make_tables: PENDING gives `\todo{MEASURE}`, a filled cell gives the
number; verdict logic on hand-built rows (holds, each inequality refuted, overlapping run-median ranges inconclusive);
energy rows with mismatched `n_inferences` or `window_s` are rejected.

### 6.2 CI selftest

`python3 bench/measure.py --selftest` (same pattern as `collect_static.py --selftest` and `parse_uart.py --selftest`)
runs 6.1(a), (c), (e) on an in-memory fake, plus `--dry-run` for one board x runtime pair asserting the printed
build/flash lines match the runbook's. Added to the CI `tests` job; needs no board and no toolchain.

### 6.3 On-device acceptance (per log; any failure moves it to `failed/`)

1. `MCUGRAD_BEGIN` and `MCUGRAD_DONE` present; no `MCUGRAD_ERROR`, no `MCUGRAD_WARN`.
2. `board`, `model`, `quant` match the request; `runs` = 5; `n_images` = `TESTSET_N` (1000 / 400).
3. `clock_hz` = 125000000 (rp2040) or 240000000 (esp32s3).
4. `correct` equals the host count over the same images: `mnist_cnn` 982/1000 (0.9820), `cifar_mobilenet` 333/400
   (0.8325), from `results/emulated.csv` (`n`, `correct`; logits identical to host 1000/1000 and 400/400) and
   `results/logs/host/{mcugrad,tflm}_host_*.log`. Not from `results/codegen.csv` for CIFAR: its `int8_acc` 0.8290 is over
   1000 images while the flash set holds 400 (it agrees only for `mnist_cnn`, where `testset_n` = `n` = 1000). Compare `correct`,
   not the 4-decimal `accuracy`.
5. Run-median spread `(max - min) / median` of `us_run_medians` < 2 %.
6. `static_ram_bytes` in the log equals the `.size`-derived value exactly (schema.md); `flash_bytes` within 1 % or
   `SEE_IDF_SIZE`; `stack_high_water_bytes` <= 75 % of its region.
7. ESP32-S3: `cycles_median / clock_hz * 1e6` within 2 % of `us_median`. RP2040: cycles derive from the timer, so
   this only re-checks the clock.
8. `meta.flags` `-O` levels equal within the board; `inputs_sha256.testset_c` equal across the model's runtimes.
9. Floor sanity (WARN only), 3.4.

### 6.4 Refutation rule (pre-registered)

Per board in {rp2040, esp32s3} x model in {mnist_cnn, cifar_mobilenet} (4 cells), `peak = static_ram_bytes + stack_bytes`:

| leg | holds if | refuted if |
|---|---|---|
| L | `us_median(mcugrad) < us_median(tflm_ref)` and `max(us_run_medians(mcugrad)) < min(us_run_medians(tflm_ref))` | `us_median(mcugrad) >= us_median(tflm_ref)` in any cell. Ordered medians with overlapping run-median ranges are **inconclusive** (`\todo{MEASURE}`; take more passes), not "holds" |
| R | `peak(mcugrad) < peak(tflm_ref)` and `< peak(tflm)` | any cell, either comparison |
| F | `flash_bytes(mcugrad) < flash_bytes(tflm_ref)` and `< flash_bytes(tflm)` (same test set, so model-only gives the same order) | any cell, either comparison (committed links: holds in all 4 cells today) |
| A | `correct` identical for mcugrad, `tflm_ref`, `tflm`, equal to the host count in 6.3(4) | any difference. Optimized kernels are not promised bit-exact: a differing `tflm` is a finding and refutes A for that cell |

The claim is refuted if any cell fails any leg: no averaging across cells or runtimes, and a failed leg is reported
as failed. `tflm` latency and `onnx2c` go in tables only. If L fails although the QEMU instruction ratio is
3.05x-8.41x (`results/emulated.csv`), first look for a measurement fault (clock, flags, XIP cache, deadline), then report
the number either way.
