# Emulated target-ISA runs: correctness and retired-instruction counts (QEMU)

**These are emulator measurements of real cross-compiled binaries. They are not device
latency, they are not cycles, and they never go in `results/device.csv`.** Two things came out of
them. First, the ARMv6-M and Xtensa LX7 builds of the generated C compute int8 logits
bit-identical to the host build, image by image. Second, there is a deterministic
instruction-count comparison of mcugrad against TFLite Micro (reference kernels): same model,
same test set, same ISA.

Reproduce: `make emu` (= `python3 bench/run_emulated.py`). It exits non-zero if any logit differs
from the host.

## `results/emulated.csv` schema

One row per (isa, runtime, model). `bench/run_emulated.py` rewrites each row from the logs it
produced (it merges by that key). The file is never hand-edited.

| column | meaning |
|---|---|
| `isa` | `armv6m` or `xtensa-lx7` |
| `emulator`, `machine`, `cpu` | QEMU binary, `-M` machine (plus memory overrides), CPU model |
| `runtime`, `kernels` | `mcugrad` (generated C) / `tflm` with `tflm-reference` (TFLM's portable reference kernels, as the `TFLM_KERNELS=reference` device builds) |
| `model`, `fusion` | generated model dir under `firmware/generated/`; `fused` / `nofuse` |
| `n`, `correct`, `acc` | test images, argmax-correct count, accuracy (from the emulated run's `MCUGRAD_RESULT`) |
| `argmax_agree_vs_host` | images whose argmax equals the host build's, `x/n` |
| `logits_identical_vs_host` | images whose **entire int8 logit vector** equals the host build's, `x/n` |
| `instr_median`, `instr_mean`, `instr_min`, `instr_max` | per-image `model_run()` / `interpreter.Invoke()` instruction counts over the test set (one pass, `BENCH_RUNS=1`) |
| `instr_unit` | `insn` = exact retired guest instructions; `insn=25xCCOUNT@icount0` = CCOUNT delta x 25 under `-icount shift=0`, see the Xtensa section |
| `stack_bytes` | stack high-water mark of the emulated run (ARM: 0xA5 paint over a 16 KB stack; ESP: `uxTaskGetStackHighWaterMark`) |
| `qemu_version`, `toolchain` | exact versions |
| `log` | raw log under `results/logs/emu/` |

The host reference is `results/logs/emu/host_<model>.log`. That is the same `bench_main.c` loop
plus the same `model.c`/`testset.c`, built with `cc -std=c99 -O2` on the host (Apple clang,
arm64 macOS) with `-DBENCH_RUNS=1 -DBENCH_DUMP_ARGMAX`. M6 (`results/host_bitexact.csv`) showed
that host build to be bit-exact against `mcugrad.quant.sim`. TFLM rows are compared against the
same mcugrad host dump; M8 showed host TFLM to be logit-identical to it for both models.

## How the dump works (no default behaviour changed)

* `firmware/common/bench_main.c`: `-DBENCH_DUMP_ARGMAX` prints
  `MCUGRAD_ARGMAX <i> <pred> <label> <10 int8 logits>` for each image of run 0. The line is
  printed after `c1`, outside the timed region. It is the same line `tflm_main.cc` prints under
  `-DTFLM_DUMP_ARGMAX`. The flag is off by default, and no `MCUGRAD_RESULT` key changed.
* `firmware/esp32s3/main/main.c`: `-DBENCH_EMU_CALIBRATE` adds the CCOUNT self-check below.
  `-DBENCH_SKIP_IMAGE_VERIFY` makes `bench_flash_bytes()` return 0 so it prints
  `flash_bytes=SEE_IDF_SIZE` instead of calling `esp_image_verify()`, which segfaults Espressif
  QEMU 9.2.2 right after `[Digital Signature] Invalid padding`. Both flags are off by default.
* Both ESP-IDF `main/CMakeLists.txt` files accept `-DMCUGRAD_EXTRA_DEFS="A;B"`, empty by
  default. `bench/run_emulated.py` passes `BENCH_RUNS=1;BENCH_DUMP_ARGMAX;TFLM_DUMP_ARGMAX;
  BENCH_EMU_CALIBRATE;BENCH_SKIP_IMAGE_VERIFY`.

## ARMv6-M: machine and CPU choice

Upstream QEMU does not emulate the RP2040. The candidates checked on QEMU 11.1.1:

| machine | CPU | `-cpu cortex-m0` accepted? | memory |
|---|---|---|---|
| `mps2-an385` / `mps2-an511` | Cortex-M3 (ARMv7-M) | no: "The only valid type is: cortex-m3" | 4 MB + 4 MB SSRAM |
| `mps2-an386`, `-an500`, `mps3-an547` | M4 / M7 / M55 | no | large |
| **`microbit`** (nRF51) | **Cortex-M0 (ARMv6-M)** | native | 256 KB flash / 16 KB SRAM by default; `nrf51-soc.flash-size` / `sram-size` are settable |

**Chosen:** `qemu-system-arm -M microbit -global nrf51-soc.flash-size=0x200000 -global
nrf51-soc.sram-size=0x42000`. That is QEMU's Cortex-M0 CPU model, with flash and SRAM set to the
Raspberry Pi Pico's sizes (2 MB / 264 KB), so anything that would not fit the Pico does not fit
here. The M0 model matters because it enforces ARMv6-M. The one-off probe below executed a
`udiv` (a Thumb-2 / v7-M-only encoding):

```
== microbit     probe: executing udiv (ARMv7-M only)
                MCUGRAD_ERROR hardfault pc=0x00000170 lr=0x000002eb      exit=1
== mps2-an385   probe: udiv executed without fault                      exit=0
```

So the M3 machine would silently run v7-M code, and the microbit machine does not. Every
mcugrad and TFLM run below completed on the M0 model, which is direct evidence that the binaries
(model code, newlib-nano and the libgcc helpers `__aeabi_lmul`, `__aeabi_uldivmod`, `__udivsi3`,
`__clzdi2`) are ARMv6-M-only.

### The ARMv6-M port (`firmware/qemu/armv6m/`)

* `startup.c` holds the vector table, reset (copy `.data`, zero `.bss`, paint the stack with
  0xA5, `__libc_init_array`), a HardFault handler that prints the faulting PC and exits non-zero,
  and the `platform.h` hooks. Output goes through ARM semihosting `SYS_WRITE0` to QEMU stdout
  (`-chardev stdio -semihosting-config enable=on,target=native,chardev=...`). `SYS_EXIT` ends the
  run. It also provides TFLM's `DebugLog` / `DebugVsnprintf`. In pico-tflmicro those live in
  `system_setup.cpp` next to pico-sdk stdio init, so they are replaced here.
* `link.ld`: flash at 0 (code, weights, test set), SRAM at 0x20000000 (`.data`, `.bss`, 16 KB
  stack).
* Compile flags are those of the RP2040 Release build, taken from its `flags.make`:
  `-mcpu=cortex-m0plus -mthumb -O3 -DNDEBUG -ffunction-sections -fdata-sections`. C++ adds
  `-std=gnu++17 -fno-exceptions -fno-unwind-tables -fno-rtti -fno-use-cxa-atexit`. The link
  uses `--specs=nano.specs --specs=nosys.specs -Wl,--gc-sections`.
* The mcugrad build is `startup.c` + `firmware/common/bench_main.c` + `firmware/generated/<model>/{model,testset}.c`.
* The TFLM build is `startup.c` + `firmware/tflm/common/tflm_main.cc` +
  `firmware/tflm/models/<model>_model.c` + the same `testset.c` + `libtflm_ref.a`. The library is
  pico-tflmicro `dfea53b` (the tree the RP2040 TFLM firmware uses). Its source list is parsed
  from its `CMakeLists.txt` and filtered exactly as `firmware/tflm/rp2040/CMakeLists.txt`
  filters it for `TFLM_KERNELS=reference`: no `detection_postprocess`, no `kernels/cmsis_nn/`,
  plus the reference `conv`/`depthwise_conv`/`fully_connected`/`pooling.cc` from upstream
  tflite-micro `87d5152`, SHA-256-checked against the hashes in that CMakeLists. Its defines
  are pico-tflmicro's PUBLIC ones (`TF_LITE_STATIC_MEMORY`, `CMSIS_NN`, `ARDUINO`, ...). Three
  pico-sdk glue sources are left out because they `#include` pico-sdk headers:
  `micro_time.cpp`, `system_setup.cpp` and the RP2040-SIO `arm_nn_mat_mult_nt_t_s8.c`. None is
  called by the benchmark, and a stray reference would fail the link rather than change what
  is measured.

### Instruction counter (`firmware/qemu/insn_count.c`) and its self-check

The first plan was SysTick under `-icount shift=0`, but it cannot give one tick per instruction
on these machines. `shift=0` means 1 ns of virtual time per instruction. SysTick and the
peripheral timers count a fixed clock (25 MHz on MPS2, i.e. 40 ns; 16 MHz on the nRF51), so one
tick would be 40 (or 62.5) instructions. QEMU's `contrib/plugins/libinsn` is not shipped by
Homebrew, and it only prints totals.

So `insn_count.c` is a 100-line TCG plugin written against the installed
`qemu-plugin.h` (API v7). It adds an inline per-instruction counter, the same mechanism as
`libinsn`'s `inline=on`. When the guest executes the `bx lr` of

```
emu_icount:  movs r0, #0      @ without the plugin: returns 0
             bx   lr          @ plugin writes the low 32 bits of the counter into r0 here
```

the counter lands in r0. On this port `bench_cycles()` is `emu_icount()`, so the unmodified
`c1 - c0` in `bench_main.c` / `tflm_main.cc` is an exact count of executed guest instructions.
`bench_micros()` and `bench_clock_hz()` return 0, because emulated time means nothing. The
runner finds `emu_icount` with `nm` and passes `pc=<addr+2>`.

Before any model runs, `bench/run_emulated.py` builds `startup.c -DEMU_CALIBRATE` and checks
the counter on a loop of exactly 2n instructions (`sub r0,#1; bne`). The run is aborted unless
the result is exact (`results/logs/emu/armv6m_calibration.log`):

```
EMU_CALIB n1=1000 d1=2007 n2=1000000 d2=2000007 d2_repeat=2000007 diff=1998000 expected=1998000 harness_overhead=6 ok=1
```

That is exact and repeatable. The constant 7 in `d1` is the measurement's own instructions.
`harness_overhead=6` is what the benchmark's timed region (`bench_cycles`, `bench_micros` x2,
`bench_cycles`) adds around an empty call. This constant 6-instruction overhead is included in
every `instr_*` below, for both runtimes. It is negligible. The same self-check runs as a
pytest (`tests/test_run_emulated.py::test_live_armv6m_instruction_counter_self_check`,
skipped when QEMU is absent).

## Xtensa LX7 (ESP32-S3)

The runs use the **actual** `firmware/esp32s3` and `firmware/tflm/esp32s3` ESP-IDF v5.5.5 app
images (bootloader, partition table, FreeRTOS, both cores, the same `main.c` board hooks). They
are built with `idf.py -B build-emu-<model>` plus the `MCUGRAD_EXTRA_DEFS` above; TFLM uses
`-DTFLM_KERNELS=reference`. They run under `idf.py qemu --qemu-extra-args "-icount shift=0"`.
The emulator is Espressif's `qemu-system-xtensa` 9.2.2 (`esp_develop_9.2.2_20260417`), whose
`-M help` lists `esp32s3`. `idf.py qemu` builds `qemu_flash.bin` with `esptool merge_bin`
(4 MB, the custom 3 MB-factory partition table) and a chip-rev-0.3 efuse image, then runs
`-M esp32s3 -m 32M ... -global driver=timer.esp32s3.timg,property=wdt_disable,value=true`. The
runner captures UART0 (stdout) until `MCUGRAD_DONE`, then stops QEMU. This build has no TCG
plugin support (`-plugin help`: "plugin interface not enabled"), so the counter is the app's own
`bench_cycles()` = `esp_cpu_get_cycle_count()` (`RSR CCOUNT`).

**What CCOUNT means under `-icount`, measured rather than assumed.** QEMU's Xtensa CCOUNT is
derived from the virtual clock. With `-icount shift=0` the virtual clock advances 1 ns per
executed guest instruction. `-DBENCH_EMU_CALIBRATE` (in `main.c`, before the benchmark) reads
CCOUNT around loops of exactly 2n instructions (`addi` + `bnez`) with interrupts masked on
core 0. Result over the six committed Xtensa logs (the four mcugrad re-runs after the int8 kernel
optimisation and the two TFLM runs; count of runs per line):

```
4x EMU_CALIB_CCOUNT n=1000000 insns=2000000 ccount=80000
2x EMU_CALIB_CCOUNT n=1000000 insns=2000000 ccount=80001
2x EMU_CALIB_CCOUNT n=2000000 insns=4000000 ccount=160043
1x EMU_CALIB_CCOUNT n=2000000 insns=4000000 ccount=160044
1x EMU_CALIB_CCOUNT n=2000000 insns=4000000 ccount=160050
2x EMU_CALIB_CCOUNT n=2000000 insns=4000000 ccount=160051
6x EMU_CALIB_CCOUNT n=4000000 insns=8000000 ccount=320043
```

So **one CCOUNT tick = 25 instructions**: 25 ns of virtual time, i.e. CCOUNT advances at 40 MHz
of virtual time, not at the 240 MHz that `esp_clk_cpu_freq()` reports (`clock_hz=240000000` in
the logs). CCOUNT is therefore **not cycles** here. `instr_* = 25 x CCOUNT delta`, labelled
`insn=25xCCOUNT@icount0`. `bench/run_emulated.py::ccount_factor` re-derives the 25 from every
log and refuses the run unless one sample matches it to within a tick. The limits of this
counter:

* Quantisation: +/-25 instructions per reading.
* **Both cores.** icount's virtual clock counts instructions executed by core 1 as well. The two
  longer calibration loops read 43-51 ticks (about 1,075-1,275 instructions) high. With interrupts
  masked on core 0, that can only be core 1 waking from `WAITI` for its FreeRTOS tick (100 Hz,
  every 10^7 virtual ns = 10^7 instructions). Core 0's own tick ISR also lands inside timed
  inferences.
* So each Xtensa count includes roughly 2 x 1,100 instructions of ISR work per 10^7
  instructions. That is about 0.02%, and it is visible as the `instr_min`..`instr_max` spread.
  It is real work a board would also do, but it does not belong to the model.
* Not bit-reproducible run to run. The same loop read 80000 or 80001, and 160043 or 160051,
  in different runs, so Xtensa counts can move by tens to a few hundred instructions between
  reruns. The likely cause is where core 1's tick lands under QEMU's round-robin vCPU
  scheduling. ARM runs are single-core, bare metal and exactly repeatable.
* `us_*` in these logs are virtual microseconds (= instructions / 1000) and mean nothing.
* `flash_bytes` is `SEE_IDF_SIZE` because of `BENCH_SKIP_IMAGE_VERIFY`. Static sizes stay in
  `results/device.csv` from the real builds.

## Results

All 12 (ISA x runtime x model) runs: **every image's int8 logit vector is identical to the host
build** (`logits_identical_vs_host` = n/n; argmax therefore agrees too). Accuracy is therefore
identical to the host build's: mnist_cnn 982/1000,
mnist_cnn_nofuse 981/1000, cifar_mobilenet 333/400, cifar_mobilenet_nofuse 332/400.

| ISA | runtime | model | correct/N | logits identical / N | instr median | instr min..max | TFLM / mcugrad | stack B |
|---|---|---|---|---|---|---|---|---|
| ARMv6-M (M0 model) | mcugrad | mnist_cnn | 982/1000 | 1000/1000 | 3,917,679 | 3,917,053..3,918,055 | | 560 |
| ARMv6-M (M0 model) | tflm-ref | mnist_cnn | 982/1000 | 1000/1000 | 9,951,694 | 9,947,738..9,954,591 | **2.54x** | 1128 |
| ARMv6-M (M0 model) | mcugrad | cifar_mobilenet | 333/400 | 400/400 | 18,213,356 | 18,208,775..18,221,853 | | 808 |
| ARMv6-M (M0 model) | tflm-ref | cifar_mobilenet | 333/400 | 400/400 | 49,151,339 | 49,123,130..49,189,447 | **2.70x** | 1128 |
| ARMv6-M (M0 model) | mcugrad | mnist_cnn_nofuse | 981/1000 | 1000/1000 | 6,214,705 | 6,213,849..6,215,476 | | 560 |
| ARMv6-M (M0 model) | mcugrad | cifar_mobilenet_nofuse | 332/400 | 400/400 | 34,154,677 | 34,148,683..34,160,595 | | 1072 |
| Xtensa LX7 (esp32s3) | mcugrad | mnist_cnn | 982/1000 | 1000/1000 | 3,223,100 | 3,221,500..3,224,725 | | 1656 |
| Xtensa LX7 (esp32s3) | tflm-ref | mnist_cnn | 982/1000 | 1000/1000 | 24,290,625 | 24,289,225..24,292,150 | **7.54x** | 2128 |
| Xtensa LX7 (esp32s3) | mcugrad | cifar_mobilenet | 333/400 | 400/400 | 18,889,200 | 18,877,825..18,898,075 | | 1528 |
| Xtensa LX7 (esp32s3) | tflm-ref | cifar_mobilenet | 333/400 | 400/400 | 142,616,525 | 142,610,100..142,622,125 | **7.55x** | 2128 |
| Xtensa LX7 (esp32s3) | mcugrad | mnist_cnn_nofuse | 981/1000 | 1000/1000 | 4,646,100 | 4,644,725..4,647,100 | | 1528 |
| Xtensa LX7 (esp32s3) | mcugrad | cifar_mobilenet_nofuse | 332/400 | 400/400 | 28,941,150 | 28,929,200..28,949,175 | | 1528 |

**The mcugrad rows are re-runs after the int8 kernel optimisation** (`5d1d995`,
`results/MILESTONE_6.md` "Kernel optimisation"; only `model.c` changed). The TFLM rows and logs
were not re-run and are unchanged (an ARMv6-M re-run of both TFLM models into a scratch directory
reproduced 9,951,694 / 49,151,339 exactly). Before the kernel optimisation the mcugrad medians
were: ARMv6-M 3,948,157 (mnist_cnn), 22,649,513 (cifar_mobilenet), 6,242,806 (mnist_cnn_nofuse),
38,695,018 (cifar_mobilenet_nofuse); Xtensa 5,751,400 / 33,324,800 / 7,180,775 / 43,401,850;
TFLM-ref/mcugrad was 2.52x / 2.17x (ARMv6-M) and 4.22x / 4.28x (Xtensa). Logits were identical
to the host build before and after. The stack high-water mark grew on three rows (ARMv6-M
cifar_mobilenet 560 -> 808 B, cifar_mobilenet_nofuse 608 -> 1072 B; Xtensa mnist_cnn
1528 -> 1656 B).

ARM counts are exact retired instructions. Xtensa counts are 25 x CCOUNT (both cores, ISRs
included, +/-25; see above). Stack: ARM is the painted high-water mark of the whole program;
ESP is the main task's FreeRTOS high-water mark. Neither is the RP2040/ESP32-S3 device
figure.

Derived ratios (medians):

| | ARMv6-M | Xtensa LX7 |
|---|---|---|
| TFLM-ref / mcugrad, mnist_cnn | 2.54 | 7.54 |
| TFLM-ref / mcugrad, cifar_mobilenet | 2.70 | 7.55 |
| mcugrad nofuse / fused, mnist_cnn | 1.59 | 1.44 |
| mcugrad nofuse / fused, cifar_mobilenet | 1.88 | 1.53 |
| mcugrad before / after the kernel optimisation, mnist_cnn | 1.008 | 1.784 |
| mcugrad before / after the kernel optimisation, cifar_mobilenet | 1.244 | 1.764 |

Three observations are recorded but not diagnosed here:

* The TFLM/mcugrad instruction ratio is about three times as large on Xtensa as on ARMv6-M
  (it was about twice as large before the kernel optimisation).
* The kernel optimisation cut Xtensa counts by 43-44% (fused) but ARMv6-M counts by only 0.8%
  (mnist_cnn) and 19.6% (cifar_mobilenet).
* mcugrad now executes fewer instructions on LX7 than on ARMv6-M on three of the four models
  (LX7/ARMv6-M: 0.82 mnist_cnn, 1.04 cifar_mobilenet, 0.75 / 0.85 nofuse; before the kernel
  optimisation it was 1.46x fused, about 1.13x nofuse). The builds differ in ISA and also in
  flags: the ESP-IDF app is `-O2` (`CONFIG_COMPILER_OPTIMIZATION_PERF`), the ARM build `-O3`
  like the RP2040 firmware. That difference alone is enough to make cross-ISA instruction
  counts incomparable, so compare only within an ISA.

Wall time of the original 12-run pass on this Mac (Apple silicon, 10 cores, default `--jobs 5`,
runs in parallel; the mcugrad re-runs took 16-60 s on ARMv6-M and 63-81 s on Xtensa): ARMv6-M
14-57 s per run (the 6-run batch about 1 min, plus about 2 min to compile the TFLM library
once). Xtensa 77-158 s per run. The whole Xtensa pass, including six ESP-IDF builds from clean,
took 15 min (09:34-09:49).

## Fidelity limits (read before quoting any number)

* **Instructions are not cycles.** Cortex-M0+ spends 1 cycle on most ALU instructions,
  2 on loads/stores, 2 on taken branches (M0+), 1 on `MULS` with the RP2040's single-cycle
  multiplier, and so on. The ratio of instruction counts between two runtimes is therefore not their
  latency ratio: a runtime heavier in loads or branches gets a larger cycle-per-instruction
  factor.
* **ARM: M0 model, not M0+ silicon.** QEMU's `cortex-m0` implements the ARMv6-M ISA, and the
  binary was built for `cortex-m0plus` (same ISA). There is no timing model: no 2-stage vs 3-stage
  pipeline, no flash wait states, no XIP cache (the RP2040's 16 KB XIP cache and QSPI flash
  dominate real latency for weights and the test set), no bus contention, and no second core.
* **ARM: libgcc, not pico-sdk's runtime.** The Pico build wraps `__aeabi_idiv*` (hardware SIO
  divider), `__aeabi_lmul` / 64-bit ops (`pico_int64_ops`) and `memcpy`/`memset` (ROM) with
  pico-sdk versions. Here they are stock libgcc / newlib-nano, so mcugrad's int64 requantisation
  (`__aeabi_lmul`) and any division count their software instructions.
* **ARM: same sources and flags, but not the byte-identical `.uf2`.** The RP2040 image also
  links pico-sdk, and `-O3` code for the model is the same compiler with the same flags.
* **Xtensa**: the Espressif esp32s3 machine is a functional model. It has no cache/flash timing, no PSRAM
latency, no pipeline or branch penalties, and no LX7 cycle model. CCOUNT is virtual time, not
cycles (above). The instruction stream is the real app's, including FreeRTOS tick ISRs on both
cores. Whether QEMU implements every LX7 option the S3 has (e.g. the PIE/SIMD extension ESP-NN
uses) was not needed here: both runtimes are plain C, reference kernels only. The ESP-NN
(`TFLM_KERNELS=optimized`) build was not run.
* One pass (`BENCH_RUNS=1`): emulation is deterministic, so repeated passes would repeat the
  same count. The spread (`instr_min`..`instr_max`) is real data dependence: saturation and
  ReLU branches, and the libgcc 64-bit helpers' early-outs.

## Exact commands and versions

```
brew install qemu                                   # QEMU 11.1.1 (plugins enabled, qemu-plugin.h installed)
python $IDF_PATH/tools/idf_tools.py install qemu-xtensa    # esp_develop_9.2.2_20260417
#   (its Python download failed on certificates here; the tarball was fetched with curl into
#    ~/.espressif/dist/ and the same command then installed it)
make emu                                            # = python3 bench/run_emulated.py
python3 bench/run_emulated.py --isa armv6m --models mnist_cnn   # a subset
```

| component | version |
|---|---|
| qemu-system-arm | 11.1.1 (Homebrew bottle) |
| qemu-system-xtensa | 9.2.2 (esp_develop_9.2.2_20260417) |
| Arm GNU Toolchain | 15.3.Rel1 (arm-none-eabi-gcc 15.3.1 20260627), newlib-nano, `thumb/v6-m/nofp` multilib |
| xtensa-esp-elf | esp-14.2.0_20260121 |
| ESP-IDF | v5.5.5; esp-tflite-micro 1.3.8, esp-nn 1.4.1 (`dependencies.lock`) |
| pico-tflmicro | `dfea53b`; reference kernels from tflite-micro `87d5152` |
| host reference | Apple clang (arm64 macOS), `cc -std=c99 -O2` |

Environment variables (defaults in brackets): `ARM_TOOLCHAIN`
[`~/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi`], `IDF_PATH`
[`~/esp/esp-idf`], `PICO_TFLMICRO_PATH` [`$TMPDIR/pico-tflmicro`], `EMU_BUILD`
[`$TMPDIR/mcugrad-emu`, the ARM objects/ELFs and the plugin]. The ESP builds go to
`firmware/{esp32s3,tflm/esp32s3}/build-emu-<model>/`, which is gitignored. The TFLM ESP build
needs `firmware/tflm/esp32s3/managed_components/` (esp-tflite-micro 1.3.8 from the component
registry, which was unreachable from this sandbox; the pinned copy from the main checkout was
used, matching `dependencies.lock`).

## For the paper

Suggested text and caveats. The numbers are in `results/emulated.csv`; nothing goes in
`device.csv`.

*Target-ISA correctness.* The generated C was compiled with the target cross compilers
(arm-none-eabi-gcc 15.3 `-mcpu=cortex-m0plus -O3`; xtensa-esp-elf-gcc 14.2 inside the actual
ESP-IDF v5.5.5 app). It was run under QEMU on an ARMv6-M CPU model (which faults on any v7-M
instruction) and on Espressif's esp32s3 machine. On both, every test image produced an int8
logit vector byte-identical to the host build: 1000/1000 mnist_cnn, 400/400 cifar_mobilenet,
and likewise for both no-fusion variants. So the int64 requantisation path, including the
libgcc helpers it pulls in on M0 (`__aeabi_lmul`, `__aeabi_uldivmod`, `__clzdi2`), is exact on
both ISAs. TFLite Micro's reference kernels produced the same vectors on both ISAs (1000/1000,
400/400).

*Deterministic work comparison.* These are retired instructions per inference, same model,
same images, same ISA. On ARMv6-M (exact counts from a TCG plugin, self-checked on a known
loop), mcugrad executes 3.92 M (mnist_cnn) and 18.2 M (cifar_mobilenet) instructions, versus
TFLM-reference's 9.95 M and 49.2 M: **2.54x and 2.70x fewer**. On Xtensa LX7 (CCOUNT under
`-icount shift=0`, calibrated at exactly 25 instructions per tick, includes about 0.02% FreeRTOS
tick-ISR work) it is 3.22 M / 18.9 M vs 24.3 M / 142.6 M: **7.54x and 7.55x fewer**. Disabling
operator fusion costs mcugrad 1.59x / 1.88x instructions on ARMv6-M and 1.44x / 1.53x on LX7.
(Before mcugrad's int8 kernel optimisation, `5d1d995`, these were 3.95 M / 22.6 M on ARMv6-M,
2.52x / 2.17x fewer than TFLM, and 5.75 M / 33.3 M on LX7, 4.22x / 4.28x fewer; the outputs
are bit-identical before and after.)

*Caveats that must accompany these numbers.*
1. Instructions are not cycles and not latency. There is no flash wait-state, XIP-cache, bus or
   pipeline model, and CPI differs between runtimes.
2. The ARM machine is QEMU's Cortex-M0 model (nRF51 `microbit` with memory enlarged to the
   Pico's 2 MB / 264 KB), not an RP2040. It runs the same sources and flags as the RP2040
   firmware, but with libgcc instead of pico-sdk's hardware-divider / int64 / ROM-memcpy
   wrappers.
3. TFLM here means its portable reference kernels, not CMSIS-NN or ESP-NN.
4. Cross-ISA counts are not comparable (different ISAs and `-O3` vs `-O2`).
5. The device latency cells stay PENDING DEVICE.
