# Round-3 claim audit of the conference paper (`paper/main.tex` at `eb496ff`, read 2026-10-21)

Scope: every factual sentence of `paper/main.tex` (610 lines), its generated tables and macros
(`paper/tables/*.tex`, `paper/tables/numbers.tex`), checked against `results/`, `firmware/`, the
firmware build directories that produced the flashed images (`firmware/**/build-*/`: `sdkconfig`,
`compile_commands.json`, `flags.make`, `.map`, `.elf`), `docs/SPEC.md`, `docs/DECISIONS.md` and git
history. Read-only: nothing under `results/` or `firmware/` was changed; the only compiles were of
`firmware/generated/*/model.c` into `$TMPDIR`. `Lnnn` = line of `paper/main.tex` today.
"(derived)" = arithmetic on committed numbers, for the writer's information only, never for the PDF.

Markers used in replacement text:
- `[IF-SCALE-RERUN]` true only after the background `bench/bench_scale_rounding.py` run has added
  the other 8 committed checkpoints (3 of 16 new rows present in the working tree at audit time).
- `[IF-EMU-RERUN]` true only after `make emu` re-runs the Xtensa rows with assertions off.
- `[IF-FUZZ-RERUN]` true only after the background `bench/fuzz_codegen.py` run is committed.
- `[IF-SIZES-REGEN]` true only after the size files and `results/sizes/linkmap.csv` are regenerated
  from the flashed images (recipe in A14).
- `[IF-ESP-RECAPTURE]` true only after the ESP32-S3 images are rebuilt with a fresh `sdkconfig` and
  re-captured (recipe in A5).
- `[NEEDS-MACRO: ...]` the sentence needs a macro `bench/make_tables.py` does not emit yet
  (append-only addition; definition given).

## Two corrections to the brief

1. **Established fact 2 does not hold for the captures.** Every ESP32-S3 image that produced a
   committed capture (240 MHz, 160 MHz, 80 MHz and per-image dump builds, all four runtimes) was
   built with ESP-IDF assertions **enabled** and without `NDEBUG`. 84b7d24 added
   `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y` to `sdkconfig.defaults`, but
   `bench/device_run_esp32s3.py` builds "against the build dir's cached config", and the cached
   `sdkconfig` files date from 2026-09-22/23. Evidence:
   `firmware/esp32s3/build-mnist_cnn/sdkconfig` (mtime 2026-09-22) and all 44 ESP32-S3 build
   dirs (none has `NDEBUG` in its `compile_commands.json`): `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_ENABLE=y`; generated
   `build-mnist_cnn/config/sdkconfig.h:474` `#define CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_ENABLE 1`;
   `compile_commands.json` (written 2026-10-13 10:10, the flashed build) contains `NDEBUG` in 0 of
   965 TUs (mcugrad) and 0 of 1213 (TFLM-ref), whereas the original-ESP32 builds made fresh that
   evening have it in 919/920 and 1132/1133 TUs (`ASSERTIONS_DISABLE=y`). The `-O3` half of 84b7d24
   did apply (`-O2 ... -O3` on every project TU; ESP-NN sources and TFLM's
   `kernels/esp_nn/depthwise_conv.cc` end at `-O2`). Without `NDEBUG`, `TFLITE_ASSERT_FALSE` is
   `TFLITE_ABORT` (`managed_components/espressif__esp-tflite-micro/tensorflow/lite/kernels/op_macros.h:33-35`),
   so the range checks in `Offset()` (`.../internal/runtime_shape.h:133-145`) run in the reference
   kernels' inner loops. mcugrad's `model.c` has no assertion, so the setting is equal but its cost
   is not.
2. **Tag `fin-m2` does not exist.** `git tag -l` lists `fin-m1` and `m1`..`m9` only. The ESP-IDF
   boot banners give the images' git description: `fin-m1-41-gc26cbf8-dirty` (ESP32-S3, compiled
   2026-10-13 10:10-12:11) and `fin-m1-45-g9075222-dirty` (ESP32); the RP2040 logs carry none
   (maps dated 2026-10-13 17:35-17:56; the 10-14 runner only flashed, "Built target" with no
   compile, `results/logs/device/rp2040_*.build.txt`). Between `c26cbf8` and HEAD the only firmware
   change is the `BENCH_FETCH_IMAGE` hook in `firmware/common/bench_main.c` (9075222), compiled out
   on these boards.

---

## (A) Defects, in line order

Severity: **S1** = the paper misstates the evidence or protocol in a way that changes how a reported
number or verdict must be read; **S2** = false or stale statement, numbers and verdicts unaffected;
**S3** = imprecise or minor. Counts: 11 S1, 19 S2, 16 S3, and 2 entries (A24, A27) that become S2 only after `[IF-SCALE-RERUN]` (48 entries).

### A1. L28-29 [S3] title vs. L95-96 (N4)
Quote: "and the Scale-Precision Rule for Cross-Runtime Bit-Exactness". The intro says "We do not claim
the rule as new". Replace:
```latex
\title{mcugrad: A Differentially Tested Train-to-C99 Pipeline for Int8 CNNs on Microcontrollers,
and How Often Scale Precision Breaks Cross-Runtime Bit-Exactness}
```

### A2. L32 [S2] "TODO Affiliation" prints (PDF text, line 6) (N9)
Fill the affiliation, or for a double-blind venue:
```latex
\author{\IEEEauthorblockN{Anonymous Author(s)}\IEEEauthorblockA{Anonymous institution}}
```

### A3. L38-39, L86-87, L183, L594 [S2] "dependency-free" / "stdlib-only"
Quotes: "in a single dependency-free codebase" (L38-39); "in one stdlib-only Python package"
(L86); caption "Everything left of the board runs in one stdlib-only Python package" (L183); "one
small, dependency-free codebase" (L594). Wrong: dataset loading imports numpy
(`mcugrad/data/__init__.py`) and CIFAR augmentation is numpy (`bench/train.py:40-48`); `README.md:121`
says so. Replace, respectively:
```latex
the whole path, from autograd to one static-arena C99 file, in a single codebase whose core needs
only the Python standard library, and checks every stage against
```
```latex
mcugrad puts the whole chain, training included, in one Python package whose core imports only the
standard library (numpy only loads and augments the datasets), with a small C kernel library, so that
```
```latex
Everything left of the board runs in one Python package with a standard-library-only core; the
emitted C99 file is the only artifact that reaches the microcontroller.
```
```latex
A train-to-C99 pipeline for MCU inference fits in one small codebase with a standard-library-only
core and a differential check at every stage.
```

### A4. L54-59, L514-517, L566, L585-587 [S1] TFLM with CMSIS-NN uses both RP2040 cores; "Both boards run single-core" is false
Quotes: "\DevLatRatioRpTflmMnistCnn$\times$ and \DevLatRatioRpTflmCifarMobilenet$\times$ faster
than TFLM with CMSIS-NN kernels" (L56-57); "Both boards run single-core." (L566); "a dual-core
vendor number~\cite{rpi2024tflm}, which we do not compare against" (L586-587).
Wrong: pico-tflmicro at `dfea53b` defines `TF_LITE_PICO_MULTICORE` unconditionally
(`.deps/pico-tflmicro/src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c:42`,
under the comment "Uncomment this to try the experimental dual core support") and on a core without
DSP/MVE launches core 1 for half the output rows (L887-926). The flashed images
`firmware/tflm/rp2040/build-{mnist_cnn,cifar_mobilenet}/mcugrad_tflm_bench.elf` contain
`core1_mat_mul_worker` and `multicore_launch_core1`, called from `arm_convolve_1x1_s8` and
`arm_convolve_1x1_s8_fast` (objdump + addr2line); the `-ref` ELFs do not. `cifar_mobilenet`'s
pointwise convolutions are 1x1; `mnist_cnn` has none, so its TFLM run is single-core in practice.
The CMSIS-NN ratio for CIFAR is therefore single-core mcugrad against partly dual-core TFLM
(conservative for mcugrad, but undisclosed). Second error in L566: on the ESP32-S3 (and ESP32)
FreeRTOS runs both cores (boot banner "cpu_start: Multicore app"; no `CONFIG_FREERTOS_UNICORE`)
and the benchmark is the main task pinned to core 0 (`CONFIG_ESP_MAIN_TASK_AFFINITY_CPU0=y`);
ESP-NN's dual-core mode is opt-in (`esp_nn_dual_core_enable()`) and never called.
Replace L55-59 from "Raspberry Pi Pico it runs" to "every test image." (abstract; A5 has the ESP32-S3 half):
```latex
Raspberry Pi Pico it runs MNIST in \DevRpMcugradMnistCnnMsMedian\,ms and the CIFAR-10 MobileNet in
\DevRpMcugradCifarMobilenetMsMedian\,ms on one core, \DevLatRatioRpTflmMnistCnn$\times$ and
\DevLatRatioRpTflmCifarMobilenet$\times$ faster than TFLM with CMSIS-NN kernels (whose
1$\times$1 convolutions use both cores) and
\DevLatRatioRpTflmRefMnistCnn$\times$ and \DevLatRatioRpTflmRefCifarMobilenet$\times$ faster than
TFLM with reference kernels, with output identical to TFLM's on every test image.
```
Replace L566 "Both boards run single-core.":
```latex
Inference is single-threaded except in TFLM with CMSIS-NN on the RP2040, whose pico-tflmicro build
runs the matrix multiply of 1$\times$1 convolutions on both cores (\texttt{cifar\_mobilenet}'s
pointwise layers; \texttt{mnist\_cnn} has none). On the Espressif parts FreeRTOS runs on both cores
and the benchmark task is pinned to core~0; ESP-NN's optional dual-core mode is off.
```
Replace L585-587 from "and the only published":
```latex
and the only published int8 TFLM figure we found there is a vendor number for person detection
with the same dual-core pico-tflmicro build that is our CMSIS-NN baseline~\cite{rpi2024tflm}; it is
a different model, so we do not compare against it.
```
(L514-517 and L289-296: see A23 and A43.)

### A5. L59-62 (also L275-278, L519-521, L507-509) [S1] ESP32-S3 images kept assertions; the reference-kernel ratios are inflated
Quote: "On an ESP32-S3 it beats TFLM's reference kernels by \DevLatRatioEspTflmRefMnistCnn$\times$
and \DevLatRatioEspTflmRefCifarMobilenet$\times$". Evidence: correction 1 above. Corroboration
(derived from `results/device.csv`): on the original ESP32, whose images have `NDEBUG`, TFLM-ref
takes 4.03x and 3.38x mcugrad's time; TFLM-ref on the ESP32-S3 (144,858 / 858,693 us) is 2.1x and
2.2x **slower** than on the older LX6 at the same 240 MHz (68,791 / 381,941 us), while mcugrad
takes 16% less time there (14,392 vs 17,083 us); the ESP32-S3 TFLM-ref latency scales exactly with CPU clock
(144,858 -> 217,301 -> 434,877 us at 240/160/80 MHz, x1.500 and x3.002,
`results/logs/device/clock{160,80}/tflm_ref/`), so it is executed work, not flash or cache stalls;
under Xtensa emulation (also assertions on) TFLM-ref retires 2.4x the instructions it retires on
ARMv6-M for `mnist_cnn` (`\EmuXtTflmMnistCnnMInstr` 24.3 vs `\EmuArmTflmMnistCnnMInstr` 10.0)
while mcugrad retires 1.06x. The leg-L verdict on the ESP32-S3 very likely survives (4x on the LX6),
but the magnitude in the abstract is not like-for-like and the protocol text says the opposite.
Replace L59-62 (true now):
```latex
On an ESP32-S3, with images that kept ESP-IDF assertions and hence TFLM's kernel debug checks, it
beats TFLM's reference kernels by \DevLatRatioEspTflmRefMnistCnn$\times$ and
\DevLatRatioEspTflmRefCifarMobilenet$\times$; TFLM with the vendor's SIMD ESP-NN kernels is faster
than it, and on CIFAR-10 so is onnx2c's float build.
```
`[IF-ESP-RECAPTURE]`: drop ", with images that kept ESP-IDF assertions and hence TFLM's kernel
debug checks,"; re-check that `\DevLatRatioEspOnnxTwocCifarMobilenet` is still below 1 before
keeping the onnx2c clause. Recapture recipe: in every `firmware/{esp32s3,tflm/esp32s3,onnx2c/esp32s3}/build-*`
dir delete `sdkconfig` (or `idf.py -B <dir> fullclean`) so `sdkconfig.defaults` applies; confirm
`NDEBUG` appears in `compile_commands.json`; re-run `bench/device_run_esp32s3.py` (and `--mhz`,
`--dump` if those logs stay cited); `bench/collect_static.py`; `make -C paper tables figures`.
Replacement for L275-278 is in A20; for L519-521 in A43; for the figure caption in A42.

### A6. L62-63 and Sec. claim [S1] the claim's three protocol deviations are not reported
Quote: "A pre-registered, falsifiable device claim, tested on both boards, holds in all
\DevClaimLegsHolds\ of its leg verdicts." The verdicts are computed as registered, but (i) TFLM's
arena was not right-sized before leg R (A21), (ii) the ESP32-S3 images kept assertions, contrary to
SPEC 3.4's "-O3 and NDEBUG for every image" (A5), (iii) leg F reads linker maps of an earlier build
than the flashed one (A14). Derived re-checks: R with the arena TFLM reported using holds in all 8
comparisons (smallest margin ESP32-S3 `mnist_cnn` vs `tflm_ref`: 31,492 vs 33,792 B, 7%); F from the
maps of the flashed links holds in all 4 cells; L on the ESP32-S3 needs `[IF-ESP-RECAPTURE]`.
Append to L63: "..., with three protocol deviations that we report (Sec.~\ref{sec:claim})." and
insert after L544:
```latex
\textbf{Deviations from the registered protocol.} We report three rather than repair them after the
fact. TFLM's arena was not right-sized on the board, so leg R compares against TFLM's shipped arena;
TFLM reports using \DevRpTflmMnistCnnArenaKb\ and \DevRpTflmCifarMobilenetArenaKb\,KB of it on the
RP2040 (Table~\ref{tab:device}). The ESP32-S3 images kept ESP-IDF assertions
(Sec.~\ref{sec:protocol}), which leaves TFLM's kernel debug checks in its reference-kernel latency
(leg L). Leg F reads the linker maps of an earlier build of the same model sources
(Sec.~\ref{sec:footprint}).
```
`[NEEDS-MACRO: \DevClaim<Board><Model>RUsedArena := _lt_both on static_ram_bytes - arena_capacity_bytes + arena_bytes + stack_bytes;
needs collect_static to keep the log's arena_capacity_bytes]` would let the paragraph add "with the
arena TFLM used, leg R still holds in every cell". `[IF-SIZES-REGEN]` deletes the leg-F sentence;
`[IF-ESP-RECAPTURE]` deletes the assertion sentence.

### A7. L72-75 [S3] two literature figures paraphrased loosely
"attribute up to 65\% of peak memory and 22\% of latency to the TFLM interpreter": MCUNet says
interpreters "increase latency by 22%" (verbatim in `paper/notes/research_round2.md:13`), which is
an 18% share, and speaks of interpreter frameworks generally. "about 35\% flash reduction": the EON
source says "up to 35 %" (`docs/PRIOR_ART.md:34`). Replace:
```latex
(TFLM)~\cite{david2021tflm}. The MCUNet authors report that interpreters take up to 65\% of peak
memory and add 22\% latency~\cite{lin2020mcunet}. Edge Impulse's EON compiler reports a
25--55\% SRAM and up to 35\% flash reduction against TFLM~\cite{hymel2022edgeimpulse}, MLonMCU
```

### A8. L101-104 [S1 today] Contribution 1 coverage (N1)
Quote: "A measurement, over every checkpoint we trained and over untrained controls". `tab:scale`
covers 4 of the 12 committed checkpoints (`results/weights/*.mcg`; `paper/tables/scale_rounding.tex`).
Replace (true now):
```latex
  \item A measurement, over \ScaleRndTrainedModels\ graphs of trained checkpoints and
        \ScaleRndRandinitModels\ untrained controls, of how often float64-derived multipliers
```
`[IF-SCALE-RERUN]`: the original wording becomes true for the 12 committed checkpoints; prefer
"over every trained checkpoint in the artifact and over untrained controls".

### A9. L108-110 [S3] Contribution 3: planner ablation is not "from emitted binaries"
The planner-off arena comes from `results/planner.csv` (`no_planner` peak), not from a linked image;
`tab:ablations` has no planner-off row. Replace:
```latex
        with a fusion ablation from emitted binaries and a planner ablation from the planned
        arenas (Sec.~\ref{sec:footprint}).
```

### A10. L114-125 [S2] claim statement vs. `docs/SPEC.md` section 2, word by word
| element | SPEC section 2 | paper L114-125 | verdict |
|---|---|---|---|
| boards, clocks | "RP2040 (Cortex-M0+ at 125 MHz) and an ESP32-S3 (Xtensa LX7 at 240 MHz)" | same with commas | same; clocks measured 125,000 kHz and 240,000-240,009 kHz |
| graphs, data | "same int8 MNIST-CNN and CIFAR-10 MobileNet graphs over the same flash-resident test images" | identical | same |
| build | "built with the same compiler and optimisation level" | "...optimization level" | same; true for the claimed pairs (RP2040 all `-O3 -DNDEBUG`, `flags.make`; ESP32-S3 every project TU `-O3`). SPEC 3.4 also demands "the same assertion setting" and "NDEBUG for every image": setting equal (on), NDEBUG absent (A5) |
| subject | "mcugrad's generated C99" | "the generated C99" | benign |
| L | "(a) a lower median per-inference latency than TFLM with its portable reference kernels" | "(L) ..." | same |
| R | "(b) a lower peak RAM (static .data+.bss plus stack high-water) than TFLM with either reference or vendor-optimised kernels" | "(R) ..." | same; SPEC's metric definition adds "right-sized ... before the comparison", not done (A21) |
| F | "(c) less model+runtime flash than TFLM with either kernel set" | "(F) less model-plus-runtime flash ..." | same |
| A | "while reporting the identical top-1 accuracy on the embedded test set" | "while (A) reporting output and top-1 accuracy identical to TFLM's reference kernels" | strengthened; matches SPEC's legs paragraph (A = `correct` and `out_hash`) and refutation rule (`acc(mcugrad) != acc(tflm_ref)`). SPEC compares the hash with the host build, `make_tables._leg_a` with `tflm_ref`'s device hash; both hold |
| refutation | "Any one of these, on either board, for either model" | "One cell (one board, one model) failing one leg refutes it, with no averaging" | same |
| inconclusive | "inconclusive (L only: the two runtimes' five run-medians overlap)" | "a latency win whose run-medians overlap is inconclusive" | same (`_leg_l`: min/max ranges overlap, touching included) |
| scope | vendor kernels "reported" (context: latency; (b), (c) name them); "onnx2c ... not part of the statement" | "Vendor-optimized kernels and onnx2c are reported, not claimed." | **contradicts legs R and F two lines earlier** |
| evidence | "judged from results/device.csv and paper/tables/linkmap.tex" | "Leg F is decided from linker maps and legs L, R and A from on-device captures" | same |

Replace L123-124 "Vendor-optimized kernels and onnx2c are reported, not claimed." with:
```latex
Vendor-kernel latency and every onnx2c figure are reported, not claimed.
```

### A11. L198-201 [S3] IR check: n not stated
"after all passes every image keeps its eager argmax" covers 1,000 MNIST and 100 CIFAR images
(`results/ir.csv`). Replace the clause:
```latex
both trained models the trace is bit-identical to eager, and after all passes every one of
\IrMnistCnnN\ MNIST and \IrCifarMobilenetN\ CIFAR-10 images keeps its eager argmax; BatchNorm folding
```

### A12. L224-228 [S2] stale helper list (fact 5)
Quote: "references only \texttt{libgcc} integer helpers (64-bit multiply and shift; division on the
Cortex-M0+)". Since 5f51cf3 `mg_int8.h` (L68-91) splits the SRDHM into 16-bit products on ARMv6-M.
`nm -u` on the **flashed** objects: `firmware/rp2040/build-mnist_cnn{,_nofuse}/.../model.c.o` none;
`build-cifar_mobilenet{,_nofuse,_randinit}/.../model.c.o` only `__aeabi_idiv`;
`firmware/esp32s3/build-*/.../model.c.obj` (and the ESP32 build) none. Fresh compiles for this
review (`-std=c99 -Wall -Wextra -pedantic -Werror -ffreestanding`, `-mcpu=cortex-m0plus -mthumb`
at `-O3` and `-Os` with arm-none-eabi-gcc 15.3.1, xtensa-esp32s3-elf-gcc 14.2.0 at `-O3`, Apple
clang 21 at `-O2`; also `-Wvla`) are warning-free with the same undefined sets. The division is the
average pool (`acc / count`, `model.c` header comment); pico-sdk wraps it onto the RP2040's SIO
divider (`--wrap=__aeabi_idiv` in `link.txt`; `.text.__wrap___aeabi_idiv` in the map).
`results/notes/esp32s3_build.md` (`__ashldi3`) and `results/MILESTONE_7.md`
(`__aeabi_lmul`/`__aeabi_llsl`) describe the pre-rewrite C. Replace L227-228 from "it builds":
```latex
\texttt{xtensa-esp32s3-elf-gcc}, it builds warning-free. On the Xtensa targets it references no
external symbol; on the Cortex-M0+, where the requantization multiply is split into 16-bit
products, it references only \texttt{libgcc}'s integer division (\texttt{\_\_aeabi\_idiv}, for
average pooling in \texttt{cifar\_mobilenet}), which the pico-sdk maps onto the RP2040's hardware
divider.
```
(The xtensa `-pedantic` compile is not in `bench/check_generated_c.sh`, which runs arm and host
only; add it so the sentence stays checked.)

### A13. L243-254 [S2] boards and toolchains
(a) "no hardware divide" is false for the RP2040: it has an SIO hardware divider, and the
`cifar_mobilenet` image uses it (A12); the Cortex-M0+ core lacks a divide instruction. (b) The
original ESP32 used in `tab:device`, `tab:latency` and Fig. `speedup` is never introduced here.
(c) Baseline pins (SPEC section 2 names them) are absent. (d) The original ESP32's flash and RAM
are not from `size -A` (no `.size` file; `bench/collect_static.py:62,166` falls back to the
firmware's printed linker symbols). Replace L243-254 from "RP2040" to "an ESP32-S3 board.":
```latex
RP2040 (Cortex-M0+, 264\,KB SRAM, 2\,MB flash on the Pico; no divide instruction but a
memory-mapped hardware divider, no SIMD, no DWT counter) built with pico-sdk~\cite{picosdk} 2.1.1
and \texttt{arm-none-eabi-gcc} 15.3 at \texttt{-O3}; ESP32-S3 (Xtensa LX7, 512\,KB SRAM) built with
ESP-IDF~\cite{espidf} v5.5.5. TFLM is pico-tflmicro at \texttt{dfea53b} on the RP2040 and
esp-tflite-micro 1.3.8 with ESP-NN 1.4.1 on the Espressif parts. An original ESP32 (WROVER module,
Xtensa LX6, 240\,MHz), added after the claim was registered and outside it, runs the same ESP-IDF
projects. Flash and static RAM come from each toolchain's \texttt{size -A} of the linked ELF,
captured under \texttt{results/sizes/}; for the original ESP32 they are the image length and linker
symbols its firmware prints. The GNU \texttt{ld} map of each link attributes every flash byte to the
\emph{model} (weights, requantization tables), the \emph{runtime} (kernels, interpreter), the
\emph{platform} (SDK, C library, harness) or the embedded \emph{test set}~\cite{banbury2021micronets},
with groups summing to the total of the link they are read from. Runtimes are compared on model plus
runtime. Latency, on-device accuracy and stack are captured on a Raspberry Pi Pico~WH, an ESP32-S3
board (chip revision v0.2, 8\,MB PSRAM) and the original ESP32.
```
Sources: `firmware/rp2040/build-mnist_cnn/generated/pico_base/pico/version.h` (2.1.1),
`CMakeCache.txt` (gcc 15.3.1), boot banners (v5.5.5), `firmware/tflm/esp32s3/dependencies.lock`
(1.3.8, 1.4.1), `results/logs/device/esp32s3_board_info.txt`, `results/hardware_report.tex`.

### A14. L246-251, L413-415, L428-430, L529-541, L582-584 [S1] the linker-map split is not of the flashed images
`results/sizes/linkmap.csv` (source of `tab:linkmap`, every `\Linkmap*` macro and leg F) was last
written 2026-10-10 15:35 (a9c929e): before harness v2 (c97ca91, 16:09) and before the ESP32-S3
`-O3` change (84b7d24, 16:10); its TFLM and onnx2c rows are older (575a3e3, 2026-09-26). Its group
sums no longer equal the committed `.size` totals, breaking the invariant `LINKMAP.md` and L250-251
state: +1,288 to +1,296 B for every RP2040 mcugrad link, +3,996 to +14,496 B for the ESP32-S3
mcugrad links, +1,440 to +10,736 B for the ESP32-S3 baselines (derived). The maps of the flashed
links are still in `firmware/**/build-*/` (dated 2026-10-13). Re-attributing them with
`bench.collect_linkmap.attribute` (printed only, nothing written; table D2 below): the RP2040
model+runtime figures do not move by more than 12 B (abstract numbers stand), but on the ESP32-S3
mcugrad's M+R is 14,324 B for `mnist_cnn` (paper: `\LinkmapEspMcugradMnistCnnModelRuntimeKb`=11)
and 63,081 B for `cifar_mobilenet` (paper: `\LinkmapEspMcugradCifarMobilenetModelRuntimeKb`=49),
onnx2c's 14,658 and 63,142 B; TFLM's within 2 B. Leg F holds in all four cells either way. Also the
RP2040 TFLM, TFLM-ref and onnx2c `.size` files are 2026-09-22/24 builds: the flashed images are
1,184-1,308 B larger in flash (UART `flash_bytes`, map totals) and 8 B larger in static RAM.
Fix (no paper text): rewrite the six RP2040 baseline `.size` files from the ELFs in
`firmware/{tflm,onnx2c}/rp2040/build-*/` (the flashed images), then `python3 bench/collect_linkmap.py`
(it refuses to write while a map total differs from its `.size`), `python3 bench/collect_static.py`,
`make -C paper tables`. Until then, true-now text for L529-531:
```latex
\texttt{mnist\_cnn}), so leg A holds bit-exactly, not only in accuracy. Leg F is decided from the
linker maps of the size refresh that preceded the harness-v2 rebuild of the flashed images, and
reads \DevClaimRpMnistCnnF, \DevClaimRpCifarMobilenetF,
```
and for the `tab:linkmap` caption (L413-415) end: "Groups sum to the total of the link they were
read from." `[IF-SIZES-REGEN]`: L246-251, L413-415, L529-541 and L582-584 are true as written
(with A13's ESP32 clause), and L434-435 becomes a two-model tie (A33).

### A15. L257-260 [S1] the capture path described is not the one used
Quote: "\texttt{make measure} builds an image, flashes it, captures the serial log and writes it
with a provenance sidecar". The committed captures were made by `bench/device_run_rp2040.py` and
`bench/device_run_esp32s3.py` (commits 9075222, 29322f3, d0e5d2d; `.build.txt` transcripts show
`cmake --build` / `idf.py -B ... build` then `picotool load` / `idf.py flash`); there is no
`.meta.json` anywhere under `results/logs/device/` (0 files), and `bench/collect_static.py:42-45`
says `*.meta.json` "are never evidence". Replace L257-260:
```latex
One path leads into \texttt{results/device.csv}: a per-board runner
(\texttt{bench/device\_run\_rp2040.py}, \texttt{bench/device\_run\_esp32s3.py}) builds each image in
its build directory, flashes it, captures the serial log from boot to the done marker, and captures
it once more after a reset; \texttt{bench/collect\_static.py} merges the logs and \texttt{size -A}
files; \texttt{bench/make\_tables.py} renders the tables and macros; no value is typed.
```

### A16. L262 [S2] "frozen at tag \texttt{fin-m2}"
No such tag (correction 2). Replace the parenthesis:
```latex
\textbf{Harness v2} (every capture reports \texttt{harness\_version=2}; the firmware sources in git
are unchanged from commit \texttt{c26cbf8}, made before any capture, except one hook compiled out on
these boards). Each
```
Alternative: create the tag at `c26cbf8` and keep "frozen at tag \texttt{fin-m2} before any capture"
(the Espressif banners still say the trees were dirty; nothing records the RP2040 build commit).

### A17. L268-270 [S3] what the hash covers and what it is checked against
The firmware hashes each pass, prints the first pass's hash and `out_hash_runs_equal`
(`bench_main.c:109-170`); all 96 committed captures print `out_hash_runs_equal=1`. No step of the
capture path compares it with the host; leg A compares it with TFLM-ref's device hash. It does equal
the host build's for all five mcugrad models (`results/logs/host/mcugrad_host_*.log`), and the
ESP32-S3 per-image dumps match host logits image for image (C2). Replace L268-270 from "An FNV-1a":
```latex
An FNV-1a hash over every output byte of a pass, computed outside the timer, is printed with a flag
that every pass hashed alike; it equals the host build's hash, so output identity is tested on the
device.
```

### A18. L270-271 [S2] which stack mark is reported
Quote: "The stack is painted before the warm-up and read right after the loop." That describes
`stack_infer_bytes`. The reported `Stack (B)` column and leg R use `stack_high_water_bytes`, which is
the maximum of the boot mark (painted in `main()` / FreeRTOS fill) and the post-run mark, read after
the results are printed (`firmware/rp2040/main.c:37-57`, `firmware/esp32s3/main/main.c:63-83`,
`bench_main.c:146-158`). Replace:
```latex
The stack is painted at boot and again before the warm-up; the high-water mark we report, and use
for peak RAM, covers the whole run, boot and result printing included, while a second mark read right
after the loop isolates warm-up and timed passes.
```

### A19. L274-275 [S3] "shares ... median code"
TFLM's loop lives in `firmware/tflm/common/tflm_main.cc`, a mirror of `bench_main.c`, not shared
code; testset and board hooks are shared (`firmware/tflm/rp2040/CMakeLists.txt:86-89`). Replace:
```latex
\textbf{Like-for-like.} Every runtime compiles the same \texttt{testset.c} and board hook file, with
the same \texttt{BENCH\_RUNS}, warm-up rule and median code (TFLM's harness mirrors the shared loop).
```

### A20. L275-278 [S1] "is \texttt{-O3} with assertions off" (correction 1)
Replace L275-278 from "RP2040 images":
```latex
RP2040 images are \texttt{-O3 -DNDEBUG}. Every ESP32-S3 image compiles the code under test at
\texttt{-O3} (the TFLM component forces it itself; ESP-IDF and ESP-NN keep their own
\texttt{-O2}), but the captured images were built from build directories whose cached configuration
predates our assertion change, so all of them, TFLM included, have ESP-IDF assertions enabled (no
\texttt{NDEBUG}); the original ESP32's images have them disabled. The setting is the same for every
runtime, but only TFLM's kernels contain debug checks (in its tensor-offset helper), so the ESP32-S3
reference-kernel ratios overstate the gap to a build without them (Sec.~\ref{sec:claim}).
```
`[IF-ESP-RECAPTURE]`:
```latex
RP2040 images are \texttt{-O3 -DNDEBUG}; every ESP32-S3 image compiles the code under test at
\texttt{-O3} with assertions off (the TFLM component forces \texttt{-O3} itself; ESP-IDF and ESP-NN
keep their own \texttt{-O2}): we raised mcugrad and onnx2c to the baseline's level rather than
lowering TFLM.
```

### A21. L278-280 [S1] "TFLM's arena is right-sized on the device by a two-pass run"
False: every TFLM capture prints `arena_capacity_bytes=47744` (`mnist_cnn`) or `98304`
(`cifar_mobilenet`), the shipped defaults of `firmware/tflm/models/*_model.h:15`; no first-pass
(`loose/`) log exists; `results/device.csv` TFLM `static_ram_bytes` include those arenas. It also
contradicts L296-298, which is right. `\StaticRamRpTflmMnistCnnTightArena` comes from
`results/sizes/tflm/rp2040_mnist_cnn.tight-arena-10368.size` (6561a71, 2026-09-22, built with the
host-measured 10,368 B arena in `firmware/tflm/rp2040/build-mnist_cnn-tight`, pre-harness-v2, never
flashed); the arena TFLM reports on the board is smaller (9,588 B RP2040, 9,532 B ESP32-S3: 32-bit
pointers). Replace L278-280 from "TFLM's arena":
```latex
TFLM's arena was not right-sized on the board: every TFLM capture ran with the capacity it ships
with and reports the arena it used (Table~\ref{tab:device}). Inference runs on one core except in
TFLM with CMSIS-NN on the RP2040 (Sec.~\ref{sec:claim}). Vendor-kernel builds otherwise follow the
same protocol.
```
`[IF-TIGHT-RERUN]` (two-pass run of `make measure --tight-arena` on both boards): the original
sentence.

### A22. L282-287 [S1] acceptance gate, sidecar and footnotes do not exist
No gate ran (the runners only require the begin/done markers; `collect_static.py` takes the board
from the file name), no sidecar exists (A15), and the paper has no footnotes. What does hold for all
committed captures: begin and done markers, no `MCUGRAD_ERROR`/`MCUGRAD_WARN` line, `runs=5`, the
built `n_images`, measured clocks as requested. The original ESP32's logs print `board=esp32s3`
(`BENCH_BOARD="esp32s3"` is hard-coded in `firmware/esp32s3/main/CMakeLists.txt:9`), so a
"board as requested" gate would have rejected them. Replace L282-287:
```latex
\textbf{Acceptance and provenance.} No capture was discarded. Every committed capture has its begin
and done markers, no error or warning line, the requested model and clock, and the built pass and
image counts (the original ESP32's logs print the ESP32-S3 board string the firmware hard-codes; the
runner records the board). Provenance is the build transcript beside each log and, on the Espressif
boards, the git description in the boot banner; the RP2040 logs carry no commit.
```

### A23. L289-296 [S2] baselines: dual-core build undisclosed; "three ways" lists four builds
Replace L292-296 from "It is built":
```latex
It is built four ways: reference kernels on the host; CMSIS-NN kernels on the RP2040
(\texttt{pico-tflmicro}~\cite{picotflmicro}, whose 1$\times$1-convolution matrix multiply runs on
both cores); ESP-NN kernels on the ESP32-S3~\cite{esptflitemicro,espnn}; and, so that the latency
comparison can separate interpreter overhead from kernel quality, reference kernels on both boards.
The TFLM
```

### A24. L323-326 [true now; S2 after `[IF-SCALE-RERUN]`]
"four trained checkpoints (\texttt{mnist\_cnn} seeds 0--2, \texttt{cifar\_mobilenet} seed~0)" will
be wrong once the run lands. `[IF-SCALE-RERUN]` replacement:
```latex
We ran it on \ScaleRndAllModels\ graphs: every trained checkpoint in the artifact (the five- and
ten-epoch \texttt{mnist\_cnn} seeds, \texttt{cifar\_mobilenet} seeds 0--2 and the trained
\texttt{resnet8}), each fused and unfused (\ScaleRndTrainedModels\ graphs, Table~\ref{tab:scale}),
and \ScaleRndRandinitModels\ untrained controls (three seeds each of
\texttt{mnist\_cnn}, \texttt{cifar\_mobilenet} and \texttt{resnet8}, fused and unfused).
```
Also re-verify "(one weight of one untrained checkpoint, counted in its fused and unfused graph)"
(L328-329): true today (`mnist_cnn-randinit-s2` fused and unfused are the only rows with
`weights_diff`>0 at HEAD).

### A25. L330-331 [S3] trained-graph bound uses the all-graphs macro
"in the trained graphs, each by at most \ScaleRndAllMaxRelMult\ relative" prints 1.3e-7, the
maximum over all 26 graphs; the trained maximum is `\ScaleRndTrainedMaxRelMult` (1.2e-7). Replace
`\ScaleRndAllMaxRelMult` by `\ScaleRndTrainedMaxRelMult` in L331.

### A26. L336-337 [S3] "Accuracy is unchanged because the flips cancel." (Q8)
Two flips with Delta-acc 0 can also be wrong-to-wrong; the causal claim is not shown. Replace:
```latex
\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips\ images change predicted class, and accuracy is unchanged.
```

### A27. L355-356 [true now; false after `[IF-SCALE-RERUN]`]
"and the trained ResNet-8 has not been quantized" becomes false when the scale study quantizes
`cifar10_resnet-sgd-s0`. `[IF-SCALE-RERUN]` replacement:
```latex
residual \texttt{add} has no TFLM check yet, and the trained ResNet-8 is quantized only inside the
scale study, not emitted or run against TFLM.
```
L581 and L371 ("report no int8 accuracy for it") then need A47's check.

### A28. L391-394 [S3] "every emitted image"
The CIFAR firmware embeds 400 images (`results/codegen.csv` `testset_n`); the host check covers
1,000. Replace "on every emitted image of every model" with "on every image checked, for every
model".

### A29. L396-400 [S2] fuzz campaign predates the shipped kernels (N2)
`results/fuzz_codegen.csv` and `results/notes/fuzz_codegen.md` were last changed 2026-09-26
(20af5bf); the requantization and conv-loop rewrite that produced today's `model.c` is 5f51cf3
(2026-10-03). Finding 3 was in code generation (helper pasting), so "upstream" is loose (the notes
say "upstream ... or in whether the C compiles at all"). Replace L396-400 (true now):
```latex
\textbf{Random-model fuzzing.}\label{sec:fuzz} On the compiler before the kernel rewrite that
produced the shipped C, \FuzzModels\ seeded random CNNs, with fusion on or off and per-channel or
per-tensor weights, all compiled under \texttt{-Werror}, and \FuzzBytesDiff\ of \FuzzBytes\ output
bytes over \FuzzInputs\ inputs differed from the simulator (\texttt{results/notes/fuzz\_codegen.md}).
The campaign fixed four compiler bugs, none in a kernel or the planner; weights and data are random,
so it tests the compiler, not accuracy.
```
`[IF-FUZZ-RERUN]`: drop "On the compiler before the kernel rewrite that produced the shipped C,".

### A30. L404-408 [S2] `tab:device` caption
"its Arena cell is --- because its interpreter sizes the arena at run time (the host-measured
right-sized figure is in the text)": the table prints 44 and 9 for TFLM, the arena TFLM reported
using on the board (`collect_static.py:160-161`). "from the linked ELFs" is not true for the ESP32
rows (A13). Replace the caption:
```latex
\centering\caption{Flash excluding the embedded test set (so still including SDK, C library and
harness), static RAM (.data + .bss, including the arena) and arena, in KB, from the linked ELFs (the
original ESP32: from the image length and linker symbols its firmware prints). TFLM's static RAM
includes its shipped, over-provisioned arena; its Arena cell is the arena it reported using on the
board. Arena is not one quantity across runtimes. ---: the image does not link.}
```

### A31. L419 [S2] "All images in Table~\ref{tab:device} link"
onnx2c `cifar_mobilenet` on the ESP32 does not link (`results/logs/device/onnx2c/esp32_cifar_mobilenet.build.txt:129-133`:
"region `dram0_0_seg' overflowed by 29392 bytes"). Replace:
```latex
Every image in Table~\ref{tab:device} links except onnx2c's \texttt{cifar\_mobilenet} on the
original ESP32, whose static RAM exceeds the chip's DRAM, and Table~\ref{tab:linkmap} splits each
one's flash by the linker map.
```

### A32. L424-425 [S3] "The model constants are of similar size"
TFLM's are 1.40x and 1.46x mcugrad's (derived from `\LinkmapRp*Model`). Replace:
```latex
cores~\cite{...}. The model constants differ far less than the runtime does
(\LinkmapRpMcugradMnistCnnModel\ against \LinkmapRpTflmMnistCnnModel\,B for \texttt{mnist\_cnn}; the
flatbuffer adds per-tensor metadata); the difference is runtime code,
```
(keep the existing citation list and the rest of the sentence).

### A33. L434-435 [S2] broken `\ref` (fact 6) and "order the same way" (N10a)
The source has a literal backslash-newline before "ef{sec:claim}"; the PDF prints "(Sec. efsec:claim)"
(`pdftotext`, page 5). In the committed table onnx2c's ESP32-S3 `mnist_cnn` M+R is 111 B below
mcugrad's (11,546 vs 11,657 B, both print 11), so the order differs from the RP2040's; on the
flashed links mcugrad is 334 B and 61 B below onnx2c (D2): a tie at KB resolution. Replace L434-435
from "The ESP32-S3 rows":
```latex
On the ESP32-S3, above a larger ESP-IDF platform, mcugrad again needs a fraction of TFLM's
model-plus-runtime flash (Sec.~\ref{sec:claim}); against onnx2c the two print equal for
\texttt{mnist\_cnn} (\LinkmapEspMcugradMnistCnnModelRuntimeKb\ and
\LinkmapEspOnnxTwocMnistCnnModelRuntimeKb\,KB).
```
`[IF-SIZES-REGEN]`: "...against onnx2c the two tie on both models (...for \texttt{mnist\_cnn},
\LinkmapEspMcugradCifarMobilenetModelRuntimeKb\ and \LinkmapEspOnnxTwocCifarMobilenetModelRuntimeKb\,KB
for \texttt{cifar\_mobilenet})."

### A34. L447-450 [S3, addition] onnx2c's own output is not portable across the boards
Device evidence the paper does not use: onnx2c `cifar_mobilenet` hashes `705d9171` on the RP2040
(soft float, 333 correct) and `5cb4b334` on the ESP32-S3 (334 correct), the latter equal to the
host build (`results/logs/host/onnx2c_host_cifar_mobilenet.log`); `mnist_cnn` agrees on all boards.
Insert after "...on some of the \HostTflmNCifarMobilenet\ emitted images":
```latex
, and its own output differs between boards (output hash \DevRpOnnxTwocCifarMobilenetOutHash\ on the
RP2040, \DevEspOnnxTwocCifarMobilenetOutHash\ on the ESP32-S3; accuracy
\DevRpOnnxTwocCifarMobilenetAcc\ and \DevEspOnnxTwocCifarMobilenetAcc\%)
```

### A35. L454-455 [S3] `tab:ablations` caption
"Fusion and planner ablations from emitted binaries": every row has Planner = on
(`paper/tables/ablations.tex`); the planner ablation is in the text from `results/planner.csv`.
Replace:
```latex
\centering\caption{Fusion ablation from emitted binaries: planned arena and flash excluding the test
set (KB) of the linked images, fused and unfused. The planner ablation (no buffer reuse) is in the
text.}
```
(Optionally drop the constant Planner column in `make_tables.ablations`.)

### A36. L467-468 [S3] "Accuracy drops by ... from the extra rounding" (M7)
One and two images of 1,000 (`results/codegen.csv`); the device shows the same one-image differences
(981 vs 982, 332 vs 333). Replace:
```latex
Accuracy differs by \CodegenMnistCnnNofuseAccDrop\ and \CodegenCifarMobilenetNofuseAccDrop\,pp on
\CodegenMnistCnnN\ images, below what this $n$ resolves; the unfused models remain bit-exact against
the simulator.
```

### A37. L471 [S2] "With no board available for this paper" (stale)
Replace:
```latex
Before the boards were available, we ran the cross-compiled images under QEMU
(\texttt{results/notes/emulation.md}); we keep those runs as a board-independent correctness check
and work count.
```

### A38. L477-479 [S2] "including the \texttt{libgcc} helpers it needs on the Cortex-M0"
No 64-bit helper remains (A12). The QEMU ARMv6-M build links stock libgcc (software
`__aeabi_idiv`; `results/notes/emulation.md:279-282`), the Pico build the SIO divider; both are
bit-exact against the host (`results/emulated.csv`; device hash = host hash). Replace L477-479 from
"The wide-integer":
```latex
The requantization path, including its 16-bit-product split on ARMv6-M and \texttt{libgcc}'s
software division in \texttt{cifar\_mobilenet}, is therefore exact on both ISAs; on the Pico the same
division runs on the RP2040's hardware divider, and the output hash still equals the host build's
(Sec.~\ref{sec:claim}).
```

### A39. L489 [S3] mixed-ISA range still printed (round-1 S9)
"(\EmuXtRatioMnistCnn$\times$ and \EmuXtRatioCifarMobilenet$\times$ fewer;
\EmuRatioMin--\EmuRatioMax$\times$ over both ISAs)": L499 says counts are not comparable across ISAs.
Replace with "(\EmuXtRatioMnistCnn$\times$ and \EmuXtRatioCifarMobilenet$\times$ fewer)".

### A40. L490-495 [S1] false re-run statement (fact 3) and stale hypothesis wording
Quote: "The ESP32-S3 images were rebuilt with the flags of Sec.~\ref{sec:protocol} and the counts
re-run; every Xtensa figure here comes from that run". `results/emulated.csv` last changed in
5f51cf3 (2026-10-03); `results/logs/emu/xtensa_mcugrad_*` are dated 2026-10-03 and
`xtensa_tflm_*` 2026-09-24, both before the flag change; the mcugrad app was ESP-IDF `-O2` with
assertions on, the TFLM component `-O3` (brief, fact 3; `results/notes/emulation.md:258`). L490 is
an orchestrator comment that should go. Replace L490-495 (true now):
```latex
The Xtensa counts come from images built before the flag change of Sec.~\ref{sec:protocol}: the
generated C at ESP-IDF's \texttt{-O2}, the TFLM component at its own \texttt{-O3}, both with ESP-IDF
assertions enabled, which keeps TFLM's kernel debug checks (in its tensor-offset helper) in the TFLM
count; the ESP32-S3 board images share that assertion setting. We do not generalize across ISAs.
```
`[IF-EMU-RERUN]` (the rerun must start from a fresh `sdkconfig`; the emu runner's guard, 7694d93,
requires `ASSERTIONS_DISABLE`):
```latex
A first set of Xtensa runs had the generated C at \texttt{-O2} and assertions compiled in, which
keeps TFLM's kernel debug checks in its count; the ESP32-S3 images were then rebuilt at
\texttt{-O3} with assertions off and the counts re-run, and every Xtensa figure here comes from that
run. We do not generalize across ISAs.
```
If the emulation is re-run but the board is not re-captured, add: "The ESP32-S3 board images, unlike
these, kept assertions (Sec.~\ref{sec:protocol})."

### A41. after L489 [S3, addition] the board corroborates the counts (fact 3)
```latex
The board latencies bear the counts out: on the RP2040, TFLM with reference kernels takes
\DevLatRatioRpTflmRefMnistCnn$\times$ and \DevLatRatioRpTflmRefCifarMobilenet$\times$ mcugrad's time
against \EmuArmRatioMnistCnn$\times$ and \EmuArmRatioCifarMobilenet$\times$ its instructions under
ARMv6-M emulation, and on the ESP32-S3, whose images likewise kept assertions,
\DevLatRatioEspTflmRefMnistCnn$\times$ and \DevLatRatioEspTflmRefCifarMobilenet$\times$ against
\EmuXtRatioMnistCnn$\times$ and \EmuXtRatioCifarMobilenet$\times$.
```
`[IF-EMU-RERUN]` without `[IF-ESP-RECAPTURE]`: keep only the RP2040 half (the Xtensa builds would
then differ in assertion setting). With both: keep both halves and drop "whose images likewise kept
assertions". `[NEEDS-MACRO: _BOARD["esp32"]="Wr" -> \DevLatRatioWrTflmRef{MnistCnn,CifarMobilenet}]`
would allow ", and \DevLatRatioWrTflmRefMnistCnn$\times$ and \DevLatRatioWrTflmRefCifarMobilenet$\times$
on the original ESP32, built without them".

### A42. L507-509 [S3] Fig. `speedup` caption
The caption omits the two qualifiers the bars need. Append before "Generated from":
```latex
ESP32-S3 images kept ESP-IDF assertions (Sec.~\ref{sec:protocol}); TFLM's CMSIS-NN build runs
1$\times$1 convolutions on both RP2040 cores.
```

### A43. L514-523 [S1] RP2040 and ESP32-S3 ratio sentences (A4, A5) and the uninterpreted onnx2c result
Replace L514-523 from "On the RP2040, TFLM takes" to "\DevLatRatioEspOnnxTwocCifarMobilenet$\times$.":
```latex
On the RP2040, TFLM takes \DevLatRatioRpTflmMnistCnn$\times$ (\texttt{mnist\_cnn}) and
\DevLatRatioRpTflmCifarMobilenet$\times$ (\texttt{cifar\_mobilenet}) mcugrad's latency with CMSIS-NN
kernels, although pico-tflmicro runs \texttt{cifar\_mobilenet}'s 1$\times$1 convolutions on both
cores, \DevLatRatioRpTflmRefMnistCnn$\times$ and \DevLatRatioRpTflmRefCifarMobilenet$\times$ with
reference kernels, and onnx2c, whose QDQ graph runs in soft float on the M0+,
\DevLatRatioRpOnnxTwocMnistCnn$\times$ and \DevLatRatioRpOnnxTwocCifarMobilenet$\times$. On the
ESP32-S3 the reference-kernel ratios are \DevLatRatioEspTflmRefMnistCnn$\times$ and
\DevLatRatioEspTflmRefCifarMobilenet$\times$, inflated by the debug checks its assertion-enabled TFLM
build keeps (Sec.~\ref{sec:protocol}); TFLM with ESP-NN's SIMD kernels takes only
\DevLatRatioEspTflmMnistCnn$\times$ and \DevLatRatioEspTflmCifarMobilenet$\times$ mcugrad's scalar C.
onnx2c takes \DevLatRatioEspOnnxTwocMnistCnn$\times$ and \DevLatRatioEspOnnxTwocCifarMobilenet$\times$:
the LX7's single-precision FPU executes the float32 arithmetic the M0+ emulates in software, so on
\texttt{cifar\_mobilenet} onnx2c is faster than mcugrad's int8 C, at
\DevPeakRamEspOnnxTwocCifarMobilenet\ against \DevPeakRamEspMcugradCifarMobilenet\,KB of peak RAM and
with output that is not the integer program's.
```
Evidence for the FPU clause: the flashed onnx2c ESP32-S3 object uses hardware float instructions
(1,548 `mul.s`/`madd.s`/`add.s`/`lsi`/`ssi`, objdump) and leaves only `__divsf3` and `roundf`
undefined; the RP2040 object calls `__aeabi_fmul`, `__aeabi_fadd`, ... (`nm -u`).
`[IF-ESP-RECAPTURE]`: drop ", inflated by ... (Sec.~\ref{sec:protocol})".

### A44. L525-527 [S2] peak RAM "against ... for TFLM" without the arena caveat
TFLM's peak RAM includes the shipped 47,744 / 98,304 B arena (A21). Replace L525-527 from "Peak":
```latex
Peak RAM on the RP2040 is \DevPeakRamRpMcugradMnistCnn\ and \DevPeakRamRpMcugradCifarMobilenet\,KB
against \DevPeakRamRpTflmMnistCnn\ and \DevPeakRamRpTflmCifarMobilenet\,KB for TFLM with its shipped
arena, of which it used \DevRpTflmMnistCnnArenaKb\ and \DevRpTflmCifarMobilenetArenaKb\,KB.
```

### A45. L546-547 and `paper/tables/device_latency.tex:27` [S2] `tab:latency` caption and its [MEASURE] cells
"stack high-water per image": the column is the whole-run mark (A18). The `esp32 / onnx2c /
cifar_mobilenet` row prints `[MEASURE]` three times although the image cannot link (A31), which the
Artifact paragraph (L590-591) defines as "no committed capture supports". Replace the caption:
```latex
\centering\caption{On-device median latency (median of five run-medians), accuracy and stack
high-water mark (whole run, boot and printing included), from results/device.csv; nothing is
estimated or taken from emulation. n/a: the image does not link.}
```
and render that row `n/a` (code: e.g. `collect_static` writes a `DOES NOT LINK` status when the
build transcript contains "overflowed", and `make_tables` maps it to `n/a`; or omit the row as the
randinit rows are omitted).

### A46. L569-572 [S2] stale size provenance (fact 7)
Quote: "The static footprints were re-captured on 2026-10-10 ... the harness freeze rebuilds every
image once more, so the footprint macros move with it." True provenance (`git log` per file):
RP2040 mcugrad `.size`: 2026-10-14 (d0e5d2d), from the flashed ELFs (built 2026-10-13); every
ESP32-S3 `.size` (four runtimes): 2026-10-13 (0692293), from the flashed ELFs; RP2040 TFLM /
TFLM-ref / onnx2c `.size`: 2026-09-22/24 (6561a71, 216eba5), pre-harness-v2; original ESP32: no
`.size`, firmware-printed values; `linkmap.csv`: 2026-10-10 15:35 (a9c929e), pre-harness-v2 and
pre-`-O3` for mcugrad, 2026-09-26 maps for the baselines; `tight-arena-10368.size`: 2026-09-22.
Replace L569-572 (true now):
```latex
Static footprints of every mcugrad image and every ESP32-S3 image come from the ELFs that were
flashed; the RP2040 TFLM and onnx2c size files and the linker-map split
(\texttt{results/sizes/linkmap.csv}) come from earlier builds of the same model sources, before the
harness-v2 rebuild, and the original ESP32's figures are those its firmware prints.
```
`[IF-SIZES-REGEN]`:
```latex
Every footprint figure comes from the size files and linker maps of the images that were flashed
(\texttt{results/sizes/}), except the original ESP32's, which its firmware prints.
```

### A47. L581 [S2 today] "The scale-precision study covers three architectures"
Trained coverage is two today (`resnet8` only as untrained controls). Replace (true now): "covers
two trained architectures (three with the untrained controls) and one requantization scheme".
`[IF-SCALE-RERUN]`: true as written. Then also re-check L371 "report no int8 accuracy for it":
`tab:scale` prints only Delta-acc, so it stays true unless `scale_rounding.tex` gains accuracy
columns.

### A48. L589-591 and L593-600 [S2] Artifact paragraph and conclusion
Artifact: figures are made by `make -C paper figures`, not `tables` (`paper/Makefile`); the
`[MEASURE]` definition mislabels the non-linking row (A45). Replace L589-591:
```latex
\textbf{Artifact.} \texttt{make -C paper tables figures} regenerates every table, figure and scalar
here from committed measurement files~\cite{acmbadging,pineau2021reproducibility}; a cell marked
n/a is an image that does not link.
```
Conclusion: "so the pre-registered claim holds on both boards" does not follow from beating TFLM with
CMSIS-NN (the claim's latency leg is against reference kernels; vendor latency is reported, not
claimed); "faster than TFLM even with CMSIS-NN kernels" is RP2040-only and against a partly
dual-core build; the ESP32-S3 result (ESP-NN faster) is missing. Replace L595-600 from "The checks
found":
```latex
The checks found one portability rule: requantization multipliers must be derived from float32
scales, or a runtime silently disagrees with TFLM on a measurable fraction of images, occasionally in
the predicted class, while agreeing on accuracy. On the RP2040 the generated code needs a fraction of
the interpreter's model-plus-runtime flash and, against onnx2c, of the RAM, and it is faster than
TFLM even with CMSIS-NN kernels on two cores; on the ESP32-S3, TFLM with ESP-NN's SIMD kernels is
faster than it. The pre-registered claim, on reference-kernel latency and on RAM and flash against
both kernel sets, holds in all \DevClaimLegsHolds\ legs on both boards.
```

Not separately listed (cosmetic): L490 `% ORCHESTRATOR` comment (A40); abstract length (N3, part B).

---

## `\todo{MEASURE}` that still print
1. `tab:latency`, row `esp32 & onnx2c & cifar_mobilenet`: `[MEASURE]` in Latency, Acc and Stack
   (`paper/tables/device_latency.tex:27`; PDF page 6). The text explains the cause (L513-514
   and the figure caption: does not link), but the Artifact paragraph's definition of `[MEASURE]`
   ("no committed capture supports") is wrong for it: no capture can exist. Fix in A45/A48.
2. L590, Artifact paragraph: prints "[MEASURE]" literally as the definition. Intentional; goes away
   with A48.
No `\Energy*` macro (all `\todo{MEASURE}`) and neither `\DevRowsMeasured` nor `\DevRowsTotal`
(32 of 33) is used in `main.tex`.

---

## (B) Status of round-2 items (`paper/notes/review_round2.md`)

| item | status today | evidence (one line) |
|---|---|---|
| N1 coverage "every checkpoint we trained" | open; resolvable | L101 unchanged; `tab:scale` has 4 of 12 committed checkpoints; background run adds the 8 others `[IF-SCALE-RERUN]`; same for L581 |
| N2 version skew | open, changed shape | mcugrad (both boards) and all ESP32-S3 `.size` now from flashed ELFs; `linkmap.csv` (10-10, pre-v2, ESP `-O2`) and RP2040 baseline `.size` (09-22/24) are not; helper text L227-228/L477-479 stale; fuzz (09-26) and Xtensa emu (10-03/09-24) predate the rewrite/flag change |
| N3 abstract over-hedged | open, worse | about 266 words and 21 numeric macros (was about 210 and 14) |
| N4 title vs "not new" | open | L28-29 unchanged |
| N5 "ONNX float64 initializer" | resolved | sentence gone (`grep`) |
| N6 page budget, two flash tables | open | `tab:device` and `tab:linkmap` both kept; L430 justification kept; build is 10 pages |
| N7 test-split selection overreach | resolved | L371-373 no longer claims no inflation |
| N8 training not reproducible at HEAD | partly resolved | Artifact paragraph no longer claims retraining regenerates the checkpoints; no per-checkpoint SHA statement |
| N9 anonymity | open | name, e-mail, "TODO Affiliation" (L31-32); repository paths at L316, L399, L444, L472, L571 |
| N10a ESP32-S3 "same ordering" | open, plus broken `\ref` | committed: onnx2c 111 B below mcugrad (ESP `mnist_cnn`); flashed links: mcugrad 334 B / 61 B below onnx2c: a tie |
| N10b journal inline numbers | open (journal) | `paper/journal/main.tex:594-597` still types 2096/2272/1488/1520/1184 |
| N10c adversarial planner sets | open | not in the conference paper |
| Q1 which checkpoints in `tab:scale` | open; answerable on run completion | 4 today; all 12 committed after `[IF-SCALE-RERUN]` |
| Q2 which compiler version do the size tables describe | partly answerable, not stated | `tab:device`: flashed ELFs except RP2040 baselines (09-22/24) and ESP32 (UART); `tab:linkmap`: 10-10 harness-v1 links (ESP `-O2`) |
| Q3 what the libgcc-helper sentence still tests | open in paper; answered by evidence | no 64-bit helper; QEMU M0 used libgcc's software division, the Pico the SIO divider; both bit-exact vs host |
| Q4 was the rewrite tuned on the ARMv6-M count; held-out measure? | newly answerable from device data | RP2040 board ratios 3.94/3.28 vs emulated 3.64/3.05: a measure the tuning never saw agrees; Xtensa confounded by assertions (ESP32 with `NDEBUG`: 4.03/3.38) |
| Q5 fuzz re-run on SPLIT16 / structured exhaustive check | partly answered | limb-boundary cross-product test since 5f51cf3 (`tests/test_int8_kernels.py:59-62`); 1,000-model re-run in progress |
| Q6 fuzzer sensitivity | open | no mutation or injection experiment found |
| Q7 exporter vs TensorFlow's converter | open | nothing in the paper or `results/` |
| Q8 "flips cancel" | open | L336-337 unchanged (A26) |
| Q9 RAM attribution | partly answered | `linkmap.csv` has a RAM split (RP2040 mcugrad `mnist_cnn`: model 7,840 B, platform 16,040 B; TFLM's arena in its platform group); L562-564 names the timing buffers; no RAM table in the paper |
| Q10 reentrancy, dual-core ESP32-S3, pinning | newly answerable | main task pinned to core 0 on dual-core FreeRTOS, sole caller of `model_run`; paper's "single-core" sentence is wrong (A4) |
| Q11 why deploy 5-epoch MNIST; 10-epoch scale picture | open; second half answerable on completion | 10-epoch seeds are being added to `tab:scale` |
| Q12 bit-exact retraining from HEAD | open | no SHA-per-checkpoint statement |
| Q13 `check_shift` rejects graphs TFLM accepts? | open in paper | `tests/test_quant_large_shift.py` (2026-09-26) documents the rejection of real multipliers >= 2^31 that TFLite accepts; whether it fired in fuzzing is not reported |
| Q14 how much stack is `model_run` | newly answerable from device data | `stack_infer_bytes` isolates warm-up and timed passes (RP2040 `mnist_cnn`: `\DevRpMcugradMnistCnnStackInferBytes` vs TFLM `\DevRpTflmMnistCnnStackInferBytes`); paper reports only the whole-run mark |
| Q15 what the ESP32-S3 footprint row adds | partly answered | the ESP32-S3 now carries the vendor-SIMD latency result; footprint vs onnx2c is still a tie |

---

## (C) Claims verified correct that a reviewer might doubt (do not "fix")

1. Output identity on the boards: every fused mcugrad, TFLM and TFLM-ref capture of a model has the
   same `out_hash` on all three boards (`600e5883` MNIST, `5c4dc2f0` CIFAR), equal to the host build
   (`results/logs/host/mcugrad_host_*.log`); vendor kernels are bit-identical to reference kernels
   here (`\DevTflmOptOutputDiffers*` = no).
2. ESP32-S3 per-image logits (`results/logs/device/dump/`) equal the host's image for image: mcugrad
   fused and unfused 1000/1000 and 400/400, TFLM with both kernel sets likewise (checked against
   `git show HEAD:results/logs/emu/host_*.log`; also `results/esp32s3_device_report.pdf`).
3. `out_hash_runs_equal=1` in all 96 committed captures; no `MCUGRAD_ERROR`/`MCUGRAD_WARN` line.
4. No leg is close to inconclusive: run-median spreads are at most 0.06 ms
   (`results/hardware_report.tex`); every `\Dev*RunSpreadPct` is 0.0.
5. Clocks are measured, not assumed: 125,000 kHz (RP2040 frequency counter), 240,000-240,009 kHz
   (ESP32-S3 CCOUNT vs `esp_timer`) (`results/device.csv` `clock_measured_khz`).
6. ESP32-S3 latencies are compute-bound: every runtime scales with CPU clock (e.g. TFLM-ref x1.500
   and x3.002 at 160/80 MHz; mcugrad x1.498 and x2.996) (`results/logs/device/clock{160,80}/`).
7. RP2040 like-for-like holds: every image, pico-tflmicro included, is `-O3 -DNDEBUG` with
   arm-none-eabi-gcc 15.3.1 (`firmware/**/rp2040/build-*/CMakeFiles/*/flags.make`).
8. TFLM's input copy is inside the timer (`firmware/tflm/common/tflm_main.cc`, timed loop);
   both runtimes use the same `testset.c` and board hooks (`firmware/tflm/rp2040/CMakeLists.txt:86-89`).
9. Pre-registration precedes the data: SPEC committed 2026-10-10 14:09 (34bd793, 34bd0a7); first
   device build 2026-10-13 10:10, first capture commit 29322f3 2026-10-13 17:19.
10. The RP2040 numbers in the abstract (15 / 93 / 18 KB M+R, 23 / 28 / 95 KB static RAM) hold for
    the flashed images to within 12 B and 8 B (maps in `firmware/**/rp2040/build-*/`).
11. "28 KB for TFLM with a host-measured right-sized arena" is honestly labeled: the 10,368 B arena
    is host-measured (`results/logs/host/tflm_host_mnist_cnn.log`), the image is
    `firmware/tflm/rp2040/build-mnist_cnn-tight` (2026-09-22). The board reports a smaller arena
    (9,588 B, 32-bit pointers), so the figure is not optimistic for mcugrad.
12. Generated C: `-std=c99 -pedantic -Werror -ffreestanding` clean under Apple clang 21,
    arm-none-eabi-gcc 15.3.1 and xtensa-esp32s3-elf-gcc 14.2.0; one exported symbol (`model_run`);
    no VLA (`-Wvla`); system includes only `stdint.h`/`stddef.h` (compiled for this review).
13. onnx2c cannot express the graph in integer ops and links libm (`results/notes/onnx2c_baseline.md:75-76`;
    `roundf` undefined in its object); its CIFAR argmax differs on 5 of 400 host images
    (`results/logs/host/onnx2c_vs_mcugrad_cifar_mobilenet.log`).
14. onnx2c `cifar_mobilenet` really does not link on the ESP32 (dram0 overflow by 29,392 B).
15. Fusion: latency 41,458 -> 30,046 us and 255,243 -> 179,538 us; RP2040 static RAM grows by exactly
    the arena delta (4,704 and 12,288 B) (`results/device.csv`).
16. The planner reaches the LOAD bound on all three graphs, including the residual one
    (`results/planner.csv`).
17. "one weight of one untrained checkpoint, counted in its fused and unfused graph" =
    `mnist_cnn-randinit-s2` (HEAD `results/scale_rounding.csv`).
18. The 43x ESP-NN figure: vendored `firmware/tflm/esp32s3/managed_components/espressif__esp-nn/README.md:96`,
    person detection on the ESP32-S3 2300 -> 54 ms (42.6x).
19. ESP-NN runs single-core here (`esp_nn_dual_core_enable()` never called), so the ESP-NN result is
    not a dual-core artefact.
20. Host TFLM agreement: 1000/1000 and 400/400 identical images, 0 differing elements
    (`results/logs/host/tflm_vs_mcugrad_*.log`); the first mismatch story (995/1000 identical, all
    argmax equal) matches `results/notes/tflm_mismatch.md:44`.
21. Training recipe (lr 0.05, momentum 0.9, batch 64, per-step cosine, WD 0 / 5e-4, pad-4 crop +
    flip, 40 epochs) matches the run-log headers and `bench/train.py:40-48,147-148`.
22. Emulation: all 12 runs logits-identical to the host (`results/emulated.csv`); the ARMv6-M
    builds are `-O3 -DNDEBUG` and post-rewrite (logs 2026-10-03 22:32, after 5f51cf3).
23. RP2040 "cycles" are not emitted as macros (`make_tables.device_macros` skips them), matching
    L558-559.

---

## Derived numbers behind the defects (for the writer; not for the PDF)

D1. Leg R with the arena TFLM reported using (static - capacity + used + stack, B):
| board | model | mcugrad | TFLM (CMSIS-NN / ESP-NN) | TFLM-ref |
|---|---|---:|---:|---:|
| rp2040 | mnist_cnn | 24,652 | 30,072 | 29,632 |
| rp2040 | cifar_mobilenet | 32,544 | 60,648 | 60,060 |
| esp32s3 | mnist_cnn | 31,492 | 34,208 | 33,792 |
| esp32s3 | cifar_mobilenet | 39,332 | 65,168 | 64,400 |

D2. Model + runtime flash of the flashed links (maps in `firmware/**/build-*/`, attributed with
`bench.collect_linkmap.attribute`, printed only) vs committed `linkmap.csv`, B:
| board | runtime | mnist_cnn now (committed) | cifar_mobilenet now (committed) |
|---|---|---:|---:|
| rp2040 | mcugrad | 14,964 (14,964) | 62,032 (62,032) |
| rp2040 | tflm | 95,120 (95,124) | 146,220 (146,220) |
| rp2040 | tflm_ref | 73,396 (73,384) | 112,204 (112,208) |
| rp2040 | onnx2c | 18,408 (18,408) | 66,472 (66,472) |
| esp32s3 | mcugrad | 14,324 (11,657) | 63,081 (50,670) |
| esp32s3 | tflm | 86,059 (86,058) | 159,316 (159,318) |
| esp32s3 | tflm_ref | 70,994 (70,993) | 125,147 (125,149) |
| esp32s3 | onnx2c | 14,658 (11,546) | 63,142 (54,645) |

D3. TFLM-ref / mcugrad latency: RP2040 3.94 / 3.28 (`NDEBUG`); ESP32 LX6 4.03 / 3.38 (`NDEBUG`);
ESP32-S3 10.07 / 8.61 (assertions on); emulated ARMv6-M 3.64 / 3.05; emulated Xtensa 8.41 / 7.49
(assertions on, mcugrad `-O2`).

## Not verified
- What the TFLM-ref ESP32-S3 latency is with `NDEBUG` (needs `[IF-ESP-RECAPTURE]`); the ESP32 and
  emulation evidence only bounds it.
- Uncommitted content of the "-dirty" trees the Espressif images were built from, and the RP2040
  images' build commit (no record).
- The Xtensa emulation build flags beyond the brief and `results/notes/emulation.md` (the worktrees
  that built them are gone).
- Literature figures beyond `paper/notes/citations.md`, `research_round2.md` and `docs/PRIOR_ART.md`
  (nothing re-fetched).
- Values the background scale-rounding and fuzz runs will produce.
