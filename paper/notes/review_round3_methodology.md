# Round-3 methodology review (science, not typos): `paper/main.tex` and `paper/journal/main.tex` at `eb496ff`

Reviewer persona: MLSys / ACM TECS committee member (int8 numerics, TinyML runtimes, embedded
benchmarking, experimental statistics). Read-only review written 2026-10-21. Round 2
(`paper/notes/review_round2.md`) is not repeated; Section 2 says which of its points the device
data now answer.

Conventions. `L123` = line of `paper/main.tex` (conference); `J-L123` = line of
`paper/journal/main.tex`. Macros are named with their current value from `paper/tables/numbers.tex`.
"(derived)" = arithmetic on committed files, with the formula. "(verified)" = I inspected the
artifact myself: a build directory, an ELF or object file (`arm-none-eabi-nm/size`,
`xtensa-esp32s3-elf-nm/objdump`), `compile_commands.json`, or vendored source. The firmware build
directories are gitignored, so evidence found there is local, not committed; several remedies are
"commit that evidence". No benchmark, board or emulator was run for this review.

Severity: **B** = blocker (a false statement about method or a number that is not like-for-like
in the abstract), **M** = major (a reviewer will require it), **m** = minor.

---

## 0. Summary

The device campaign is real and, on the whole, carefully reported: 33 rows in `results/device.csv`,
five run-medians per cell, a reboot replicate (`*.rep2.log`) for 28 cells, per-image logit dumps on
the ESP32-S3, and a frequency sweep (80/160/240 MHz) that neither paper uses. Two results are
stronger than the papers say: (i) the int8 logits are byte-identical across mcugrad, TFLM-reference
and TFLM-vendor kernels on **all three** boards (9 captures per model, `out_hash` 600e5883 / 5c4dc2f0),
including ESP-NN's SIMD path and pico-tflmicro's dual-core CMSIS-NN path, while onnx2c's float
build changes its own output between two of the boards; (ii) on cores without SIMD, mcugrad's
scalar C beats every scalar TFLM kernel set measured, including CMSIS-NN.

But the protocol section describes a protocol that was not the one executed, and the build
artifacts contain two like-for-like asymmetries the papers deny. None reverses a verdict (every
asymmetry found favours TFLM), but the abstract quotes a ratio that is not like-for-like, and
several sentences that a referee can check are false.

**Two corrections to the "established facts" in the brief.** (a) Fact 2 says the device captures are
`-O3`/NDEBUG on both sides. That holds for the RP2040 and the ESP32 (LX6) images. It does **not**
hold for any ESP32-S3 device image: all were built without `NDEBUG` (B1). (b) Fact 1's "all 16 legs
hold" was computed with TFLM's shipped (over-provisioned) arena, not the right-sized one the SPEC
requires, and the RP2040 "tflm" baseline used both cores for CIFAR-10's pointwise layers (B2, M1).
Re-derived correctly, every leg still holds.

Ranked list: B1-B2; M1-M11; m1-m19; journal-only J1-J9.

---

## 1. Ranked findings

### B1. The ESP32-S3 captures were built with assertions on, so TFLM's reference kernels ran their debug checks. The paper says the opposite, and the abstract quotes the inflated ratio. The Xtensa emulation "re-run" sentence is also false.

**Issue.** L274-278 and J-L1099-1102 state that every ESP32-S3 image "is `-O3` with assertions
off". The device images were built from build-directory `sdkconfig` files cached since
2026-09-22/23 that set `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_ENABLE=y`. The
`ASSERTIONS_DISABLE` line added to `sdkconfig.defaults` in `84b7d24` (2026-10-10) only applies when
an `sdkconfig` is created, not to an existing one. So no ESP32-S3 TU had `NDEBUG`. mcugrad's and
onnx2c's generated code contains no `assert`, so they are unaffected. TFLM's `TFLITE_DCHECK`s,
which run inside its reference kernels' inner loops, were live. The bias is entirely against TFLM.

**Evidence (verified).**
- Build logs `results/logs/device/{,tflm/,tflm_ref/,onnx2c/}esp32s3_*.build.txt`:
  `idf.py -B build-<x> -DSDKCONFIG=build-<x>/sdkconfig build`, then "Project sdkconfig file
  .../build-<x>/sdkconfig". `bench/device_run_esp32s3.py` L7 says "incremental, against the build
  dir's cached config", and L63-72 copy that `sdkconfig` into the `-160mhz`, `-80mhz` and `-dump`
  directories.
- `firmware/{esp32s3,tflm/esp32s3,onnx2c/esp32s3}/build-*/sdkconfig`, and the regenerated
  `config/sdkconfig.h`, contain `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_ENABLE` for every S3
  device directory. `compile_commands.json` has **0** occurrences of `NDEBUG` in every S3 device
  build (mcugrad, tflm, tflm_ref, onnx2c). The LX6 builds (`build-esp32-*`, fresh `sdkconfig`)
  have `-DNDEBUG`: 1,132 occurrences in `build-esp32-mnist_cnn-ref`.
- Vendored esp-tflite-micro 1.3.8: `op_macros.h` L32-35 makes `TFLITE_ASSERT_FALSE` `abort()`
  unless `NDEBUG`, and `compatibility.h` L22-23 turns every `TFLITE_DCHECK` into a test and a branch.
  `runtime_shape.h` L133-145: `Offset()` evaluates five DCHECKs per call, and the reference
  conv/depthwise kernels call it per MAC.
- Flashed S3 TFLM-ref ELF: `reference_integer_ops::ConvPerChannel`, `DepthwiseConvPerChannel`,
  `FullyConnected`, `ConvEval` and `DepthwiseConvEval` each contain an `abort` call site. The LX6
  ELF has none, and its `ConvEval` is 1,723 instructions against 2,146 on S3 (objdump).
- Effect (derived from `device.csv` cycles). TFLM-ref takes 2.11x (mnist, 34.77 M / 16.51 M
  cycles) and 2.25x (cifar, 206.1 M / 91.7 M) more cycles on the LX7 than on the LX6, while
  assertion-free mcugrad takes 0.84x / 0.88x and onnx2c 0.93x. Normalised by mcugrad, the
  assertion build costs TFLM-ref about 2.5x. The S3 frequency sweep rules out memory stalls:
  TFLM-ref cycles are constant within 0.1% from 80 to 240 MHz (Section M8). On the LX6, with
  NDEBUG on both sides, TFLM-ref/mcugrad is 4.03x / 3.38x (`results/hardware_report.tex`), close to
  the RP2040's 3.94x / 3.28x and the ARMv6-M emulated 3.64x / 3.05x. The S3 10.07x / 8.61x
  (`\DevLatRatioEspTflmRef*`, abstract L60-61) is the outlier.
- `docs/DECISIONS.md` 2026-10-10 item 1 chose remedy (c) (assertions off for every ESP image) and
  named "the DCHECKs inside TFLM's `Offset()`" as the likely cause of the large Xtensa ratio. The
  device run did not apply the remedy to the S3.
- Emulation (brief, fact 2). L490-495 and J-L1537-1541 say the ESP32-S3 images were "rebuilt with
  the flags of Sec. protocol and the counts re-run; every Xtensa figure here comes from that run".
  `results/emulated.csv` is unchanged since `5f51cf3` (2026-10-03). The
  `% ORCHESTRATOR: confirm after make emu (2026-10-10)` comment at L490 marks the sentence as never
  confirmed. (`firmware/esp32s3/build-emu-*` was regenerated today with ASSERTIONS_DISABLE. If an
  Xtensa re-run is in progress, the remedy becomes "use its numbers".)

**Remedy (existing data only).**
1. Replace the like-for-like sentence with what was done: "RP2040 and ESP32 (LX6) images are `-O3
   -DNDEBUG`. The ESP32-S3 images were built from cached configurations with ESP-IDF assertions
   enabled for every runtime (no `NDEBUG`; `-O3`, except ESP-NN's own sources at `-O2`). mcugrad's
   and onnx2c's generated code contains no assertion. TFLM's reference kernels evaluate bounds
   checks in their inner loops, so the ESP32-S3 TFLM-ref latency is inflated."
2. Abstract: drop "10.07x and 8.61x". If an Xtensa reference-kernel ratio is wanted, quote the LX6
   board (4.03x / 3.38x), labelled "outside the registered claim". Keep the ESP-NN comparison;
   ESP-NN is only slightly penalised, since its kernels have no `abort` site and only the TFLM
   wrappers do.
3. Claim verdicts: give `make_tables.py` a fifth leg state, `deviation`, driven by a new
   `device.csv` column (e.g. `ndebug`, filled by `collect_static.py` from the committed build
   configuration). Count deviations separately in `\DevClaimLegs*`. ESP32-S3 L, both cells: "holds
   (deviation: baseline without NDEBUG, biased against TFLM)".
4. Commit the `sdkconfig` and `compile_commands.json` of every flashed image under
   `results/logs/device/buildcfg/`. They exist on disk, so no rerun is needed.
5. Emulation: delete the "re-run" sentence. State the flags (mcugrad at IDF `-O2`, TFLM component at
   `-O3` with TFLM assertions) and drop the Xtensa emulated ratio and `\EmuRatioMin`-`\EmuRatioMax`
   from the conference (see M9).
6. Optional positive: "Built without `NDEBUG`, TFLM's reference kernels run about 2.5x slower: a
   deployment pitfall our flag audit missed and the LX6 control exposed."

Conference and journal: both make the false S3 claim (L274-278; J-L1099-1102) and the false
re-run claim (L494-495; J-L1540-1541). Only the conference quotes the S3 device ratio.

### B2. The protocol paragraph describes a protocol that was not executed: arena right-sizing, provenance sidecars, the `fin-m2` freeze, and the stack definition.

These sentences carry the "pre-registered, protocol-bound" framing, so a referee who checks one and
finds it false discounts the claim section.

**(a) No right-sizing of TFLM's arena happened, and leg R was decided against an arena the
harness sized from mcugrad's own peak.**
- L278-280 and J-L1102-1103: "TFLM's arena is right-sized on the device by a two-pass run". The
  SPEC requires it (`docs/SPEC.md` L39-41 metric definition; L80-86, rule 4). Every TFLM device
  log prints `arena_capacity_bytes=47744` (mnist) or `98304` (cifar), with `arena_bytes` (used)
  of 9,524-9,588 and 44,900-44,972. Example: `results/logs/device/tflm/rp2040_mnist_cnn.log`.
  No `loose/` first-pass logs exist, and no tight image was flashed. The only "tight" artifact is
  `results/sizes/tflm/rp2040_mnist_cnn.tight-arena-10368.size`: linked, never run, and sized from
  the **host** arena.
- The shipped capacity is 4x mcugrad's planned arena plus 16 KiB (J-L1116-1117):
  4 x 7,840 + 16,384 = 47,744; 4 x 20,480 + 16,384 = 98,304. `make_tables._peak` (L765-769) adds
  `static_ram_bytes`, which includes that capacity, so leg R compares mcugrad against a TFLM arena
  derived from mcugrad's own peak. The paper contradicts itself: L296-298 says TFLM's arena is
  reported "as shipped and, for `mnist_cnn`, tightened to the host-measured requirement".
- `\StaticRamRpTflmMnistCnnTightArena` = 28 (abstract L53-54) is host-derived (`make_tables.py`
  L364-366): the `size -A` of an RP2040 ELF linked with the 10,368 B arena measured on the 64-bit
  host (`\HostTflmArenaMnistCnn`). The board itself reports 9,588 B. J-L1119-1120 promised the board
  would confirm it before use.
- **Remedy (derived).** Peak_tight = `static_ram_bytes` - capacity + ceil16(`arena_bytes`) +
  `stack_bytes`. The capacity comes from the log key `arena_capacity_bytes`, or `TFLM_ARENA_BYTES` in
  `firmware/tflm/models/<m>_model.h`. New macros `\DevPeakRamTight<B><Rt><M>` and
  `\DevClaim<B><M>RTight`. Values in bytes, mcugrad / tflm / tflm_ref:

  | cell | mcugrad | tflm (right-sized) | tflm_ref (right-sized) | smallest margin | margin with shipped arena |
  |---|---|---|---|---|---|
  | RP2040 mnist | 24,652 | 30,084 | 29,644 | 4,992 B (16.8%) | 43,200 B |
  | RP2040 cifar | 32,544 | 60,660 | 60,072 | 27,528 B (45.8%) | 80,920 B |
  | ESP32-S3 mnist | 31,492 | 34,212 | 33,796 | **2,304 B (6.8%)** | 40,512 B |
  | ESP32-S3 cifar | 39,332 | 65,172 | 64,404 | 25,072 B (38.9%) | 78,448 B |

  R holds in all four cells under right-sizing. The shipped arena overstates the S3 MNIST margin
  17-fold. In the abstract and L431-433, quote the right-sized figure from the device-reported
  arena: 66,536 - 47,744 + 9,600 = 28,392 B, about 27.7 KB, which rounds to the same "28", but now
  from the device.

**(b) Provenance claims that the artifact does not support.**
- L257-260, L282-287 and J-L1103-1108 say `make measure` is "the only path" into `device.csv`,
  with a provenance sidecar recording SHA, toolchains, flags and input hashes, and that "a log
  from another SHA is not evidence".
- The captures were made by `bench/device_run_esp32s3.py` and `bench/device_run_rp2040.py`
  (commits `29322f3`, `9075222`), with incremental builds in the existing build directories. No
  `*.meta.json` exists anywhere under `results/`. The images were built from dirty trees: the S3
  build logs give app version `fin-m1-41-gc26cbf8-dirty`, the LX6 logs `fin-m1-45-g9075222-dirty`.
  The RP2040 builds record no version; their ELFs are dated 2026-10-13 17:35-17:56, between commits.
- **Remedy:** say which scripts produced the logs, give the base SHA and say the tree was dirty
  with the diff unrecorded. Drop "a log from another SHA is not evidence": applied literally, it
  disqualifies every capture.

**(c) "frozen at tag `fin-m2`"** (L262, J-L1090, SPEC rule 5, `bench_main.c` L11). No such tag
exists, locally or on `origin` (`git tag -l`, `git ls-remote --tags origin`: only `fin-m1`, `m1`-`m9`).
The harness-v2 contract is `c97ca91`, plus `38b9d35` (stack and clock hooks), both before the first
capture. `bench_main.c` changed again in `9075222`, but only an ESP8266 `#ifdef`, inert on the
measured boards. **Remedy:** cite the commit SHA, or tag it now and say the tag is retroactive.

**(d) The stack the protocol describes is not the stack the table and leg R use.** L270-271 and
J-L1094-1095 say "The stack is painted before the warm-up and read right after the loop". That is
`stack_infer_bytes`. `tab:latency` (`device_latency.tex`) and `_peak` use `stack_bytes`, the
whole-boot high-water mark that the board hooks deliberately keep across the repaint (`s_boot_hw`
in `firmware/{rp2040,esp32s3}` hooks). It includes stdio init, TFLM `AllocateTensors` and `printf`
frames. For mcugrad on RP2040 that is 764 B against 388 B during inference, so it is conservative.
**Remedy:** define both and say which one R uses.

Conference and journal: both carry (a)-(d). The journal also says (J-L1105-1108) that no board was
available (J1).

### M1. TFLM with CMSIS-NN on the RP2040 is partly dual-core, so "Both boards run single-core" is false, and the CIFAR-10 CMSIS-NN ratio compares one core with two.

**Evidence (verified).**
- pico-tflmicro `dfea53b`, file
  `.deps/pico-tflmicro/src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c`.
  L43 defines `TF_LITE_PICO_MULTICORE` unconditionally, under a comment that says "Uncomment this to
  try the experimental dual core support". L887-930 run `multicore_reset_core1()` and
  `multicore_launch_core1(core1_mat_mul_worker)` on every call and split the output rows between
  the cores.
- The RP2040 TFLM build compiles this file: `CMakeCache.txt` has
  `PICO_TFLMICRO_PATH=.../.deps/pico-tflmicro`, and the object
  `pico-tflmicro.dir/.../arm_nn_mat_mult_nt_t_s8.c.o` exists. The flashed
  `firmware/tflm/rp2040/build-{mnist_cnn,cifar_mobilenet}/mcugrad_tflm_bench.elf` link
  `core1_mat_mul_worker`, `mat_mul_task`, `multicore_launch_core1`, `multicore_reset_core1` and
  `multicore_fifo_pop_blocking`. The `tflm_ref` ELF does not.
- The path is reached through `arm_convolve_wrapper_s8` and then `arm_convolve_1x1_s8_fast`,
  which handles 1x1, stride-1, pad-0 convolutions (wrapper L62-80; `_fast` L176). The general
  `arm_convolve_s8` uses the matrix multiply only under `ARM_MATH_MVEI`, so not on the M0+.
- So for `cifar_mobilenet`, the six pointwise convolutions (1,179,648 of 1,816,832 MACs, 64.9%,
  derived from the kernel-call shapes in `firmware/generated/cifar_mobilenet/model.c`) ran on both
  cores. `mnist_cnn` has no 1x1 convolution and ran on one core. This may explain why the CMSIS-NN
  ratio is 1.43x on MNIST and only 1.20x on CIFAR-10 (`\DevLatRatioRpTflm*`). Derived cycles per
  MAC for CMSIS-NN: 18.5 on MNIST, 14.8 on CIFAR-10.
- L566 and J-L1635 say "Both boards run single-core". L585-587 and J-L1632-1635 cite the "dual-core
  vendor number [rpi2024tflm], which we do not compare against". The code measured is that
  dual-core vendor path.
- Core 1's stack (SCRATCH_X) is not in TFLM's peak RAM, so leg R is conservative for mcugrad.
  Output is unaffected: the split is by rows, and the hash equals the reference hash.

**Remedy.** State it in Setup and in the abstract's CMSIS-NN clause: "(pico-tflmicro runs CMSIS-NN's
1x1 convolutions on both cores)". Say that the CIFAR-10 ratio is single-core mcugrad against a
partly dual-core TFLM, which understates mcugrad's single-core advantage. Remove "Both boards run
single-core" and rephrase the rpi2024tflm sentence. Reproducing a single-core CMSIS-NN number would
need a rebuild without that define and a rerun, which is out of scope. Do not estimate it.

### M2. What the registered claim can bear: the pre-registration's content, leg F, the "inconclusive" rule, one unit per board, and what to say about variance.

1. **Most of the claim was decided before registration.** `docs/SPEC.md` was committed in
   `34bd793`/`34bd0a7` on 2026-10-10 and the first capture was on 2026-10-13. The commit dates are
   consistent with "fixed before any board run" (J-L164), though git dates are not third-party
   timestamps. But the SPEC's own §1 table records F as measured (C1), static RAM as measured (C2),
   A as verified on the host and under QEMU (C3), and L as predicted by 3.05-8.41x emulated
   instruction ratios (C4). So the 4 F verdicts were fixed at registration. R's static term was
   known, and only its stack term (under 3 KB, against margins of 40-80 KB with the shipped arena)
   was open. A could fail only through a device-specific miscompilation. "A pre-registered,
   falsifiable device claim ... holds in all 16" (abstract L62-63, L541-544) reads as a risky
   prediction. It was an acceptance test written before the data, which is still valuable. Say that.
2. **Leg F is a legitimate deployment leg**, and linker maps are the right instrument, since flash
   is a static property. But it is not a device measurement. On top of that, its maps describe older
   images than the ones measured (M3). Call it "decided from linker maps" everywhere, not "tested on
   both boards".
3. **Leg A.** SPEC §2's statement (L31-32) and the refutation list (L63) mention accuracy only; the
   legs paragraph (L54-57) adds `out_hash`. The paper uses the stronger form, which is right. Define
   it once: "identical output, an FNV-1a hash over every logit byte of every pass, and identical
   top-1 count".
4. **The "inconclusive" rule is a jitter guard, not a statistical test.** The five run-medians are
   five passes over the same 400 or 1,000 images in one boot of one image on one unit. Their spread
   is at most 0.020% on the two claim boards (0.076% for LX6 `mnist_cnn`). The reboot replicate
   differs by at most 0.0033% over 28 pairs (derived from `results/logs/device/**/*.rep2.log`). So
   the rule (`_leg_l`, `make_tables.py` L673-688) would declare "holds" for a 0.05% win. [min, max]
   of five iid values is a 93.75% distribution-free interval for the median, but these runs are not
   iid draws from any population a reader cares about (other units, flash parts, link layouts,
   compiler versions). With L ratios of at least 3.28x the verdict is safe. The paper should say why,
   rather than imply that n=5 run-medians measure uncertainty.
5. **"One failing cell refutes" is the right logic** for a conjunction over the tested cells. But a
   cell reached under a protocol deviation should be reported as such, not as "holds" (B1, B2). The
   16 verdicts share one compiler, one harness and two graphs, so "16 of 16" is not 16 independent
   confirmations.
6. **Chip-to-chip and board-to-board variance.** Each board type was measured on one unit. On
   in-order cores at a fixed clock, cycles are deterministic for a given image and memory system.
   What varies between boards is the memory system: flash part, QSPI mode and clock, cache
   configuration, PSRAM. The units here are an ESP32-S3 QFN56 rev v0.2 with 8 MB embedded PSRAM
   (unused), its 16 MB flash run in DIO at 80 MHz with a 4 MB configuration (`sdkconfig`,
   `esp32s3_board_info.txt`), and a Pico WH with the default boot2. The S3 frequency sweep bounds the
   frequency-independent (memory) share of latency at 240 MHz (derived, M8): mcugrad 0.2% (mnist) and
   2.4% (cifar), onnx2c 0.0% and 2.8%, TFLM+ESP-NN 1.9% and 11.0%, TFLM-ref 0%. A board with
   different flash timing would therefore move mcugrad by at most a few percent and ESP-NN the most.
   On the RP2040, the paper's own citation reports two units agreeing within 0.075% (Chhetri et
   al., per `paper/notes/research_methodology.md` L82-84); give that number.

**Proposed paragraph (Limitations, conference).** "Each board type was measured on one unit.
Execution on these in-order cores at a fixed clock is cycle-deterministic for a given image: five
passes in one boot differ by at most \DevRunSpreadPctMax\%, and a reboot changes the median by at
most \DevRebootDeltaPctMax\%. Our 'inconclusive' rule therefore guards only against timer jitter.
Between units, the reported RP2040 spread is 0.075%~\cite{chhetri2026rp2040}. On the ESP32-S3, a
frequency sweep bounds the memory-bound share of latency at \DevEspStallPctMcugradCifarMobilenet\%
for mcugrad and \DevEspStallPctTflmCifarMobilenet\% for TFLM with ESP-NN, so a module with different
flash timing would shift absolute latencies by a few percent at most. Every latency verdict has a
margin of at least \DevLatRatioRpTflmRefCifarMobilenet$\times$ and every right-sized RAM verdict
at least 6.8%, far above these spreads."

New macros: `\DevRunSpreadPctMax` = max over claim rows of (max - min) / median of `us_run_medians`.
`\DevRebootDeltaPctMax` = max |rep2 - rep1| / rep1 over committed `.rep2.log` pairs.
`\DevEspStallPct<Rt><M>` = 100 (3 T240 - T80) / (2 T240), with T in microseconds from
`results/logs/device/{,clock80/}...` (M8).

Abstract replacement: "A device claim written down before the first board run holds in all sixteen
of its verdicts. Four (flash) were fixed by linker maps when it was registered, and six were reached
under protocol deviations that favour TFLM (Sec. ...)."

### M3. Footprint provenance: the linker maps, and the RP2040 baselines' size files, describe older images than the ones measured. On the ESP32-S3 they describe the `-O2` mcugrad build.

**Evidence (derived and verified).**
- `results/sizes/linkmap.csv` was last regenerated in `a9c929e` (2026-10-10 15:35). That is before
  harness v2 (`c97ca91`, 16:09) and before the S3 `-O3` change (`84b7d24`, 16:10).
- Linker-map group totals against the flashed image's `flash_bytes` in `device.csv`:
  RP2040 mcugrad, +1,296 B on every model; ESP32-S3 mcugrad, +3,996 B (mnist) and +13,824 B (cifar);
  S3 onnx2c, +5,296 and +10,736 B; S3 TFLM, +1,440 to +1,456 B.
- Between `git show a9c929e:results/sizes/esp32s3_*.size` and the current files, `.flash.text`
  grew by 3,736 B (mnist) and 13,548 B (cifar). So `\LinkmapEspMcugradMnistCnnModelRuntimeKb` and
  the cifar equivalent (11 and 49 KB) describe `-O2` images that were never timed. If all the growth
  is in runtime code, the flashed images' model plus runtime is about 15 and 63 KB.
- RP2040 TFLM and onnx2c `.size` files, and hence their `device.csv` static RAM and flash, come from
  pre-v2 ELFs. The flashed ELFs have +784 to +1,072 B of `.text` and +8 B of `.bss`
  (`arm-none-eabi-size -A` on `firmware/{tflm,onnx2c}/rp2040/build-*`). mcugrad's RP2040 `.size`
  files match the flashed ELFs exactly.
- No verdict changes: F margins are at least 1.8x, and R's static term moves by 8 B. But this is
  round 2's N2 again, two build configurations in one evaluation, and it now concerns the very
  numbers behind leg F. "Groups sum to the ELF total to the byte" (L250-251) is true of the map's own
  ELF, not of the measured one.

**Remedy (no board).** Re-run the size capture and linker-map attribution on the ELFs and `.map`
files already in the build directories, which are the flashed images. Regenerate `linkmap.tex`,
`device.tex` and the macros, and state in the caption "all footprints from the flashed images".
Re-check m7 afterwards.

### M4. The scale-precision rule is necessary but not sufficient. Two generalising sentences are false and one is unsupported. Title.

**Evidence (verified in both vendored TFLMs).**
- TFLM's per-channel convolution and fully-connected layers derive the effective scale in double
  from the float32 scales: `double(s_x) * double(s_w) / double(s_y)`. Sources: `kernel_util.cc`
  L256-263 and `fully_connected_common.cc` L118-131 in esp-tflite-micro 1.3.8; the same code in
  pico-tflmicro `dfea53b`'s `kernel_util.cpp` L259.
- The **per-tensor** fully-connected path calls `GetQuantizedConvolutionMultipler`, which computes
  `static_cast<double>(input->params.scale * filter->params.scale)`, a **float32** product (rounded to
  24 bits), and then divides in double (`kernel_util.cc` L333-336; pico-tflmicro `kernel_util.cpp`
  L335).
- mcugrad computes `quantize_multiplier((xs * s) / ys)` in Python double (`quantize.py` L146, L161).
  The product of two float32-representable values is exact in double, so this matches the
  per-channel path but not the per-tensor FC path.
- mcugrad's own per-tensor variant escapes only because it keeps a length-C vector of equal scales
  (`quantize.py` L57-59), which TFLM treats as per-channel (size > 1). That is an accident, and it
  was never checked against TFLM.
- So "round every scale to float32 before deriving any multiplier" (L350-351, J-L957-960) is
  necessary. "So that both sides evaluate `QuantizeMultiplier` on the same three doubles" (J-L959-960)
  is not guaranteed by it.
- helia-core-tester #215 (`paper/notes/citations.md` item 1): the generator computed per-channel
  effective scales "as float32 (NumPy)" and the fix was "compute in float64". That is the
  **arithmetic** half of the requirement; mcugrad's bug was the **input** half (float64 scales). The
  two reports are complementary. L167-168 ("multipliers derived from float32 rather than double
  scales") mis-describes helia, and undersells the paper's own distinct contribution.
- J-L241-243 ("Two consumers of the same file therefore derive the same (m, n), because their inputs
  are the same three float32 values") and J-L1607-1610 ("any two implementations that both compute
  from the file's float32 scales are not [exposed]") are false. helia's generator is a
  counterexample, and so is TFLM's own per-tensor FC path.
- J-L244-245 ("any ONNX initializer stored as float64 builds such a producer", round-2 N5): the QDQ
  export writes FLOAT scales (`bench/export_onnx.py` L57, L154, L179). To my knowledge the ONNX
  operator schemas do not admit double scales for QuantizeLinear, DequantizeLinear or QLinearConv.
  I did not verify this in the repo. Remove the sentence or verify it against `onnx/docs/Operators.md`.
- The Discussion's "Shin and Chen ... are the same statement at other scales" (J-L1611-1613)
  over-reads Shin. `citations.md` L308 says Shin "does NOT discuss float32 vs float64 multiplier
  precision".

**Remedy: a defensible rule sentence (both papers).** "To agree bit for bit with a TFLite consumer,
a producer that bakes requantization constants ahead of time must reproduce the consumer's
derivation exactly, in both its inputs and its arithmetic. The inputs are the float32-rounded
scales a `.tflite` stores. The arithmetic, in TFLM, is a double-precision product for per-channel
layers but a float32 product for a per-tensor fully-connected layer. mcugrad's quantizer violated
the first condition. The CMSIS-NN test generator of~\cite{heliacoretester215} violated the
second. We measure the first condition's effect on \ScaleRndAllModels\ graphs and verify the
combined rule against TFLM's reference kernels on two per-channel models. We have not surveyed
other converters."

Optional derivation, with no hardware: for the committed checkpoints quantized per-tensor, count
the FC multipliers that differ between the float32-product and double-product derivations. That is
a pure Python computation on the committed weights and calibration ranges. Report it as
`\ScaleRndFcProductDiff`.

**Title (round-2 N4).** Use "characterization", for example "...and How Scale Precision Breaks
Cross-Runtime Bit-Exactness: A Characterization". The complementary-halves framing above gives the
contribution a cleaner novelty argument than "we do not claim the rule as new".

### M5. Scale-study statistics and the mechanism text: the 99.1% headline is arithmetic; pooled rates; "the flips cancel"; wording. The arithmetic itself checks out.

- **"Changes 99.1% of multipliers"** (abstract L41-43, `\ScaleRndTrainedMultsDiffPct`). This is
  expected from the arithmetic, not a property of the models. A Q31 multiplier m in
  [2^30, 2^31) stays unchanged only if its relative perturbation is below about 0.5/m, roughly
  2-5 x 10^-10. Three float32 roundings perturb M by up to 3 x 2^-24 = 1.8 x 10^-7, typically
  around 5 x 10^-8, so about 99% of multipliers must change. Also, 3,230 of the 3,608 trained
  multipliers belong to the CIFAR checkpoint. Lead the abstract with what is informative: differing
  activations (23.2 ppm fused, 169.2 ppm unfused, `\ScaleRndCifarOneZeroSgdSZero{,Nofuse}ActsDiffPpm`),
  images (32 / 10,000) and flips (2).
- **"Accuracy is unchanged because the flips cancel"** (L336-337, J-L913-914). Two flips with equal
  accuracy can be one gain plus one loss, or two changes between wrong classes. `scale_rounding.csv`
  stores `argmax_flips`, `acc_f64` and `acc_f32` only, so it cannot tell which (round-2 Q8). Write:
  "accuracy is unchanged (the bench does not record whether the two flips offset each other or
  are both between wrong classes)". Treat the nofuse +0.01 pp (one image) the same way.
- **Pooled rates.** `\ScaleRndAllImagesDiffPct` = 0.24 over 98,000 evaluations and
  `\ScaleRndTrainedImagesDiffPct` = 0.22 pool heterogeneous graphs (trained and random, fused and
  unfused, three architectures) and have no population interpretation. Report per-checkpoint counts.
  Where a rate is generalised, give a Wilson interval: 32 / 10,000 = 0.32% [0.23, 0.45];
  flips 2 / 10,000 = 0.02% [0.005, 0.073]. Then say why that is not the uncertainty that matters: the
  between-checkpoint spread (MNIST seeds 0-2, fused: 0, 3 and 1 images) exceeds any single count's
  binomial uncertainty. That spread is itself the evidence that seed 0's zero was luck (L341-343).
- **Mechanism (J-L786-835): arithmetic verified.** 1,092,331,835 - 1,092,331,821 = 14 counts, which
  is 1.2817 x 10^-8 relative. The accumulator is 12,707: 12,707 x m / 2^31 = 6463.499949 against
  6463.500032. SRDHM gives 6463 and 6464, RDBPOT with shift 7 gives 50 and 51 (6464 / 128 = 50.5 is
  an exact tie, rounded away from zero), and the zero point -128 gives -78 and -77. All match
  `results/notes/tflm_mismatch.md` L121-137. Three wording fixes:
  - J-L806 "by at most about 1.5 x 10^-7 relative" describes the observation, not the bound. The
    first-order bound is 3 x 2^-24 = 1.8 x 10^-7. The observed 159 counts is 159/2^30 =
    1.48 x 10^-7 relative; "159 counts of 2^31" reads as 7.4 x 10^-8. Over the sweep the maximum is
    `\ScaleRndAllMaxRelMult` = 1.3 x 10^-7.
  - J-L816 "a few parts per million": the measured rates are 23 ppm (CIFAR fused), 169 ppm (unfused)
    and at most 1.4 ppm (MNIST).
  - J-L830-832 "an estimated thirty or so of the 810 ... biases may move by one count" is
    contradicted by the sweep's measured `\ScaleRndAllBiasDiff` = 0. Use the measurement.
- **Coverage (round-2 N1, brief fact 3).** "Every checkpoint we trained" (L101, J-L125, J-L139)
  stays false until the background run lands. When it does, report the 5-epoch and 10-epoch MNIST
  recipes separately, since the deployed checkpoint is a 5-epoch one.

### M6. Accuracy statistics: paired comparisons judged with unpaired yardsticks, a causal fusion sentence, test-split selection, and confounded seeds. Per-image data that would settle the fusion question are already committed.

- **Quantization accuracy** (L382-388, J-L1264-1272). int8 against fp32, and per-channel against
  per-tensor, are paired comparisons: the same 10,000 images and the same model. The relevant
  standard error is sqrt(b + c) / n, from the discordant pairs, which is usually far smaller than
  the ±0.73 pp half-width of one accuracy. For example, CIFAR-10's 26-image drop (83.34 to 83.08) is
  significant at 5% if fewer than about 200 images change prediction. That is plausible: fusion
  alone changes 4.75% of CIFAR predictions (below). So "Neither difference is resolvable at this
  test-set size" is unsupported in either direction. "Smaller than the seed spread" compares a
  within-model effect with training-recipe variance. That is a category error, repeated at
  J-L359-362, J-L1210-1213, J-L1270-1271 and J-L1618-1619, and in the `fig:quantlayers` caption
  (J-L1259).
  **Remedy:** "We cannot test these differences, because `bench_quant` records accuracies, not
  per-image predictions. For scale: each accuracy's unpaired 95% half-width is ±0.73 pp." Delete the
  seed-spread comparisons for paired effects.
- **"Accuracy drops by 0.10 and 0.20 pp from the extra rounding"** (L467-468, J-L1471-1473). That is
  n = 1,000, so 1 and 2 images. The per-image predictions needed for a paired test exist in
  committed files: `results/logs/emu/host_<model>{,_nofuse}.log`, with 1,000 MNIST and 400 CIFAR
  `MCUGRAD_ARGMAX` lines and all ten logits each. Derived with an exact McNemar test:
  - MNIST: 1 prediction changes; 1 image correct only fused, 0 only unfused; p = 1.0.
  - CIFAR-10: **19 of 400 predictions change** (4.75%, Wilson 3.1-7.3%); 7 correct only fused,
    6 only unfused; p = 1.0.
  - On the full 10,000 images, the `acc_f32` columns of `scale_rounding.csv` for the fused and
    nofuse rows give MNIST 98.69 against 98.68 and CIFAR 83.08 against 82.67 (41 images). The
    direction is consistent, but it cannot be tested without discordant counts: if the 4.75%
    discordance held on 10,000 images, p would be about 0.07.
  - Replacement sentence: "Fusion changes the predicted class of 19 of the 400 embedded CIFAR-10
    images and 1 of 1,000 MNIST images. Gains and losses balance (7 and 6; exact McNemar p = 1.0),
    so we claim no accuracy effect, only the arena and latency effects." Add macros computed from the
    host logs.
- **Test-split selection (round-2 N7).** The conference no longer overreaches. The journal still
  says "so this selection does not inflate the reported numbers" (J-L1204-1206). Existing macros
  support a stronger, true statement: both deployed checkpoints' best epoch is their final epoch
  (`\TrainMnistSgdSZeroBestEpoch` = 5 = `\TrainMnistSgdSZeroEpochs`;
  `\TrainCifarOneZeroSgdSZeroBestEpoch` = 40 = `\TrainCifarOneZeroSgdSZeroEpochs`). So epoch
  selection did not touch the deployed models. The recipe's hyperparameters were chosen with the
  test split visible, so absolute accuracies are optimistic by an unknown amount, and no claim
  depends on them.
- **Seeds are not iid draws of one recipe.** CIFAR seeds 1 and 2 ran at `19829bd` and were resumed at
  epoch 30 at `77f6b7e` with `"optimizer_state": "reset"` (log headers in
  `results/logs/cifar10-sgd-s{1,2}.jsonl`). Seed 0 ran uninterrupted at `7ffe60f`. MNIST seed 0 ran at
  `b777998`, seeds 1 and 2 at `2e9403d`. "The deployed seed is the lowest of the three" (L366-367)
  therefore compares different protocols. Give per-seed values with the resume note; the n = 3
  t-interval (±1.33 pp) carries little information.
- **Device accuracies are subset statistics.** 83.25% is measured on 400 images (Wilson
  79.3-86.6%), against 83.08% on 10,000 in `tab:quant`. 98.20% is on 1,000 images (97.2-98.9%).
  Footnote `tab:latency`.

### M7. Positioning "scalar C", and what TFLM-ref measures.

- "Reference kernels ... so that the latency comparison can separate interpreter overhead from kernel
  quality" (L295-296; J-L1114, J-L1575-1578, J-L1653). TFLM against TFLM-ref separates kernel
  libraries within one interpreter. TFLM-ref against mcugrad mixes interpreter overhead with TFLM's
  deliberately unoptimised reference kernels: an `Offset()` index computation per MAC, and a 64-bit
  requantization per output. Neither paper measures interpreter overhead itself.
  **Remedy:** "TFLM with reference kernels is a baseline without vendor kernels. It does not isolate
  the interpreter."
- Leg L is defined against the weakest TFLM configuration by design: SPEC §2 L66-69 anticipated
  losing to ESP-NN. Lead with the vendor-kernel comparison and keep L as the registered test.
- **Derived cycles per MAC.** MACs come from the kernel-call shapes in `firmware/generated/*/model.c`:
  290,080 for `mnist_cnn` and 1,816,832 for `cifar_mobilenet`.

  | runtime | RP2040 (mnist / cifar) | ESP32-S3 | ESP32 LX6 |
  |---|---|---|---|
  | mcugrad | 12.9 / 12.4 | 11.9 / 13.2 | 14.1 / 14.9 |
  | TFLM + CMSIS-NN (RP2040) / ESP-NN (ESP32s) | 18.5 / 14.8 (cifar partly dual-core) | **5.6 / 3.4** (PIE SIMD) | 25.9 / 18.1 (ESP-NN ANSI C only) |
  | TFLM-ref | 51.0 / 40.5 | 119.8 / 113.4 (DCHECKs live, B1) | 56.9 / 50.5 |
  | onnx2c (float QDQ) | 165 / 171 (soft float) | 13.5 / 11.2 | 14.5 / n/a |

  ESP-NN builds only its `*_ansi.c` sources unless the target is the S3 or P4 (its `CMakeLists.txt`
  L3-60, `if(CONFIG_IDF_TARGET_ESP32S3)`), so the LX6 row is a scalar-against-scalar control.
- **Proposed text.** "mcugrad emits portable scalar C99 and needs 12-15 cycles per MAC on all three
  cores. It is faster than every scalar kernel set we measured: TFLM's reference kernels on all three
  cores, CMSIS-NN's ARMv6-M C path on the RP2040 (1.43x on MNIST, where CMSIS-NN runs single-core),
  and ESP-NN's portable C path on the LX6 (1.83x and 1.21x). It is 2.1x and 3.8x slower than
  ESP-NN's PIE SIMD assembly on the LX7, which needs 5.6 and 3.4 cycles per MAC. Kernel speed is not
  mcugrad's contribution: an AOT generator that calls vendor kernels, as tflmc and EON do, would
  inherit their speed."
- Replace the vendor's "about 43x over its portable path" (L567-568, J-L1651). Per
  `docs/PRIOR_ART.md` L84 and L146, that figure is measured against TFLM without ESP-NN, not against
  ESP-NN's portable path. Use the measured cycles per MAC instead.

### M8. onnx2c faster than mcugrad on the LX7 (CIFAR-10): the "64-bit requantization" explanation is not supported. The FMA side effect is a finding the paper should add.

- **The requantization is not the cause.** On Xtensa, `mg_srdhm`'s int64 product compiles to an
  inline `mull`/`mulsh` pair plus `add`, `saltu` and `src` (31 of each in the S3
  `cifar_mobilenet` `model.c.obj`). `xtensa-esp32s3-elf-nm -u` on that object is empty, as it is on
  the LX6: no `__muldi3` and no `__ashldi3` call. Requantization runs once per output: 66,570
  outputs against 1.82 M MACs, roughly 5% of instructions at about 15 instructions each (derived).
- **The MAC loop is.** mcugrad's 1x1 inner loop is a zero-overhead `loop` of 3 `l8ui`, 3 `sext`,
  2 `mul16s`, 2 `add` and 2 `addi`: 12 instructions per 2 MACs. Xtensa has no sign-extending byte
  load. onnx2c's float loop uses `lsi` and the FPU's fused `madd.s` (278 `madd.s` in the onnx2c S3
  object, which `-std=gnu17` contraction allows).
- **Not memory either.** The frequency sweep (derived, T(f) = C/f + S fitted at 80 and 240 MHz and
  checked at 160 MHz, within 0.03%) puts the frequency-independent share at 240 MHz at 2.4% for
  mcugrad and 2.8% for onnx2c on CIFAR-10. So onnx2c's SRAM-resident float weights, against mcugrad's
  flash-resident int8 weights, explain nothing.
- **Sentence to add.** "On the ESP32-S3, whose LX7 core has a single-precision FPU with fused
  multiply-add and whose ISA has no sign-extending byte load, onnx2c's float32 inner loop needs about
  half of mcugrad's instructions per MAC, so it is 15% faster on `cifar_mobilenet` (13% slower on
  `mnist_cnn`). The requantization is not the cause: it compiles to two inline multiplies and calls no
  library helper, and the frequency sweep shows neither runtime is memory-bound. onnx2c pays for the
  speed with 5.7x the static RAM and with output that is not bit-exact."
- **New finding.** FP contraction makes onnx2c non-portable across the paper's own boards. Its CIFAR-10
  `out_hash` is 705d9171 on the RP2040 (soft float, no fused multiply-add; 333 correct) and 5cb4b334
  on the ESP32-S3 (`madd.s`; 334 correct). On the S3, 5 of 400 CIFAR predictions and 399 of 400 logit
  vectors differ from the int8 program (`results/logs/device/dump/esp32s3_vs_host.csv`). The int8
  hashes, by contrast, are identical for mcugrad, TFLM-ref and both vendor builds (dual-core CMSIS-NN,
  SIMD ESP-NN) on all three boards: 9 captures per model. This is the strongest single piece of
  evidence for the paper's portability thesis, and neither paper states it.

### M9. Emulation against the device, and fusion: what the counts predicted. The libgcc text is still stale.

**4-cell comparison (derived; macro-only; device cycles = `us_median` x `clock_hz` / 1e6):**

| cell | instr. ratio, QEMU (`\EmuArmRatio*`/`\EmuXtRatio*`) | latency ratio, device (`\DevLatRatio*TflmRef*`) | device/QEMU | "CPI" mcugrad | "CPI" TFLM-ref |
|---|---|---|---|---|---|
| ARMv6-M / RP2040, mnist | 3.64 | 3.94 | 1.08 | 1.37 | 1.49 |
| ARMv6-M / RP2040, cifar | 3.05 | 3.28 | 1.07 | 1.39 | 1.50 |
| Xtensa / ESP32-S3, mnist | 8.41 | 10.07 | 1.20 | (1.20)* | 1.43 |
| Xtensa / ESP32-S3, cifar | 7.49 | 8.61 | 1.15 | (1.26)* | 1.45 |

\* Device `-O3` cycles over `-O2` emulated instructions: not the CPI of one binary.

On ARMv6-M, the emulated ratio predicted the device ratio within 8%, and in the expected direction:
TFLM-ref's load- and branch-heavy reference kernels have the higher CPI. Call it "effective CPI",
because the QEMU build links libgcc while the RP2040 build links pico-sdk's divider and int64
wrappers. The Xtensa rows validate nothing: both sides are confounded (B1). Formulas:
`\EmuDevCpi<B><Rt><M>` = cycles / `instr_median`, and `\EmuDevRatioGap<B><M>` = `\DevLatRatio...TflmRef` / `\EmuArmRatio`.

**Fusion.**
- ARMv6-M instructions, unfused against fused: +47.7% / +51.9% (`\EmuArmNofuseRatio*` 1.48 / 1.52).
- RP2040 latency: +38.0% / +42.2%. Fusion saves 27.5% and 29.7% of latency against 32.3% and 34.1% of
  instructions, because the extra unfused work is streaming loads and stores with a lower effective
  CPI (1.28 and 1.31, against 1.37 and 1.39).
- ESP32-S3: +22.7% / +11.3%. LX6: +25.8% / +25.6%.
- The Xtensa emulated +26% / +28% is again `-O2`-confounded.
- Sentence: "On the RP2040 fusion saves 27.5% and 29.7% of latency (18% and 10% on the ESP32-S3), less
  than its 32-34% instruction saving under emulation."

**Conference structure.** Now that device data exist, cut Sec. emu to one paragraph: target-ISA
bit-exactness (which the device hashes now also show) plus the ARMv6-M corroboration above. Drop the
Xtensa ratio.

**Stale libgcc text (round-2 N2/Q3, still open).** L225-228, L477-479, J-L1504-1506 and J-L1551-1552.
Verified with `nm -u` on the flashed objects: RP2040 `mnist_cnn` has none; `cifar_mobilenet` has only
`__aeabi_idiv`, which the map resolves to pico-sdk's `pico_divider/divider_hardware.S`, the RP2040's
SIO hardware divider. Xtensa has none. So "no hardware divide" (L244) is wrong for the chip: the core
has no divide instruction, but the SoC has a divider. "The libgcc helpers it needs on the Cortex-M0
... are exact" tests nothing on the device; replace it with the cross-board hash identity of M8.

### M10. Reproducibility (round-2 N8) and what the Artifact paragraph may promise.

- **Training.** The checkpoints were produced at `b777998` (MNIST seed 0), `2e9403d` (MNIST seeds
  1-2), `7ffe60f` (CIFAR seed 0), `19829bd` with a resume at `77f6b7e` (CIFAR seeds 1-2, MNIST 10-epoch),
  and `19829bd`, `77f6b7e`, `d8c511d` (ResNet-8). None contains `cd436c6` (explicit `fmaf`,
  `-ffp-contract=off`), `6f053dd` or `59aac5c`, all of which changed the training kernels
  (`git merge-base --is-ancestor`). Retraining at HEAD reproduces the checkpoints statistically, not
  bit for bit.
- **Device images.** Built from dirty trees, with cached gitignored `sdkconfig`s; the RP2040 builds
  record no version (B2b).
- **Xtensa emulation.** At pre-alignment flags (B1).
- **Proposed Artifact text.** "`make -C paper tables` regenerates every table and scalar from the
  committed CSVs and logs. Also committed are the trained checkpoints, the per-image int8 logits of
  the embedded test sets on the host, under QEMU and on the ESP32-S3, and every device UART log
  with its build log [and the build configurations of the flashed images]. Three things are not
  reproducible bit for bit from the repository. Training: the checkpoints were produced at the commits
  listed in their logs, on Apple clang/arm64, before later fp32-kernel changes, so retraining at HEAD
  reproduces them statistically. The device images: they were built from working trees with
  uncommitted changes. The Xtensa instruction counts: they predate the `-O3` change." Promise "the
  int8 pipeline from a committed checkpoint regenerates `model.c` byte for byte" only if a test
  checks it. I did not verify that one does.

### M11. In-progress items that must land, or be date-qualified, before submission (brief facts 3 and 4)

The fuzz campaign (`\FuzzModels` = 1,000, `\FuzzBytesDiff` = 0; L396-400, J-L1323ff) predates the
`5f51cf3` kernel rewrite. Its re-run is in progress: `results/fuzz_codegen.csv` is modified in the
working tree. The scale-study coverage is likewise in progress: `results/scale_rounding.csv` already
has uncommitted `mnist-sgd-e10-*` rows. If either has not landed by submission, write "on the kernels
of 2026-09-26" and "four of the twelve trained checkpoints".

---

### Minor (both papers unless marked)

- **m1** L244 "no hardware divide": see M9. Also, QEMU's libgcc division is one source of the
  emulated/device CPI gap on CIFAR-10.
- **m2** "USB CDC and UART interrupts and the FreeRTOS tick ... add proportional noise, not bias"
  (L561-562, J-L1644-1646). pico-sdk's `stdio_usb` (enabled, `firmware/rp2040/CMakeLists.txt` L31)
  services USB from a periodic interrupt during timing. A near-constant duty cycle is a proportional
  *bias* that cancels in ratios and inflates absolute milliseconds. Say that.
- **m3** On the ESP32-S3, FreeRTOS runs SMP. The benchmark task is pinned to CPU0
  (`CONFIG_ESP_MAIN_TASK_AFFINITY_CPU0`), core 1 is idle, and ESP-NN's opt-in dual-core mode is not
  enabled (no `esp_nn_dual_core_enable` symbol in the ELF). Say "pinned to core 0, core 1 idle"
  rather than "single-core". This also answers round-2 Q10.
- **m4** The whole-boot stack mark is non-deterministic, varying by up to 148 B between reboots
  (RP2040 TFLM-ref MNIST: 1,384 against 1,236; mcugrad 764 against 816), because USB interrupt frames
  land on the main stack. Use the maximum over the two captures. R margins of at least 2.3 KB are
  unaffected.
- **m5** Say what "peak RAM = static + stack high-water" excludes:
  - heap (pico-sdk's 2,048 B `.heap` reservation; the ESP-IDF heap, including the 16 KB main-task
    stack it allocates)
  - the RP2040 core-1 stack, which TFLM+CMSIS-NN uses (M1)
  - the S3 interrupt stack
  - IRAM

  Call the result "a lower bound on the RAM the image needs".
- **m6** Replace "small against the inference" for TFLM's input copy (L564-566) with a bound. The copy
  is 784 or 3,072 B; even at a pessimistic 8 cycles per byte it costs at most 0.12% of TFLM's RP2040
  latency and at most 0.4% of ESP-NN's S3 latency (derived).
- **m7** "The ESP32-S3 rows order the same way" (L434). On the S3 `mnist_cnn` row, onnx2c's model plus
  runtime is 111 B *smaller* than mcugrad's (11,546 against 11,657 B, from the `-O2` maps). Re-check
  after M3.
- **m8** MCUNet (L72, J-L86): the source says the interpreter "increase[s] latency by 22%"
  (`research_round2.md` L13), which is not "22% of latency".
- **m9** helia's description: see M4.
- **m10** ESP-NN's "43x": see M7.
- **m11** `tab:latency` caption "stack high-water per image" should say "whole-boot stack high-water".
  The "Acc" column needs a subset note (M6).
- **m12** The linker-map RAM attribution books TFLM's `g_arena` (defined in `tflm_main.cc`) under
  "platform" (`linkmap.csv` `ram_bytes`: tflm model 0, runtime 72, platform 66,464). Fix the
  classifier before any RAM split is printed.
- **m13** "Seed~0 checkpoints are deployed" (L240-241) reads as including `resnet8`. Write "the
  seed-0 `mnist_cnn` and `cifar_mobilenet` checkpoints are deployed; `resnet8` is trained but neither
  quantized nor deployed" (see Section 3, item 1).
- **m14** L434-435: the `\ref` lost its backslash-r, so the PDF shows "ef{sec:claim}".
- **m15** Describe the units (M2 item 6): module, silicon revision, PSRAM, flash mode, clock and
  boot2. These are the parameters board-to-board variance depends on.
- **m16** Every log has `us_max` per pass. Real-time readers want the worst case; add a column.
- **m17** "Simulator accuracy is the accuracy of the C artifact" (L218-219). C against the simulator
  was checked on 1,000 images per model (`tab:quant`: C≠sim 0 / 1,000), so the 10,000-image figure
  is an extrapolation backed by the fuzzer. Say so.
- **m18** "Built with the same compiler and optimization level" (claim, L116). ESP-NN's SIMD sources
  are built at `-O2` by its own CMake (DECISIONS 2026-10-10 item 1). Mention it.
- **m19** Conclusion L598-600: "so the pre-registered claim holds on both boards" does not follow
  from an RP2040-only sentence.

### Journal-only

- **J1 (blocker for the journal).** The device narrative contradicts the regenerated macros:
  - J-L72-77 "(\DevClaimLegsPending verdicts) await a board ... so no latency is reported" now
    renders "(0 verdicts)"
  - J-L176-178 and J-L1105-1108 "No board was available"
  - J-L1566-1580 "Every cell is pending", next to a filled table
  - J-L1620 "every cell that would show a speed-up on hardware is empty"
  - J-L1627-1640 "No board"
  - J-L1749-1750: the next measurement "is on-device latency"

  The journal cannot be rebuilt from the current CSVs without becoming self-contradictory.
- **J2** Round-2 N7 overreach at J-L1204-1206 (M6).
- **J3** "The seed spread is the yardstick" (J-L359-362, J-L1210-1213, J-L1270-1271, J-L1618-1619)
  and the `fig:quantlayers` caption (J-L1259) (M6).
- **J4** False generalisations at J-L241-246 and J-L1605-1614 (M4).
- **J5** Mechanism wording at J-L806-808, J-L816 and J-L830-832 (M5). The arithmetic is correct.
- **J6** The interpreter/kernel decomposition at J-L1112-1114, J-L1575-1578 and J-L1652-1653 (M7).
- **J7** "The TFLM tightened-arena figure is host-measured until the two-pass on-device run replaces
  it" (J-L1687-1688). The device logs already give `arena_used`; use them (B2a).
- **J8** Contribution 5, emulation (J-L154-158): demote it. Its Xtensa half is confounded (B1).
- **J9** "Both boards here run single-core" (J-L1635) (M1).

---

## 2. Round-2 points that the device data now answer

| Round-2 item | Status now | Evidence |
|---|---|---|
| S1: no timing on a real core | **answered** | `device.csv`: 33 rows on 3 boards, with reboot replicates |
| S5: bit-exactness narrower than written; no CMSIS-NN/ESP-NN against TFLM-ref | **answered for both models**; `add` still open | identical `out_hash` for mcugrad, tflm and tflm_ref on RP2040, S3 and LX6 (`\DevTflmOptOutputDiffers*` = no); `dump/esp32s3_vs_host.csv` 1,000/1,000 and 400/400 identical |
| S8: scalar and vendor kernels conflated | **answerable** | LX6 control (ESP-NN ANSI C) and cycles per MAC (M7) |
| M7: unpaired, causal accuracy claims | **partly** | exact McNemar on committed host dumps (M6) |
| N2: version skew between sizes and C | **recurs** (M3) | linker maps pre-v2, `-O2` on S3; RP2040 TFLM/onnx2c sizes pre-v2; libgcc text still stale (M9) |
| N10(a): S3 ordering against onnx2c | **answered** | onnx2c's M+R is 111 B smaller on S3 `mnist_cnn` (`-O2` maps; re-check after M3) |
| Q2: which compiler version the size tables describe | **answered** | M3 |
| Q3: what the libgcc sentence tests | **answered** | none for `mnist_cnn`; `__aeabi_idiv`, resolved to the SIO divider, for `cifar_mobilenet`; none on Xtensa; the device hash identity replaces the sentence |
| Q4: kernel rewrite tuned against the ARMv6-M count? | **partly** | the LX6 is an ISA the rewrite never targeted: TFLM-ref/mcugrad 4.03x / 3.38x, close to the RP2040's 3.94x / 3.28x |
| Q8: do the flips cancel? | scale flips: **not answerable** (no per-image data committed); fusion flips: 7 against 6, p = 1.0 | M5, M6 |
| Q9: static RAM 23,880 B against a 7,840 B arena | **answered** | `linkmap.csv` `ram_bytes`: model 7,840 + platform 16,040, of which 8,000 B are timing buffers; TFLM's arena misbooked (m12) |
| Q10: reentrancy and the second core | **answered** | S3: pinned to CPU0, ESP-NN dual-core off; RP2040: TFLM+CMSIS-NN *does* use core 1 (M1) |
| Q11: 5-epoch or 10-epoch recipe | **pending** | background run (M5, M11) |
| Q14: how much stack `model_run` itself uses | **answered, approximately** | `stack_infer_bytes`: mcugrad 388 / 692 B (RP2040) and 400 / 544 B (S3), against TFLM's 1,692 / 1,708 and 2,480 / 2,776 B; still includes harness frames |
| Q15: what the S3 footprint row adds | **changed** | the S3 now carries latency; its footprint row is still the `-O2` image (M3) |
| N1, N4, N5, N8, N9; Q1, Q5-Q7, Q12, Q13 | **open** | not addressed by device data (N7 is fixed in the conference, open in the journal) |

Venue impact, one line: the device data move ACM TECS from "do not submit" to "major revision, if
B1-B2 and M1-M4 are fixed". For MLSys, the remaining gap (no technique that beats a vendor-kernel
baseline on a metric MLSys weighs) is unchanged.

---

## 3. Questions a strong reviewer will still ask, and whether existing data close them

1. **"Is ResNet-8, or any residual `add`, measured anywhere?"** No: it is not quantized, not emitted,
   not checked against TFLM, and not run on a device. The planner saving for `resnet8` (L460-462) comes
   from the IR, and its scale-study rows are untrained controls. Places a reader can misread: L234-241
   (Models; "Seed~0 checkpoints are deployed"), L462, L581 ("covers three architectures"). Fix with
   text (m13), plus one sentence in the device section: "No residual model was deployed."
   *Closable by text only.*
2. **"Did the baselines run as configured?"** Closable now from the artifacts: assertions (B1),
   arena (B2a), dual core (M1).
3. **"Why is mcugrad faster than CMSIS-NN on the M0+?"** Not separable without per-op timing. The
   cycles per MAC (M7) and the CMSIS-NN dual-core split (M1) bound the discussion. *Partly closable.*
4. **"How far is the scalar C from the M0+'s floor?"** At 12-13 cycles per MAC, mcugrad is roughly 2x
   a tight `ldrsb`/`muls`/`adds` loop on a 2-cycle-load core (an estimate, not a measurement). Report
   cycles per MAC and leave the floor uncomputed. *Partly closable.*
5. **"Unit-to-unit and memory-configuration sensitivity?"** Partly closable: reboot replicates,
   frequency sweep, Chhetri's 0.075% (M2).
6. **"Is fusion accuracy-neutral?"** Closable on the embedded sets (M6). Not closable on 10,000 images.
7. **"Does the scale hazard affect a real converter?"** Not closable. Scope it (M4).
8. **"Energy, `-Os` builds, compiler-version sensitivity, MLPerf Tiny workloads, tflmc/EON as an AOT
   baseline?"** Not closable. Limitations only.
9. **"Is per-image worst-case latency bounded?"** Closable: `us_max` is in every log (m16).

---

## 4. What I could not verify

- The ONNX operator schemas' allowed scale dtypes (M4). `onnx/docs/Operators.md` is not in the repo,
  and I did not web-search.
- That the S3 and RP2040 ELFs in the build directories are byte-identical to the images flashed on
  2026-10-13/14. Timestamps and build logs are consistent with it; nothing was hashed at capture
  time.
- The contents of the "dirty" working trees behind the device builds. Firmware commits between
  `c26cbf8` and `0692293`: none.
- Whether the right-sized TFLM arenas (device `arena_used`, rounded up to 16 B) would run without
  further slack. The derived R verdicts assume they would; the smallest margin, 2.3 KB, leaves room.
- That `make -C paper tables` is deterministic and regenerates `numbers.tex` byte for byte. Running
  it would modify tracked files, and two background runs are writing to `results/`.
- Interpreter overhead and per-layer cost (no per-op timing in any log). I also did not check whether
  pico-sdk's int64 wrapper changes TFLM-ref's ARMv6-M effective CPI relative to libgcc.
- Shin's and Chen's papers beyond `paper/notes/citations.md`; Kierstead's competitive ratios.
- The in-progress background runs: the scale-study extension, the fuzz re-run, and the Xtensa
  emulation if one is running (`build-emu-*` was regenerated today).
