# Round-3 staleness audit of the journal version (`paper/journal/main.tex`, tree `eb496ff`, 2026-10-21)

Read-only audit. `Lnnn` = line in `paper/journal/main.tex` at `eb496ff` (1766 lines); `C-Lnnn` = line in
`paper/main.tex` at `eb496ff` (610 lines). Every macro named below exists in `paper/tables/numbers.tex` at
`eb496ff` unless marked **[NEEDS MACRO]** (section 4). "Derived" marks arithmetic I did on committed numbers
for this audit; derived numbers are never for the paper.

Variant tags, for text whose truth depends on work not done yet:

| tag | applies after |
|---|---|
| `[NOW]` | true at `eb496ff` as is |
| `[IF-EMU-RERUN]` | the Xtensa QEMU counts are re-run with the device flags (`make emu --isa xtensa`) |
| `[IF-SCALE-RERUN]` | the background `bench/bench_scale_rounding.py` run finishes and `make -C paper tables` is re-run (3 of 16 new rows were in `results/scale_rounding.csv` at 11:43 today) |
| `[IF-FUZZ-RERUN]` | the background `bench/fuzz_codegen.py` run finishes and is committed |
| `[IF-SIZES-RERUN]` | `make sizes` (no board) rebuilds every image and re-runs `collect_static.py` and `collect_linkmap.py` |
| `[IF-TIGHT-ARENA-RUN]` | `make measure --tight-arena` captures exist for `tflm` and `tflm_ref` on both claim boards |

**Item count: 58 journal items (section 2), 15 conference defects (section 3), 8 macro requests (section 4),
9 evidence actions (section 5).**

---

## 0. Facts verified for this audit (beyond the 7 established ones)

- **F1. The two-pass TFLM arena right-sizing never happened.** All 12 TFLM captures
  (`results/logs/device/{tflm,tflm_ref}/{rp2040,esp32s3,esp32}_*.log`) report
  `arena_capacity_bytes=47744` (mnist) or `98304` (cifar). That is the shipped 4x planner peak + 16 KiB.
  There is no `results/logs/device/<rt>/loose/` directory. The `arena_bytes` column of `results/device.csv`
  for TFLM rows (9,524-9,588 B and 44,900-44,972 B) is the arena the interpreter reported *using*.
  `static_ram_bytes` (64-68 KB and 109-113 KB) still contains the full capacity. Leg R is
  `make_tables.claim_macros` -> `_peak()` = `static_ram_bytes + stack_bytes`, so every R verdict was computed
  against the shipped capacity. `docs/SPEC.md` section 2 ("peak RAM ... right-sized to the reported
  `arena_used_bytes` before the comparison") and section 3 rule 4 require right-sizing.
  Derived check: static RAM - capacity + used rounded to 16, + stack. Under it all four R verdicts would
  still hold. The tightest cell is ESP32-S3 `mnist_cnn`: mcugrad 31,492 B against TFLM-ref about 33,796 B.
- **F2. No provenance sidecar exists, and `make measure` was not the capture path.** There is no `*.meta.json`
  under `results/logs/device/`, and none is gitignored. The captures came from `bench/device_run_rp2040.py`
  and `bench/device_run_esp32s3.py` (commits `29322f3`, `35dfc8d`, `d0e5d2d`). Neither runner calls
  `measure.py`'s validity gate, writes a sidecar or has a tight-arena pass. `docs/DEVICE_RUNBOOK.md` section 0
  still says `make measure` is "Not yet run on a board". `HARDWARE_TODO.md` line 3 still says
  "Nothing below has been run on hardware".
- **F3. Tag `fin-m2` does not exist.** `git tag -l` and `git ls-remote --tags origin` show only `fin-m1` and
  `m1`..`m9`. Harness v2 is `c97ca91`..`0b5539f` (2026-10-10). The ESP images print `git describe` at boot:
  `fin-m1-41-gc26cbf8-dirty` (ESP32-S3, 32 logs), `fin-m1-43-g0692293-dirty` (5), `fin-m1-45-g9075222-dirty`
  (ESP32, 20). `c26cbf8` contains harness v2. The only later change to `firmware/common/bench_main.c`
  (`9075222`) sits behind `#ifdef BENCH_FETCH_IMAGE`, which none of these boards defines. RP2040 logs carry
  no revision.
- **F4. Size and linker-map version skew.** `results/sizes/linkmap.csv` was last written by `a9c929e`
  (2026-10-10 15:35). That is before `84b7d24` (-O3/NDEBUG, 16:10) and before harness v2. The `.size` files
  were refreshed from the flashed ELFs (ESP32-S3: `0692293`; RP2040 mcugrad: `d0e5d2d`). RP2040
  `tflm`/`tflm_ref`/`onnx2c` `.size` files date from `216eba5` (2026-09-24). Their UART-reported flash is
  about 1.3 KB above the `.size` value (e.g. tflm mnist 962,644 vs 961,368), so they are not the flashed ELFs.
  Linkmap group sum against `device.csv` flash, by link:
  - equal on 6 links: RP2040 tflm, tflm_ref and onnx2c;
  - +1,288 to +1,296 B on the 5 RP2040 mcugrad links;
  - +1,440 to +14,496 B on all 11 ESP32-S3 links.

  So `\LinkmapEsp*` describe -O2, assertions-on builds of mcugrad and onnx2c, and assertions-on TFLM. The
  ESP32 (LX6) rows have no `.size` at all: flash and static RAM come from the board log
  (`bench/collect_static.py` L62).
- **F5. Two tests fail at HEAD.** I ran 4 test files (`test_bench.py`, `test_make_tables_flash.py`,
  `test_make_tables_device.py`, `test_device_logs.py`): 2 failed, 34 passed. The full suite was not run.
  - `tests/test_bench.py::test_static_cells_match_the_committed_size_files` fails: the ESP32 rows have
    non-PENDING sizes but no `.size` file.
  - `tests/test_make_tables_flash.py::test_model_only_flash_matches_linkmap` fails: rp2040/mcugrad/mnist_cnn
    is off by 1,296 B, above the 1,024 B tolerance.
- **F6. The libgcc helpers today.** I recompiled `firmware/generated/*/model.c`, unchanged since `5f51cf3`.
  - `arm-none-eabi-gcc` 15.3.1, `-mcpu=cortex-m0plus -mthumb`, `-O3` and `-Os`, `-ffreestanding -Werror`:
    `mnist_cnn` and `mnist_cnn_nofuse` have no undefined symbol. `cifar_mobilenet`, `_nofuse` and
    `_randinit` have only `__aeabi_idiv`, called twice at the entry of each `mg_dwconv2d_nhwc_s8` clone
    (byte offsets 30 and 40: output-shape division by stride), not in a channel loop.
  - `xtensa-esp32s3-elf-gcc` 14.2.0 (IDF) and 16.1.0 (bare), and `xtensa-esp32-elf-gcc` 14.2.0: no
    undefined symbol for any model, so no `__ashldi3`.
  - The only exported symbol is `model_run`.
  - The sources the paper cites, `results/MILESTONE_7.md` and `results/notes/esp32s3_build.md` (2026-09-24),
    are stale. `bench/check_generated_c.sh` only checks an allowlist that still permits `__aeabi_lmul`.
- **F7. Xtensa emulation provenance.** `results/emulated.csv` was last changed by `5f51cf3` (2026-10-03).
  The Xtensa logs are dated 2026-10-03 (mcugrad) and 2026-09-24 (TFLM), both before `84b7d24`.
  - mcugrad app: IDF default -O2 (`CONFIG_COMPILER_OPTIMIZATION_PERF`), IDF assertions enabled.
  - TFLM: component-forced -O3, assertions enabled.
  - ARMv6-M: -O3 -DNDEBUG for both.
  - All emulated images predate harness v2, so TFLM's input copy is outside its count (< 0.1 %, derived).
  - `results/notes/emulation.md`'s results table still shows the pre-`5f51cf3` ratios (2.54/2.70, 7.54/7.55).
- **F8. ESP32-S3 per-image logits.** From `results/logs/device/dump/esp32s3_vs_host.csv`: mcugrad, TFLM
  (ESP-NN) and TFLM (reference) give logits identical to the host build on 1000/1000 MNIST and 400/400 CIFAR
  images. onnx2c gives 873/1000 and 1/400.
- **F9. onnx2c's float build differs across targets.** RP2040 `cifar_mobilenet`: `out_hash` 705d9171 with
  333 correct. Host and ESP32-S3: 5cb4b334 with 334 correct. The RP2040 mnist hash equals the host's.
- **F10. Unexplained anomaly: TFLM's reference build is slow on the ESP32-S3.** `tflm_ref` `mnist_cnn` takes
  34.77 M cycles on the ESP32-S3 against 16.51 M on the ESP32 (LX6), with the same project, flags and
  240 MHz clock. mcugrad and TFLM+ESP-NN are both faster on the S3. On the S3 the cycle count is the same at
  80, 160 and 240 MHz (`results/logs/device/clock80|clock160`), so this is not a flash or cache-wait effect.
  tflm_ref/mcugrad: 10.07/8.61 on the S3, about 4.03/3.38 (derived) on the LX6, 3.94/3.28 on the RP2040.
- **F11. Builds.** RP2040 images are built with `PICO_BOARD=pico` and run on a Pico WH. ESP32-S3 has PSRAM
  off (`# CONFIG_SPIRAM is not set`). `make results` does not exist; the Makefile has `reproduce`, `sizes`,
  `measure`, `emu`.

## 1. Status of the baseline reviews (`review_round2.md`, `response_to_reviewers.md`)

| ID | Status today (journal) | Note |
|---|---|---|
| N1 every checkpoint | **open**; resolves `[IF-SCALE-RERUN]` | items 6, 8, 16-22, 50 |
| N2 version skew | **partly**: mcugrad sizes now from flashed ELFs; **new skew**: linkmap vs size files (F4), RP2040 TFLM/onnx2c sizes pre-v2; helper text stale (F6); fuzz predates rewrite, re-run in progress, and host fuzz never builds `MG_SRDHM_SPLIT16` | items 15, 24, 30, 33, 37, 40-44, 52 |
| N3 abstract | open (journal abstract longer than conference) | item 5 |
| N4 title | open (both papers) | item 1 |
| N5 "ONNX float64 initializer" | conference **fixed by deletion**; journal open (L244-246) | item 13 |
| N6 two flash tables | conference-only | - |
| N7 "does not inflate" | conference **fixed** (C-L371-373); journal open (L1205-1206) | item 28 |
| N8 retrain from HEAD | open | item 56 |
| N9 anonymity / TODO affiliation | open (L40, C-L32) | item 2 |
| N10a ESP32-S3 "same ordering" | journal names TFLM only (acceptable); onnx2c tie unmentioned | item 36 |
| N10b typed numbers | open; new case: L1623 "26 graphs" has no `\src` and duplicates `\ScaleRndAllModels` | items 47, 57 |
| S1 latency | **resolved by data** (text pending); Xtensa ratio still unexplained, and F10 adds an anomaly | items 42, 45 |
| S5(iii) vendor TFLM vs TFLM-ref | **resolved by data**: equal hashes on every cell (`\DevTflmOptOutputDiffers*` = no) and the S3 per-image dump (F8); text pending | items 45, 51 |
| S8 kernel vs interpreter share | **resolved by data**; text pending | item 45 |
| S9 mixed-ISA range | open (L1535, C-L489) | item 41 |
| M7 causal accuracy wording | open (both) | item 38 |
| M9 "no reported accuracy" | open (L966, C-L356) | item 20 |
| Q3 (helpers) | answered by F6 | item 15 |
| Q5 (SPLIT16 checks) | `tests/test_int8_kernels.py::test_requant_split16_path_matches_exact_reference` (20,000 random cases + every 16-bit limb-boundary pair) + ARMv6-M emulation + RP2040 hashes; fuzz does not cover it | item 31 |
| Q14 (stack) | device stack now measured (`\Dev*StackBytes`, `\Dev*StackInferBytes`) | - |

---

## 2. Ordered items (by position in `paper/journal/main.tex`)

### 1. L36-37: title
- (b) "...and the Scale-Precision Rule for Cross-Runtime Bit-Exactness"
- (c) N4, still open: L124 says "We do not claim the rule as new". Not a device-data issue. This is the author's decision.
- (d) Optional (from `response_to_reviewers.md` N4): `mcugrad: A Differentially Tested Train-to-C99 Pipeline for Int8 CNNs on Microcontrollers, and How Often Scale Precision Breaks Cross-Runtime Bit-Exactness`
- (e) C-L28-29 has the same title.

### 2. L40: author block
- (b) "TODO Affiliation"
- (c) N9/S9, open.
- (d) Fill the affiliation, or anonymize for a double-blind venue.
- (e) C-L32 has the same placeholder.

### 3. L42: running head
- (b) `\markboth{Journal version, September 2026}`
- (c) The device data landed 2026-10-13/14, and the draft is being revised in October.
- (d) `\markboth{Journal version, October 2026}{Sahu: mcugrad and the scale-precision rule}`. Update the right-hand mark if the title changes.
- (e) n/a.

### 4. L58-61: abstract, cross-runtime agreement
- (b) "...compiled into the firmware, on the host and under QEMU;"
- (c) Incomplete. Output identity now also holds on the boards: `\DevRpMcugradMnistCnnOutHash` equals the tflm and tflm_ref hashes on every board (F8, device.csv).
- (d) `...compiled into the firmware, on the host, under QEMU and, by an output hash over every logit, on the boards;`
- (e) C-L46-49 keeps the old phrase; its device sentence C-L59 covers the boards instead.

### 5. L68-74: abstract, last sentences
- (b) "The paper also states a pre-registered, falsifiable device claim ... its latency, peak-RAM and accuracy legs (\DevClaimLegsPending\ verdicts) await a board and are marked as such, so no latency is reported."
- (c) **False.** It prints "(0 verdicts) await a board". In fact `\DevClaimLegsHolds`=16 and `\DevClaimLegsPending`=0, and `results/device.csv` has 32 of 33 rows measured.
- (d) Replace from "build. Under ARMv6-M emulation" to the end of the abstract:
  ```latex
  build. Under ARMv6-M emulation it retires
  \EmuArmRatioCifarMobilenet--\EmuArmRatioMnistCnn$\times$ fewer instructions per inference than
  TFLM with reference kernels, with logits bit-identical to the host build on both target ISAs. On
  a Raspberry Pi Pico it runs the MNIST model in \DevRpMcugradMnistCnnMsMedian\,ms and the CIFAR-10
  MobileNet in \DevRpMcugradCifarMobilenetMsMedian\,ms: TFLM takes
  \DevLatRatioRpTflmMnistCnn$\times$ and \DevLatRatioRpTflmCifarMobilenet$\times$ as long with
  CMSIS-NN kernels and \DevLatRatioRpTflmRefMnistCnn$\times$ and
  \DevLatRatioRpTflmRefCifarMobilenet$\times$ with reference kernels, and both report the same
  output hash as the generated C. On an ESP32-S3 TFLM's reference kernels take
  \DevLatRatioEspTflmRefMnistCnn$\times$ and \DevLatRatioEspTflmRefCifarMobilenet$\times$ as long,
  but TFLM with Espressif's SIMD ESP-NN kernels is faster than the scalar generated C. A
  pre-registered, falsifiable device claim, tested on both boards, holds in all
  \DevClaimLegsHolds\ of its leg verdicts.
  ```
  - `[NOW]` Insert before the final period: `, its peak-RAM leg measured against TFLM's shipped rather than right-sized arena` (F1).
  - `[IF-TIGHT-ARENA-RUN]` No clause.
  - Optional: drop the emulation sentence (the conference did) to shorten the abstract (N3).
- (e) C-L54-63.

### 6. L124-127: introduction, scale-study coverage
- (b) "we characterize systematically, over every checkpoint we trained and over untrained controls, how often..."
- (c) **False today (N1).** `results/weights/` holds 12 trained checkpoints; `scale_rounding.csv` has 4 of them in the committed macros.
- (d)
  - `[NOW]` `...we characterize systematically, over \ScaleRndTrainedModels\ graphs from trained checkpoints of two architectures and \ScaleRndRandinitModels\ untrained controls of three, how often...`
  - `[IF-SCALE-RERUN]` Keep "over every checkpoint we trained".
- (e) C-L101 has the same open defect.

### 7. L129-135: "This article is the journal version..."
- (b) "It keeps every claim of that paper and adds the material a seven-page format could not hold: ..."
- (c) False today: the conference reports on-device latency and verdicts (C-L54-63, C-L504-550) that the journal lacks. Also, the conference build is now 10 pages (`paper/build/main.log`), so "seven-page" contradicts the current companion.
- (d) `It keeps every claim of that paper, including its on-device measurements, and adds the material the conference format could not hold: ..., the full footprint and latency tables for all three boards, the emulation methodology and its comparison with the measured latency, and a reproducibility section describing how each number is regenerated.`
- (e) n/a.

### 8. L139-143: contribution 1
- (b) "over every checkpoint we trained"
- (c), (d) Same as item 6, same variants.
- (e) C-L101.

### 9. L151-153: contribution 4
- (b) "on the RP2040 and ESP32-S3"
- (c) Minor: `device.tex`, `device_memory.tex` and `ablations.tex` now also carry ESP32 (LX6) rows.
- (d) `...on the RP2040 and ESP32-S3, and on an original ESP32 outside the claim, with fusion and planner ablations from emitted binaries (Section~\ref{sec:footprint}).`
- (e) C-L108-110.

### 10. L158-160: contribution 6
- (b) "...and the state of its four legs today"
- (c) Stale: the legs are now decided.
- (d)
  ```latex
    \item On-device latency, peak RAM, stack and output hashes of mcugrad, TFLM with vendor and
          with reference kernels, and onnx2c on an RP2040 and an ESP32-S3, plus an original ESP32
          measured outside the claim; and a pre-registered, falsifiable device claim with its
          refutation rule, the harness and like-for-like protocol that test it, and its verdicts:
          \DevClaimLegsHolds\ of sixteen hold (Sections~\ref{sec:setup} and~\ref{sec:devlat}).
  ```
- (e) C-L111-112.

### 11. L163-178: "The device claim"
- (b) "(R) a lower peak RAM (static .data plus .bss plus stack high-water) than TFLM ..." and "Leg F is decided today from linker maps ...; legs L, R and A await a board, and the overall verdict reads \DevClaimOverall."
- (c)
  - (i) The last sentence is **false**.
  - (ii) The registered R metric includes TFLM's arena right-sized to its reported use (`docs/SPEC.md` section 2). The paragraph omits that, and the verdicts did not apply it (F1).
- (d)
  - In (R), after "stack high-water", insert `, with TFLM's arena right-sized to what its interpreter reports using`.
  - Replace from "Leg F is decided today" to the end of the paragraph:
    ```latex
    Leg F is decided from linker maps and legs L, R and A from on-device captures
    (Section~\ref{sec:devlat}): \DevClaimLegsHolds\ of the sixteen verdicts hold,
    \DevClaimLegsRefuted\ are refuted, \DevClaimLegsInconclusive\ are inconclusive and
    \DevClaimLegsPending\ are pending, so the overall verdict reads \DevClaimOverall.
    ```
  - `[NOW]` Append: `The R verdicts were computed with TFLM's shipped arena capacity rather than the right-sized arena the claim specifies (Section~\ref{sec:devlat}).`
  - `[IF-TIGHT-ARENA-RUN]` Omit that sentence.
- (e) C-L114-125. The conference has the same omission and the same deviation; it is not a reference for (ii).

### 12. L180-187: roadmap
- (b) "Section~\ref{sec:results} the results."
- (c) Minor.
- (d) `Section~\ref{sec:results} the results, from training to on-device latency on three boards.`
- (e) n/a.

### 13. L244-246: background on where scales live
- (b) "Any Python quantizer that keeps float scales, and any ONNX initializer stored as float64, builds such a producer."
- (c) N5: unsupported generalization. The conference deleted the sentence.
- (d) `A producer that derives multipliers from higher-precision scales than the ones it stores, as mcugrad's own quantizer did and as a CMSIS-NN test generator did~\cite{heliacoretester215}, builds such a program.`
- (e) C-L313-318 (sentence absent).

### 14. L273-276: related work (optional)
- (b) "no figure is published for the Cortex-M0+"
- (c) Still true of the literature, but this paper now measures both TFLM kernel sets on an M0+.
- (d) Append: `Section~\ref{sec:devlat} measures both TFLM kernel sets on an RP2040.`
- (e) n/a.

### 15. L693-703: C99 emitter, libgcc helpers
- (b) "It does show libgcc integer helpers on the cross targets: \_\_aeabi\_lmul and \_\_aeabi\_llsl ... and \_\_ashldi3 on Xtensa ... no libc or libm symbols and four libgcc integer helpers"
- (c) **Stale since `5f51cf3` (F6).**
- (d) Replace from "\texttt{nm} on the resulting objects" through the `\src{results/notes/esp32s3\_build.md}` at L703:
  ```latex
  \texttt{nm} on the resulting objects shows one exported symbol, \texttt{model\_run}, and no libc or
  libm reference. On the Cortex-M0+, which has neither a 32$\times$32$\to$64-bit multiply nor a
  divide instruction, the kernel header computes SRDHM from four 16$\times$16-bit products in
  32-bit arithmetic (\texttt{MG\_SRDHM\_SPLIT16}, the default on ARMv6-M) and RDBPOT's mask without
  a 64-bit shift, so the only libgcc helper left is \texttt{\_\_aeabi\_idiv}, which the depthwise
  convolution calls on entry for its output shape; \texttt{mnist\_cnn}, which has no depthwise layer,
  references none, and on the RP2040 pico-sdk routes the division to the chip's hardware divider.
  The Xtensa objects reference no helper. The honest statement is therefore no libc or libm symbol
  and at most one libgcc integer helper, checked with \texttt{arm-none-eabi-gcc} and with two Xtensa
  compilers (the ESP-IDF-pinned GCC~14.2 and a bare GCC~16.1).\src{bench/check\_generated\_c.sh, results/notes/esp32s3\_build.md}
  ```
- **[NEEDS EVIDENCE FILE]** Both `\src` targets still show the old list; refresh them first (action A6).
- (e) C-L224-228 is equally stale ("64-bit multiply and shift; division on the Cortex-M0+"). Do not adapt it.

### 16. L847-855: sweep methodology
- (b) "We ran it on \ScaleRndAllModels\ graphs. Four are trained checkpoints, mnist\_cnn seeds 0--2 and cifar\_mobilenet seed~0, ... which no trained checkpoint exercised at the time of the sweep."
- (c) True `[NOW]`; false after the rerun.
- (d) `[IF-SCALE-RERUN]`: `Twelve are trained checkpoints: \texttt{mnist\_cnn} seeds 0--2 of the deployed five-epoch recipe and seeds 0--4 of the ten-epoch recipe, \texttt{cifar\_mobilenet} seeds 0--2 and the seed-0 \texttt{resnet8}, each quantized fused and unfused, giving the \ScaleRndTrainedModels\ trained graphs ...` and end the paragraph with `...the residual network adds the \texttt{add} requantization path, which the trained \texttt{resnet8} also exercises.` "Twelve" is typed; prefer **[NEEDS MACRO]** `\ScaleRndTrainedCheckpoints`.
- (e) C-L323-326 (same).

### 17. L857-865: `tab:scale` caption
- (c) `[IF-SCALE-RERUN]` The table grows from 8 to 24 rows. The caption stays true ("Full 10,000-image test sets").
- (d) No change; check that the float still fits a column.

### 18. L909-931: "Trained checkpoints" results
- (c) `[IF-SCALE-RERUN]` The new rows are not discussed.
- (d) After L931 add: `The other two CIFAR-10 seeds differ on \ScaleRndCifarOneZeroSgdSOneImagesLogitDiff\ and \ScaleRndCifarOneZeroSgdSTwoImagesLogitDiff\ images, the trained \texttt{resnet8} on \ScaleRndCifarOneZeroResnetSgdSZeroImagesLogitDiff, and the five ten-epoch MNIST seeds on \ScaleRndMnistSgdEOneZeroSZeroImagesLogitDiff, \ScaleRndMnistSgdEOneZeroSOneImagesLogitDiff, \ScaleRndMnistSgdEOneZeroSTwoImagesLogitDiff, \ScaleRndMnistSgdEOneZeroSThreeImagesLogitDiff\ and \ScaleRndMnistSgdEOneZeroSFourImagesLogitDiff.` These stems come from `camel()` of the labels; verify after regeneration. `[NOW]` No change.

### 19. L945-951: totals
- (c) Macro-driven; the numbers update automatically.
- (d) No change.

### 20. L961-968: "the trained ResNet-8 has not been quantized ... changed emitted constants and no reported accuracy"
- (c) `[IF-SCALE-RERUN]` "has not been quantized" becomes false. M9 is open: `tab:scale` shows +0.01 for `cifar10-sgd-s0-nofuse`.
- (d)
  - `[IF-SCALE-RERUN]` `...and the trained ResNet-8 has been quantized only for this sweep; it is neither emitted nor compared against TFLM.`
  - Always: `...changed emitted constants and no accuracy reported for the emitted models, arena or size`.
- (e) C-L355-356 (same).

### 21. L976-979: scope of the rule
- (b) "the add path is exercised by the residual controls in the simulator"
- (d)
  - `[IF-SCALE-RERUN]` `...by the residual controls and the trained \texttt{resnet8} in the simulator`.
  - Optional, `[NOW]`: after "only against TFLM's reference kernels", add `; with the rule in place, TFLM's CMSIS-NN and ESP-NN builds also report the generated C's output hash on the boards (Section~\ref{sec:devlat})`.

### 22. L1011-1014: `resnet8` "everywhere else it appears with random weights ... for compiler coverage only"
- (d) `[IF-SCALE-RERUN]` `...; apart from the scale sweep of Section~\ref{sec:scale}, which quantizes the trained checkpoint, it appears with random weights, labelled \texttt{randinit}, for compiler coverage only, and no accuracy is claimed for it.`

### 23. L1028-1045: boards and toolchains
- (b) "The RP2040 (Raspberry Pi Pico: dual Cortex-M0+, ...; no hardware divide, no SIMD, no DWT cycle counter) ... The ESP32-S3 ... at the IDF default \texttt{-O2}"
- (c)
  - (i) **-O2 is stale** since `84b7d24` (the main component appends `-O3` after IDF's `-O2`; `sdkconfig.defaults` sets ASSERTIONS_DISABLE). It **contradicts L1097-1099**.
  - (ii) "no hardware divide" **contradicts L1494 and L1557** ("pico-sdk's hardware-divider"): the M0+ lacks a divide instruction, but the RP2040 has the SIO divider.
  - (iii) The boards are never named (Pico WH, ESP32-S3 board), and the `esp32` rows that appear in four generated tables are never introduced.
  - (iv) The RP2040 flags are `-O3 -DNDEBUG`.
- (d) Replace from "The RP2040 (Raspberry Pi Pico" through "for the second compile-only proof.":
  ```latex
  The RP2040 is a Raspberry Pi Pico WH (dual Cortex-M0+, 264\,KB SRAM, 2\,MB flash; no divide
  instruction, which pico-sdk routes to the chip's SIO hardware divider, no SIMD and no DWT cycle
  counter; images use pico-sdk's plain \texttt{pico} board definition), built with
  pico-sdk~2.1.1~\cite{picosdk} and \texttt{arm-none-eabi-gcc}~15.3.1 from the Arm GNU Toolchain
  15.3.Rel1 at \texttt{-O3 -DNDEBUG}. The ESP32-S3 (Xtensa LX7, 512\,KB SRAM; PSRAM not enabled) is
  built with ESP-IDF~v5.5.5~\cite{espidf} and its pinned \texttt{xtensa-esp-elf-gcc}~14.2.0; every
  image on it, the TFLM component included, is \texttt{-O3} with assertions off (see the protocol
  below). An original ESP32 (WROVER module, ESP32-D0WD-V3, Xtensa LX6), measured after the claim was
  registered and outside it, is built from the same ESP-IDF projects with the same flags. A bare
  \texttt{xtensa-esp-elf}~16.1.0 is used for the second compile-only proof.
  ```
- (e) C-L243-254 (adapt "captured on a Raspberry Pi Pico WH and an ESP32-S3 board"). C-L243-244 has the same "no hardware divide" slip. C-L512-514 has the ESP32 sentence.

### 24. L1047-1075: size measurement
- (c)
  - (i) L1053-1054 "the on-device stack high-water mark is a separate, pending cell": stale.
  - (ii) L1067-1068 "The groups sum to the committed ELF total to the byte on every link": **false on 16 of 22 links** (F4), and the corresponding test fails (F5).
  - (iii) The ESP32 rows' sizes come from the board log, which the paragraph does not say.
  - (iv) L1074-1075 "A test in the suite re-derives every non-pending flash and static-RAM cell": **false at HEAD** (F5).
- (d)
  - (i) `...and the on-device stack high-water mark is measured on the board and reported separately (Table~\ref{tab:latency}).`
  - (ii) `[NOW]` `When the maps were taken (2026-10-10 for the mcugrad images, 2026-09-26 for TFLM and onnx2c) the groups summed to each ELF total to the byte; the size files have since been refreshed from the images flashed on the boards, so Table~\ref{tab:linkmap} describes those earlier links: their platform groups lack the harness-v2 code, and on the ESP32-S3 their code predates the \texttt{-O3}, assertions-off rebuild.` `[IF-SIZES-RERUN]` Keep the original sentence.
  - (iii) Add: `The ESP32 rows have no committed \texttt{size -A} capture: their flash and static RAM are what the image reports over UART (the \texttt{esp\_image} length and the linker-symbol RAM), which on the ESP32-S3 equal \texttt{size -A} up to the image header and padding.\src{results/notes/esp32s3\_build.md}`
  - (iv) `[NOW]` DELETE the sentence. Once action A3 lands, it becomes `A test in the suite re-derives every RP2040 and ESP32-S3 flash and static-RAM cell of \texttt{results/device.csv} from the committed size files.`
- (e) C-L246-251 carries the same false "groups summing to the ELF total".

### 25. L1084-1085: benchmark harness
- (b) "...stack painting (RP2040) or the FreeRTOS API (ESP32-S3)"
- (d) Minor: `(ESP32-S3 and ESP32)`.

### 26. L1089-1108: "Harness v2 and the device protocol"
- (c)
  - (i) "(tag \texttt{fin-m2})": the tag does not exist (F3).
  - (ii) "TFLM's arena is right-sized on the device by a two-pass run, of which only the second capture is evidence": **false** (F1). It **contradicts L1687**, which calls it pending.
  - (iii) "\texttt{make measure} is the only path into \texttt{results/device.csv}": **false** (F2).
  - (iv) "...recorded in a sidecar that also holds the git SHA ... reported as footnotes": no sidecar exists, and the paper has no such footnotes.
  - (v) L1105-1108 "No board was available for this paper, so every latency ... cell is \todo{MEASURE}": **false**. It prints a literal "[MEASURE]".
- (d) `[NOW]` Replace the whole paragraph:
  ```latex
  \emph{Harness v2 and the device protocol.} The firmware contract (harness v2) was merged on
  2026-10-10, before any capture, and every committed log reports \texttt{harness\_version=2}. Each
  board reads a hardware timer; the warm-up image is excluded; the timed region runs from the
  flash-resident input to the logits for both runtimes, so TFLM's input copy is inside it. An FNV-1a
  hash over every output byte of every pass, computed outside the timer, is printed, so identity of
  outputs is checked on the device against the other runtimes and the host build
  (\texttt{results/logs/host/}). The stack is painted before the warm-up and read right after the
  loop, and a marker GPIO rises and falls just outside the timed bracket so that an energy instrument
  can integrate over inferences. All runtimes compile the same \texttt{testset.c} and board hook file;
  RP2040 images are \texttt{-O3 -DNDEBUG}, and every ESP32-S3 and ESP32 image, including the TFLM
  component, which forces \texttt{-O3} itself, is \texttt{-O3} with assertions off, so mcugrad and
  onnx2c were raised to the baseline's level rather than TFLM lowered. The committed captures were
  taken with \texttt{bench/device\_run\_rp2040.py} and \texttt{bench/device\_run\_esp32s3.py}, which
  build, flash, reset and capture each image, then reset and capture it once more to check
  boot-to-boot repeatability; \texttt{bench/collect\_static.py} merges the first capture and the size
  files into \texttt{results/device.csv}, and no value is typed. These runners do not apply
  \texttt{make measure}'s validity gate, write no provenance sidecar (the ESP-IDF images print their
  git revision at boot) and do not run its two-pass right-sizing of TFLM's arena, so every TFLM
  image ran with its shipped capacity. Every capture matches the host build in correct count and
  output hash, and the boards measure their clocks at \DevRpMcugradMnistCnnClockMeasuredMhz\ and
  \DevEspMcugradMnistCnnClockMeasuredMhz\,MHz; the exception is onnx2c's float build of
  \texttt{cifar\_mobilenet} on the RP2040, whose output differs from its host build's
  (Section~\ref{sec:devlat}).
  ```
  - The ESP boot banners read `...-dirty` (F3). Say so if the provenance is to be complete, or re-capture from a clean tree.
  - `[IF-TIGHT-ARENA-RUN]`, with captures redone through `make measure`: restore the original sentences about `make measure`, the gate, the sidecar and the two-pass run, and drop the "These runners ..." sentence.
- (e) Adapt only C-L262-272 (timer, hash, stack, marker) and C-L274-277 (flags). **Do not copy** C-L257-260, C-L262 "(tag fin-m2)", C-L278-280 or C-L282-287: they carry defects (i)-(iv).

### 27. L1110-1120: baselines
- (b) "so that a later latency comparison can separate ... A 32-bit target's per-tensor metadata is smaller than the host's, so the tightened figure must be confirmed by the board before it is used as a result."
- (c) "later" is stale. The boards have now reported TFLM's arena use, smaller than the host-measured value (device.csv), but no image was rebuilt with it (F1).
- (d) Replace from "reference kernels on both boards" (L1114-1115) to the end of the paragraph:
  ```latex
  reference kernels on both boards, so that the latency comparison can separate interpreter overhead
  from kernel quality. The TFLM arena is a compile-time capacity; the firmware ships it as
  $4 \times$ the mcugrad planner peak plus 16\,KiB, because TFLM's requirement is only known after
  \texttt{AllocateTensors()}.\src{results/MILESTONE\_8.md} On the boards TFLM reports using
  \DevRpTflmMnistCnnArenaKb\ and \DevRpTflmCifarMobilenetArenaKb\,KB of it on the RP2040 and
  \DevEspTflmMnistCnnArenaKb\ and \DevEspTflmCifarMobilenetArenaKb\,KB on the ESP32-S3, less than the
  host-measured requirement, as a 32-bit target's smaller per-tensor metadata predicts. Every TFLM
  image measured here still carries the shipped capacity, and so does its static RAM; for
  \texttt{mnist\_cnn} we also report a build tightened to the host-measured requirement of
  \HostTflmArenaMnistCnn\ bytes.
  ```
  `[IF-TIGHT-ARENA-RUN]` Replace the second-to-last sentence with `Each TFLM image was then rebuilt with the arena its first capture reported, and only the second capture is evidence.`
- (e) C-L296-298.

### 28. L1186 and L1203-1206: training
- (b) "The single-seed \texttt{cifar\_mobilenet} reaches..." and "...so this selection does not inflate the reported numbers."
- (c) "single-seed" contradicts "\SeedsCifarOneZeroSgdN\ seeds give" in the same sentence. The last clause is N7, which the conference fixed.
- (d) `The deployed seed-0 \texttt{cifar\_mobilenet} reaches...` and `...differ by at most \TrainBestFinalMaxGap\,pp, which bounds the effect of epoch selection; recipes were not tuned on a held-out split.`
- (e) C-L364-365 and C-L371-373.

### 29. L1316-1321: host bit-exactness (optional)
- (d) Append: `On the boards every mcugrad capture reports the output hash of this host build (Section~\ref{sec:devlat}).`

### 30. L1341-1347: fuzzing results
- (c) The committed campaign (`results/fuzz_codegen.csv`, file time 2026-10-03 18:54) predates the kernel rewrite `5f51cf3` (22:31). The paper does not say so (N2).
- (d)
  - `[NOW]` After L1345 add: `The campaign predates the kernel rewrite of 2026-10-03 described in Section~\ref{sec:emit}; the shipped models were re-checked on the rewritten kernels (Table~\ref{tab:bitexact}).`
  - `[IF-FUZZ-RERUN]` Use instead: `The campaign was re-run on the current kernels.`

### 31. L1356-1358: fuzzer blind spot
- (c) Missing fact: the fuzzer compiles for the host, so it never builds the ARMv6-M SRDHM.
- (d) After "...would not show; the fp32 check is the only guard against that." add:
  ```latex
  Because it compiles for the host, the fuzzer never builds the 32-bit-only SRDHM that ARMv6-M uses;
  that path is checked on the host against an exact big-integer reference over random operands and
  every pair of 16-bit limb boundaries (\texttt{tests/test\_int8\_kernels.py}), and end to end by the
  ARMv6-M emulation and the RP2040 captures.
  ```
- (e) C-L396-400 (absent there too).

### 32. L1361-1366: `tab:device` caption
- (c) The table now has ESP32 rows sized from the board log. TFLM's Arena is the board-reported arena used, while its RAM includes the capacity. ESP32 onnx2c cifar prints "---".
- (d)
  ```latex
  \centering\caption{Flash excluding the embedded test set (so still including SDK, C library and
  harness), static RAM (\ttc{.data + .bss}, including the arena) and arena, in KB, from the linked
  ELFs (\ttc{esp32} rows: from the board log). \ttc{tflm} links CMSIS-NN (RP2040) or ESP-NN
  (ESP32-S3, ESP32); \ttc{tflm\_ref} links TFLM's reference kernels. TFLM's Arena is what its
  interpreter reported using on the board, while its RAM includes the shipped capacity; onnx2c's
  Arena is the sum of its static tensor unions. ---: the image does not link (onnx2c's
  \ttc{cifar\_mobilenet} on the ESP32).}
  ```
- (e) C-L404-408 is **now false** ("its Arena cell is ---"). Do not adapt it.

### 33. L1371-1375: `tab:linkmap` caption
- (b) "The groups sum to each ELF total."
- (c) False (F4, F5).
- (d) `[NOW]` `The groups summed to each ELF total when the maps were taken (Section~\ref{sec:setup}); the ESP32 images were not attributed.` `[IF-SIZES-RERUN]` `The groups sum to each ELF total; the ESP32 images were not attributed.`
- (e) C-L413-416 (same false claim).

### 34. L1379-1384: `tab:devmem` caption
- (b) "stack high-water mark (pending a board)"
- (c) Stale. The Arena semantics for TFLM are unexplained, and the non-linking row prints literal `PENDING DEVICE`.
- (d)
  ```latex
  \centering\caption{Full static footprint of every image, in KB: arena (for TFLM, what its
  interpreter reported using on the board), static RAM (for TFLM, with its shipped arena capacity),
  whole-boot stack high-water mark measured on the board and total flash including the embedded test
  set (\TestsetFlashRpMnistCnn\,KB for the 1000 MNIST images, \TestsetFlashRpCifarMobilenet\,KB for
  the 400 CIFAR-10 images; the \ttc{randinit} build carries 200). \ttc{esp32} rows take static RAM
  and flash from the board log; onnx2c's \ttc{cifar\_mobilenet} does not link on the ESP32 (PENDING
  DEVICE).}
  ```
- (e) n/a (the conference does not include this table).

### 35. L1388-1394: `fig:memory`
- (b) caption "Static RAM and arena per runtime and model from the linked ELFs"
- (c) `make_figures.fig_memory` (regenerated 2026-10-14) now covers three boards and has a flash panel, and its TFLM arena bars show the board-reported use. It is drawn 7.0 in wide (`W2`), so at `\columnwidth` it shrinks to under half and the labels become unreadable.
- (d) Use `figure*` with `\figfile{memory.pdf}{\textwidth}`. Caption: `Arena, static RAM and flash image per board, runtime and model (\texttt{results/device.csv}). TFLM's arena is what its interpreter reported using on the board; its static RAM includes the shipped arena capacity. \texttt{esp32} rows take RAM and flash from the board log.`

### 36. L1396-1419: footprint text
- (c)
  - (i) L1396 "All images in Tables~\ref{tab:device} and~\ref{tab:devmem} link": **false**. onnx2c's cifar_mobilenet does not link on the ESP32 (`device.csv`; `results/hardware_report.tex`).
  - (ii) L1411-1416 do not use the board-reported arena.
  - (iii) L1416-1419 quote the ESP32-S3 linker map without saying it predates the -O3 rebuild (F4). Against onnx2c the two tie (N10a).
- (d)
  - (i) `Every image in Tables~\ref{tab:device} and~\ref{tab:devmem} links except onnx2c's \texttt{cifar\_mobilenet} on the ESP32, whose static RAM exceeds the chip's DRAM, and Table~\ref{tab:linkmap} splits the flash of the RP2040 and ESP32-S3 images by the linker map.`
  - (ii) After "...host-measured \HostTflmArenaMnistCnn\,B arena." add `; on the board TFLM reports using \DevRpTflmMnistCnnArenaKb\,KB, so the tightened figure is an upper bound.`
  - (iii) `[NOW]` `The ESP32-S3 rows, whose maps predate the \texttt{-O3} rebuild, show the same ordering against TFLM (\LinkmapEspMcugradMnistCnnModelRuntimeKb\ against \LinkmapEspTflmMnistCnnModelRuntimeKb\,KB of model plus runtime for \texttt{mnist\_cnn}; against onnx2c the two tie at \LinkmapEspOnnxTwocMnistCnnModelRuntimeKb\,KB) above ...` `[IF-SIZES-RERUN]` Drop the relative clause.
- (e) C-L419-435. C-L434-435 contains a **broken `\ref`** (section 3, C1).

### 37. L1427-1428: "The code-generator baseline is closer in flash..."
- (c) No change needed. The on-device onnx2c findings belong in item 45.

### 38. L1446-1480: ablations
- (c)
  - (i) L1476-1477 "the arena and, under emulation, the instruction count ... are [the reasons to fuse]": fusion latency is now measured.
  - (ii) L1475-1476 "were cross-built for both boards": they now ran on three.
  - (iii) M7, open: "Accuracy drops by ... from the extra rounding" is causal on one or two images.
  - (iv) `tab:ablations` now has ESP32 rows sized from the board log.
- (d)
  - (i) `Neither the accuracy nor the flash delta is a reason to fuse on its own; the arena and the latency are: fusion lowers the RP2040 latency from \DevRpMcugradMnistCnnNofuseMsMedian\ to \DevRpMcugradMnistCnnMsMedian\,ms and from \DevRpMcugradCifarMobilenetNofuseMsMedian\ to \DevRpMcugradCifarMobilenetMsMedian\,ms, and the ESP32-S3 latency from \DevEspMcugradMnistCnnNofuseMsMedian\ to \DevEspMcugradMnistCnnMsMedian\,ms and from \DevEspMcugradCifarMobilenetNofuseMsMedian\ to \DevEspMcugradCifarMobilenetMsMedian\,ms (Section~\ref{sec:devlat}), in the direction of the emulated instruction counts (Section~\ref{sec:emu}).`
  - (ii) `...remain bit-exact against the simulator (Table~\ref{tab:bitexact}) and ran on all three boards with the output hash of their host build (\DevRpMcugradMnistCnnNofuseOutHash\ and \DevRpMcugradCifarMobilenetNofuseOutHash).`
  - (iii) `Accuracy differs by \CodegenMnistCnnNofuseAccDrop\ and \CodegenCifarMobilenetNofuseAccDrop\,pp on the same \CodegenMnistCnnN\ images (...), in the direction the extra rounding predicts but below what this $n$ resolves;`
  - (iv) Caption: append `\ttc{esp32} rows: flash from the board log.`
- (e) C-L459-468, C-L523-525.

### 39. L1483-1484 and L1491-1494: emulation introduction
- (b) "With no board available for this paper, we ran the cross-compiled images under QEMU" and "the model, benchmark loop and test set are the same sources and flags as the RP2040 firmware (\texttt{-mcpu=cortex-m0plus -mthumb -O3})"
- (c) The first is **false**. The second is subtly stale: the emulated images predate harness v2 (F7).
- (d)
  - `Before the boards were measured we ran the cross-compiled images under QEMU (\texttt{results/notes/emulation.md}); the runs are kept because they extend bit-exactness to both instruction sets image by image and give an exact work count to set against the measured latency.`
  - `...the model, test set and compiler flags are those of the RP2040 firmware (\texttt{-mcpu=cortex-m0plus -mthumb -O3 -DNDEBUG}); the benchmark loop is the one before harness v2, so TFLM's input copy is outside its count, ...`
- (e) C-L471 has the same false sentence.

### 40. L1503-1505: emulation correctness
- (b) "The wide-integer requantization path, including the libgcc helpers it needs on the Cortex-M0, is therefore exact on both targets"
- (c) Stale (F6).
- (d) `The requantization path, including its 32-bit-only SRDHM on ARMv6-M, is therefore exact on both instruction sets, and the host bit-exactness chain extends to them; the board captures (Section~\ref{sec:devlat}) extend it to the \texttt{-O3} images on silicon.`
- (e) C-L477-479 (same stale sentence).

### 41. L1535: mixed-ISA ratio range
- (b) "; \EmuRatioMin--\EmuRatioMax$\times$ over both ISAs"
- (c) Contradicts L1554-1555 "Counts are not comparable across ISAs" (S9).
- (d) DELETE the clause.
- (e) C-L489 (same).

### 42. L1536-1541: the false Xtensa re-run sentence
- (b) "% ORCHESTRATOR: confirm after make emu (2026-10-10)" ... "The ESP32-S3 images were rebuilt with the flags of the device protocol (Section~\ref{sec:setup}) and the counts re-run, and every Xtensa figure here comes from that run."
- (c) **False (F7).** `results/emulated.csv` and `results/logs/emu/xtensa_*` are unchanged since 2026-10-03 and 2026-09-24. The flag change is 2026-10-10. DECISIONS 2026-10-10 item 1 and PLAN M2b planned the re-run; it never landed. The board data also undercut the DCHECK hypothesis: with symmetric flags the S3 ratio is larger, not smaller (item 44).
- (d) `[NOW]` Replace from the comment line through "comes from that run." (keep "Turning fusion off ..." after it):
  ```latex
  The Xtensa counts predate the like-for-like flags of the device protocol: they were taken on
  2026-09-24 (TFLM) and 2026-10-03 (mcugrad), when the ESP-IDF application compiled the generated C
  at the IDF default \texttt{-O2} with assertions enabled while the TFLM component forced
  \texttt{-O3} on itself, also with assertions enabled; the ARMv6-M images of both runtimes are
  \texttt{-O3 -DNDEBUG}. The Xtensa ratios therefore compare builds at different optimization levels,
  and we draw no conclusion from them beyond their direction; on the ESP32-S3 board, where every
  image is \texttt{-O3} with assertions off, the reference-kernel latency ratio is larger still
  (below).
  ```
  `[IF-EMU-RERUN]`:
  ```latex
  The first Xtensa runs compiled the generated C at the IDF default \texttt{-O2} with assertions
  enabled while the TFLM component forced \texttt{-O3}; the ESP32-S3 images were rebuilt with the
  flags of the device protocol (Section~\ref{sec:setup}), \texttt{-O3} with assertions off for both
  runtimes, and the counts re-run on <date>; every Xtensa figure here comes from that run.
  ```
  In both variants delete the `% ORCHESTRATOR` comment and the DCHECK hypothesis sentence.
- (e) C-L490-495 has the **identical false sentence**. Fix both.

### 43. L1546-1548: spread of the counts
- (b) "...and from the early exits of the libgcc wide-integer helpers."
- (c) Stale for mcugrad (F6): it calls no such helper on either ISA.
- (d) `The spread between the minimum and maximum per-image count within a run is real data dependence, from saturation, rounding and ReLU branches.`

### 44. L1550-1560: "What the counts are not", plus a new paragraph
- (b) "...it links libgcc instead of pico-sdk's hardware-divider and ROM wrappers, so mcugrad's wide-integer requantization and every division count their software instructions."
- (c) Stale (F6): mcugrad's requantization calls no helper. TFLM-ref still references `__aeabi_lmul` (`firmware/tflm/rp2040/build-mnist_cnn-ref/*.map`).
- (d) Replacement for that sentence: `The Cortex-M0 model is also not an RP2040: it links libgcc instead of pico-sdk's hardware-divider, 64-bit and ROM wrappers, so divisions and TFLM's 64-bit multiplies count libgcc's software instructions; mcugrad's requantization calls no helper on ARMv6-M.`
- **New paragraph** after L1560, macros only:
  ```latex
  \emph{Counts against the boards.} On the RP2040, whose images share compiler, flags and kernels
  with the ARMv6-M runs, TFLM with reference kernels takes \DevLatRatioRpTflmRefMnistCnn$\times$
  and \DevLatRatioRpTflmRefCifarMobilenet$\times$ mcugrad's latency (Section~\ref{sec:devlat})
  where it retires \EmuArmRatioMnistCnn$\times$ and \EmuArmRatioCifarMobilenet$\times$ its
  instructions: the ordering and the rough size of the gap carry over to silicon, and the measured
  gap is somewhat wider, as a higher cycles-per-instruction factor on TFLM's side would make it. On
  the ESP32-S3 the measured ratios, \DevLatRatioEspTflmRefMnistCnn$\times$ and
  \DevLatRatioEspTflmRefCifarMobilenet$\times$, also exceed the emulated \EmuXtRatioMnistCnn$\times$
  and \EmuXtRatioCifarMobilenet$\times$, although only the board images share flags; the larger
  Xtensa gap is therefore not an artefact of the flag asymmetry of the emulated builds. Neither
  comparison turns counts into latency.
  ```
  - `[IF-EMU-RERUN]` Delete ", although only the board images share flags".
  - Optional, **[NEEDS MACRO]** (M1): `On the older ESP32 the reference-kernel ratio is close to the RP2040's (Table~\ref{tab:latency}), so the ESP32-S3 figure is the outlier (Section~\ref{sec:devlat}).`

### 45. L1562-1580: on-device section
- (b) caption "This table awaits a board: its cells are generated and will fill from ..." and text "Table~\ref{tab:latency} is the table the harness will fill. Every cell is pending: no board was attached ..."
- (c) **False throughout.** The first sentence also contradicts the same paragraph's `\DevClaimLegsHolds`/`\DevClaimLegsPending`. The host wall-clock reason (TFLM's input copy outside the timer) is stale: `firmware/tflm/build_host.sh` compiles the same `common/tflm_main.cc`, whose copy is inside the timer since harness v2. `fig:speedup` is missing.
- (d) Replace L1562-1580 with:
  ```latex
  \subsection{On-device latency and the device claim}\label{sec:devlat}
  \begin{figure*}[t]
  \centering
  \figfile{latency.pdf}{\textwidth}
  \caption{On-device speedup of mcugrad: each runtime's median latency divided by mcugrad's on the
  same board and model (log scale; above the dashed line mcugrad is faster), one panel per board:
  RP2040, original ESP32 (outside the pre-registered claim) and ESP32-S3. n/a: onnx2c's CIFAR-10
  image does not link on the ESP32 (static RAM exceeds DRAM). Generated from
  \texttt{results/device.csv}.}
  \label{fig:speedup}
  \end{figure*}

  \begin{table*}[t]
  \centering\caption{On-device median latency (median of five run-medians over the embedded test
  set, one untimed warm-up excluded), on-device accuracy and whole-boot stack high-water mark per
  board, runtime and model, from \ttc{results/device.csv}; nothing is estimated or taken from
  emulation. \ttc{esp32}: an original ESP32 (WROVER, Xtensa LX6), measured outside the
  pre-registered claim; onnx2c's \ttc{cifar\_mobilenet} does not link there, hence its empty cells.
  Stack is not comparable across boards (Section~\ref{sec:limitations}).}
  \label{tab:latency}
  \fittablewide{\input{../tables/device_latency}}
  \end{table*}

  Table~\ref{tab:latency} gives the on-device medians and Fig.~\ref{fig:speedup} the speedups;
  \DevRowsMeasured\ of the \DevRowsTotal\ rows of \texttt{results/device.csv} are measured, the
  remaining one being the onnx2c image that does not link on the ESP32. On the RP2040 the generated
  C runs \texttt{mnist\_cnn} in \DevRpMcugradMnistCnnMsMedian\,ms and \texttt{cifar\_mobilenet} in
  \DevRpMcugradCifarMobilenetMsMedian\,ms. TFLM takes \DevLatRatioRpTflmMnistCnn$\times$ and
  \DevLatRatioRpTflmCifarMobilenet$\times$ as long with CMSIS-NN kernels and
  \DevLatRatioRpTflmRefMnistCnn$\times$ and \DevLatRatioRpTflmRefCifarMobilenet$\times$ with
  reference kernels, and onnx2c, whose QDQ graph runs in soft float on the M0+,
  \DevLatRatioRpOnnxTwocMnistCnn$\times$ and \DevLatRatioRpOnnxTwocCifarMobilenet$\times$. The
  reference-kernel builds separate the two shares the introduction named: \texttt{tflm\_ref}
  against mcugrad, both scalar C, is the interpreter and kernel-structure share, and \texttt{tflm}
  against \texttt{tflm\_ref} the kernel library's; on this core without SIMD, CMSIS-NN recovers most
  of the first gap but not all of it.

  On the ESP32-S3 the generated C runs in \DevEspMcugradMnistCnnMsMedian\ and
  \DevEspMcugradCifarMobilenetMsMedian\,ms, and TFLM's reference kernels take
  \DevLatRatioEspTflmRefMnistCnn$\times$ and \DevLatRatioEspTflmRefCifarMobilenet$\times$ as long,
  but TFLM with ESP-NN's LX7 SIMD kernels takes only \DevLatRatioEspTflmMnistCnn$\times$ and
  \DevLatRatioEspTflmCifarMobilenet$\times$ (\DevEspTflmMnistCnnMsMedian\ and
  \DevEspTflmCifarMobilenetMsMedian\,ms): the vendor kernels beat scalar C on this core, as the
  protocol anticipated. onnx2c's float build, on the LX7's single-precision FPU, takes
  \DevLatRatioEspOnnxTwocMnistCnn$\times$ and \DevLatRatioEspOnnxTwocCifarMobilenet$\times$, so it
  too is faster than mcugrad on \texttt{cifar\_mobilenet}. One baseline figure is not understood:
  TFLM's reference build needs \DevEspTflmRefMnistCnnMsMedian\,ms for \texttt{mnist\_cnn} on the
  ESP32-S3, about twice what the same build needs on the older ESP32 at the same clock
  (Table~\ref{tab:latency}), while mcugrad and the ESP-NN build are faster on the S3; its cycle
  count is the same at 80, 160 and 240\,MHz, so flash wait states do not explain it. We therefore do
  not read the ESP32-S3 reference-kernel ratio as interpreter overhead alone. Fusion lowers the
  generated C's latency from \DevRpMcugradMnistCnnNofuseMsMedian\ to
  \DevRpMcugradMnistCnnMsMedian\,ms and from \DevRpMcugradCifarMobilenetNofuseMsMedian\ to
  \DevRpMcugradCifarMobilenetMsMedian\,ms on the RP2040, and from
  \DevEspMcugradMnistCnnNofuseMsMedian\ to \DevEspMcugradMnistCnnMsMedian\,ms and from
  \DevEspMcugradCifarMobilenetNofuseMsMedian\ to \DevEspMcugradCifarMobilenetMsMedian\,ms on the
  ESP32-S3.

  Peak RAM (static RAM plus stack high-water) is \DevPeakRamRpMcugradMnistCnn\ and
  \DevPeakRamRpMcugradCifarMobilenet\,KB on the RP2040 against \DevPeakRamRpTflmMnistCnn\ and
  \DevPeakRamRpTflmCifarMobilenet\,KB for TFLM, and \DevPeakRamEspMcugradMnistCnn\ and
  \DevPeakRamEspMcugradCifarMobilenet\,KB on the ESP32-S3 against \DevPeakRamEspTflmMnistCnn\ and
  \DevPeakRamEspTflmCifarMobilenet\,KB. TFLM's figures carry its shipped arena capacity, of which
  its interpreter reports using \DevRpTflmMnistCnnArenaKb\ and \DevRpTflmCifarMobilenetArenaKb\,KB
  (Table~\ref{tab:device}); the claim specifies the right-sized arena, and the two-pass rebuild that
  would measure it was not run, so the R verdicts below rest on the shipped capacity.

  Every fused mcugrad, \texttt{tflm} and \texttt{tflm\_ref} capture of a model on a board reports the
  same output hash (\DevRpMcugradMnistCnnOutHash\ for \texttt{mnist\_cnn},
  \DevRpMcugradCifarMobilenetOutHash\ for \texttt{cifar\_mobilenet}), equal to the host build's, on
  all three boards, and on the ESP32-S3 a per-image dump confirms identical logits on every image
  (\texttt{results/logs/device/dump/}). Leg A therefore holds bit-exactly, not only in accuracy
  (\DevRpMcugradMnistCnnAcc\ and \DevRpMcugradCifarMobilenetAcc\%), and the CMSIS-NN and ESP-NN
  builds agree with the reference kernels as well. onnx2c's float build does not reproduce itself
  across targets: its \texttt{cifar\_mobilenet} hash on the RP2040, \DevRpOnnxTwocCifarMobilenetOutHash,
  differs from the ESP32-S3's, \DevEspOnnxTwocCifarMobilenetOutHash, and so does one prediction
  (\DevRpOnnxTwocCifarMobilenetCorrect\ against \DevEspOnnxTwocCifarMobilenetCorrect\ correct), the
  hazard of Section~\ref{sec:scale} with a larger cause.

  Leg F is decided from the linker maps and reads \DevClaimRpMnistCnnF, \DevClaimRpCifarMobilenetF,
  \DevClaimEspMnistCnnF\ and \DevClaimEspCifarMobilenetF\ in the four cells; the model-plus-runtime
  flash behind it (KB; mcugrad against TFLM with vendor and with reference kernels) is, on the
  RP2040, \LinkmapRpMcugradMnistCnnModelRuntimeKb\ against \LinkmapRpTflmMnistCnnModelRuntimeKb\ and
  \LinkmapRpTflmRefMnistCnnModelRuntimeKb\ for \texttt{mnist\_cnn} and
  \LinkmapRpMcugradCifarMobilenetModelRuntimeKb\ against \LinkmapRpTflmCifarMobilenetModelRuntimeKb\
  and \LinkmapRpTflmRefCifarMobilenetModelRuntimeKb\ for \texttt{cifar\_mobilenet}, and on the
  ESP32-S3 \LinkmapEspMcugradMnistCnnModelRuntimeKb\ against \LinkmapEspTflmMnistCnnModelRuntimeKb\
  and \LinkmapEspTflmRefMnistCnnModelRuntimeKb\ and \LinkmapEspMcugradCifarMobilenetModelRuntimeKb\
  against \LinkmapEspTflmCifarMobilenetModelRuntimeKb\ and
  \LinkmapEspTflmRefCifarMobilenetModelRuntimeKb. Of the sixteen leg verdicts \DevClaimLegsHolds\
  hold, \DevClaimLegsRefuted\ are refuted, \DevClaimLegsInconclusive\ are inconclusive and
  \DevClaimLegsPending\ are pending, so the claim as a whole reads \DevClaimOverall. The host
  wall-clock figures the harness also produces are not reported, because a loaded laptop is not an
  MCU.
  ```
  - The "about twice" sentence is qualitative and derived (F10). To quote numbers, use **[NEEDS MACRO]** M1 for the ESP32 value.
  - "80, 160 and 240\,MHz" are clock settings, not measurements.
  - `[IF-TIGHT-ARENA-RUN]` Replace the peak-RAM caveat with `TFLM's figures are with its arena right-sized to what its interpreter reported using (Section~\ref{sec:setup}).` The `\DevPeakRam*` macros then move by themselves.
- (e) C-L504-550 (latency, hash, F legs, verdict counts) and C-L505-511 (figure). Do not copy C-L526-527's unqualified peak RAM.

### 46. L1594-1604: discussion, "Interpreter versus code generation"
- (b) "The emulated instruction counts are consistent with the flash picture and with fusion mattering, but they are counts and not cycles, and the direction of the Xtensa ratio is recorded without an explanation."
- (c) Stale: the latency is now measured. It also contradicts L1540, which claimed a re-run.
- (d) Replace that sentence:
  ```latex
  The boards add latency to that picture. On the Cortex-M0+, which has no SIMD for a vendor library
  to exploit, the generated scalar C is faster than TFLM even with CMSIS-NN
  (\DevLatRatioRpTflmMnistCnn$\times$ and \DevLatRatioRpTflmCifarMobilenet$\times$ its latency).
  On the ESP32-S3 the order flips: ESP-NN's SIMD kernels make TFLM faster than the scalar C
  (\DevLatRatioEspTflmMnistCnn$\times$ and \DevLatRatioEspTflmCifarMobilenet$\times$ its latency),
  and onnx2c's float build, on the LX7's FPU, is faster on \texttt{cifar\_mobilenet} too
  (\DevLatRatioEspOnnxTwocCifarMobilenet$\times$). Less interpretation does not close the gap to
  vendor-grade kernels on a core with SIMD; a code generator there needs such kernels itself. The
  emulated instruction counts agree in direction with the measured reference-kernel ratios on both
  instruction sets (Section~\ref{sec:emu}).
  ```
- (e) C-L553-555 (shorter).

### 47. L1617-1623: discussion, "Where the results are weakest"
- (b) "...and every cell that would show a speed-up on hardware is empty. ... which is measured over 26 graphs"
- (c) The first part is **false**. "26" is a **typed number** with no `\src`, equal to `\ScaleRndAllModels` today and wrong after `[IF-SCALE-RERUN]`.
- (d)
  ```latex
  \emph{Where the results are weakest.} The architectures are three small CNNs on two ten-class
  datasets; the seed spread on the deployed MNIST recipe is larger than every quantization effect
  measured; the planner comparison is uninformative because every strategy meets the bound; and
  the device results come from one board of each kind, with scalar kernels that lose to ESP-NN on
  the ESP32-S3, a reference-kernel TFLM figure on that chip we cannot explain, and a peak-RAM leg
  taken against TFLM's shipped arena. The paper's defensible claims are the ones about agreement
  (bit-exactness at each stage, on the host, under emulation and by output hash on three boards),
  about footprint and latency against TFLM's reference kernels and, on the Cortex-M0+, against
  CMSIS-NN, and about the scale-precision mechanism, which is measured over \ScaleRndAllModels\
  graphs and explained to the individual rounding boundary.
  ```
  `[IF-TIGHT-ARENA-RUN]` Drop ", and a peak-RAM leg taken against TFLM's shipped arena".

### 48. L1627-1635: limitations, "No board."
- (b) "No board. Every latency, on-device accuracy, stack and clock cell awaits a board; ... The procedure for whoever holds the boards is in \texttt{HARDWARE\_TODO.md}. Energy per inference ... (\EnergyRpMcugradMnistCnnUj\,$\mu$J for \texttt{mnist\_cnn} on the RP2040)"
- (c) **False.** The `\Energy` macro prints "[MEASURE]". `HARDWARE_TODO.md` itself is stale (F2).
- (d)
  ```latex
  \emph{One board of each kind.} Device results come from one Raspberry Pi Pico WH, one ESP32-S3
  board and one ESP32 module; chip-to-chip spread was not measured. On the RP2040, build
  configuration rather than chip-to-chip variation is reported to dominate
  latency~\cite{chhetri2026rp2040}, and the only published int8 reference point for TFLM there is a
  vendor figure for 96$\times$96 person detection on both cores with CMSIS-NN~\cite{rpi2024tflm},
  which we do not compare against; every board here runs single-core. Energy per inference needs a
  bench instrument and is not measured, although the harness drives a marker GPIO for one
  (\texttt{docs/ENERGY\_PROCEDURE.md}); no energy claim is made.
  ```
- (e) C-L553-556 and C-L585-587.

### 49. L1637-1647: measurement caveats of the device protocol
- (c) Missing: TFLM's RAM is measured against the shipped arena, and the ESP32 sizes come from the board log.
- (d) Append:
  ```latex
  TFLM's static and peak RAM are with its shipped arena capacity; the two-pass right-sizing the
  protocol specifies was not run. The ESP32 rows take flash and static RAM from the board log rather
  than from \texttt{size -A}.
  ```
  `[IF-TIGHT-ARENA-RUN]` Drop the first sentence.
- (e) C-L558-568.

### 50. L1649-1655: limitations, kernels
- (b) "prior work suggests that ESP-NN is far faster than scalar C: its README reports about 43$\times$ ..." and "The \texttt{\_\_aeabi\_idiv} call in the convolution's output-channel loop is a real, if small, cost ... it has not been changed because it would alter the measured binaries."
- (c) The first is now measured. The second is **wrong since `5f51cf3`** (F6): the division sits at depthwise entry, a few calls per inference, and the measured binaries already contain the rewrite.
- (d)
  ```latex
  \emph{Kernels.} mcugrad's kernels are scalar C with no SIMD. On the ESP32-S3, TFLM with ESP-NN's
  LX7 SIMD kernels takes \DevLatRatioEspTflmMnistCnn$\times$ and
  \DevLatRatioEspTflmCifarMobilenet$\times$ the generated C's latency, so the vendor kernels beat it
  there, in line with the vendor's own figure of about 43$\times$ over the portable path on a
  visual-wake-words model~\cite{espnn}; vendor kernels are reported, not claimed. The
  reference-kernel TFLM builds separate interpreter overhead from kernel quality
  (Section~\ref{sec:devlat}). On the Cortex-M0+ the only library call left in the generated C is
  the integer division at the entry of each depthwise convolution, a few calls per inference.
  ```
- (e) C-L554-555 and C-L566-568.

### 51. L1667-1673: limitations, definition of bit-exactness
- (b) "with TFLM's reference kernels as the only external integer oracle ... The scale-precision study covers three architectures"
- (c) Vendor kernels now agree on the boards (F8, `\DevTflmOptOutputDiffers*` = no). "Three architectures" counts the untrained controls (N1).
- (d)
  - `...with TFLM as the only external integer oracle: its reference kernels on the host, under QEMU and on the boards, and its CMSIS-NN and ESP-NN builds on the boards, which report the same output hash (Section~\ref{sec:devlat}), on two trained models and the operators they contain;`
  - `[NOW]` `The scale-precision study covers two trained architectures (three with the untrained controls), one calibration method and one requantization scheme.`
  - `[IF-SCALE-RERUN]` Keep "three architectures".
- (e) C-L578-582 ("three architectures" is the same issue).

### 52. L1681-1691: limitations, measurement
- (b) "...and the groups sum to each ELF total to the byte ... The TFLM tightened-arena figure is host-measured until the two-pass on-device run replaces it. The static footprints were re-captured on 2026-10-10 ... the harness freeze rebuilds every image once more, so the footprint macros move with it."
- (c) False or stale (F4, F1).
- (d) `[NOW]`:
  ```latex
  \emph{Measurement.} Flash is attributed from the linker map of every RP2040 and ESP32-S3 link, but
  \texttt{ld} merges string pools across objects, so the map cannot say which object a merged byte
  belongs to. No model constant is a merged string, so the model group is exact; TFLM's runtime group
  is a lower bound wherever its pool is charged to the platform. The split of a generated
  \texttt{model.c} into model and runtime follows section kind (code to runtime, everything else to
  model). Static RAM excludes stack and heap by construction. The static footprints come from three
  generations of images: the mcugrad images on every board and every ESP32-S3 image are the ones
  flashed for the latency runs; the RP2040 TFLM and onnx2c size files and every linker map predate
  the harness-v2 rebuild (and, on the ESP32-S3, the \texttt{-O3}, assertions-off rebuild), which
  changed the harness code linked into every image and, on the ESP32-S3, the compiled code, but not
  the model (\texttt{results/notes/size\_refresh\_2026-10-10.md}). The TFLM tightened-arena figure is
  host-measured; the boards report a smaller arena, but no image has been rebuilt with it.
  ```
  - `[IF-SIZES-RERUN]` Replace the "three generations" sentence with `Every size file and linker map comes from images rebuilt from the sources the boards ran, and the groups sum to each ELF total to the byte.`
  - `[IF-TIGHT-ARENA-RUN]` Drop the last sentence.
- (e) C-L569-572 is stale too ("the harness freeze rebuilds every image once more").

### 53. L1702: `make results`
- (b) "\texttt{make results} regenerates all of them"
- (c) No such target (F11).
- (d) `\texttt{make reproduce} regenerates all of them (tables, macros and figures)~\cite{acmbadging,pineau2021reproducibility}.`

### 54. L1714: bench list, device rows
- (b) "the firmware builds plus \texttt{bench/collect\_static.py}: \texttt{device.csv} (...)"
- (d)
  ```latex
    \item the firmware builds, the board runners \texttt{bench/device\_run\_rp2040.py} and
          \texttt{bench/device\_run\_esp32s3.py} (logs under \texttt{results/logs/device/}), and
          \texttt{bench/collect\_static.py}: \texttt{device.csv} (Tables~\ref{tab:device},
          \ref{tab:devmem}, \ref{tab:ablations}, \ref{tab:latency}, Figs.~\ref{fig:memory}
          and~\ref{fig:speedup}); \texttt{bench/hardware\_report.py}: \texttt{results/hardware\_report.pdf};
    \item \texttt{bench/collect\_linkmap.py}: \texttt{sizes/linkmap.csv} (Table~\ref{tab:linkmap}, leg F);
  ```

### 55. L1718-1727: evidence and tests
- (b) "...and a test re-derives every static cell from it. ... The test suite, \texttt{make test}, is the specification"
- (c) **False at HEAD** (F5).
- (d)
  - `[NOW]` Delete ", and a test re-derives every static cell from it" until action A3 lands. After A3: `, and a test re-derives every RP2040 and ESP32-S3 static cell from it`.
  - Fix A3 and A2 before claiming a green suite.

### 56. L1720-1723: retraining from HEAD (N8, open)
- (d) Add after "...the git SHA and epoch it was saved at.":
  ```latex
  The fp32 kernels changed after the CIFAR-10 runs (explicit \texttt{fmaf},
  \texttt{-ffp-contract=off}), so bit-identical retraining requires checking out the SHA each log
  records; everything downstream of the committed weights regenerates at HEAD.
  ```

### 57. L1729-1734: board procedure
- (b) "When a board is attached, \texttt{make measure} (procedure in \texttt{HARDWARE\_TODO.md}) flashes each image ... \texttt{make results} then rebuilds this document with the cells filled and no prose changed."
- (c) Stale. The wrong capture path (F2), a stale document, and a nonexistent target (F11).
- (d)
  ```latex
  A \todo{MEASURE} cell is one that no committed capture supports; the only ones left in this paper
  are onnx2c's \texttt{cifar\_mobilenet} on the ESP32, which does not link. The committed device logs
  under \texttt{results/logs/device/} were captured by the board runners named above;
  \texttt{make measure} (\texttt{docs/DEVICE\_RUNBOOK.md}) is the gated path for new captures, adding
  the validity gate, the two-pass TFLM arena right-sizing and a \texttt{.meta.json} sidecar with the
  git SHA, toolchains, flags and input hashes, after which \texttt{bench/collect\_static.py} fills the
  device cells while keeping flash and static RAM from the ELF.
  ```
  The `\todo{MEASURE}` there is intended: it prints the marker it describes.
- (e) C-L589-591.

### 58. L1736-1756: conclusion and future work
- (b) "...and under emulation it retires fewer instructions than TFLM ..." and "The next measurement is on-device latency, tested against the pre-registered refutation rule, ... the harness and procedure are in place."
- (c) **Stale.**
- (d) Replace from "On the RP2040 the generated code needs" (L1744) to the end:
  ```latex
  On the RP2040 the generated code needs a fraction of the interpreter's flash and, against onnx2c,
  a fraction of the RAM; on a Raspberry Pi Pico it is faster than TFLM even with CMSIS-NN kernels
  (\DevLatRatioRpTflmMnistCnn$\times$ and \DevLatRatioRpTflmCifarMobilenet$\times$), with output
  identical to TFLM's, and the pre-registered device claim holds in all \DevClaimLegsHolds\ of its
  leg verdicts on both boards. On the ESP32-S3, TFLM with ESP-NN's SIMD kernels is faster than the
  scalar C, which is where a code generator needs vendor-grade kernels rather than less
  interpretation.

  The extensions are the ones the limitations name: energy per inference, for which the marker GPIO
  is in place; chip-to-chip spread; the right-sized TFLM arena on the boards; an explanation of the
  ESP32-S3 reference-kernel figure; Xtensa instruction counts at the device flags; SIMD kernels for
  the LX7 behind a scalar fallback; an external oracle for the residual \texttt{add} and softmax
  paths and the ResNet-8 end to end; per-image predictions in the quantization bench so that paired
  tests replace binomial intervals; and MLPerf Tiny workloads in place of the two custom datasets.
  ```
  - `[NOW]` Add after "leg verdicts on both boards": `, its peak-RAM leg against TFLM's shipped arena`.
  - Delete the right-sized arena item from the list under `[IF-TIGHT-ARENA-RUN]`, and the Xtensa item under `[IF-EMU-RERUN]`.
- (e) C-L593-600.

---

## 3. Conference defects found while diffing (`paper/main.tex`; do not copy them into the journal)

- **C1. C-L434-435: broken reference.** "(Sec.~⏎ef{sec:claim})": the `\r` of `\ref` became a newline, so the PDF prints "efsec:claim". Restore `(Sec.~\ref{sec:claim})`.
- **C2. C-L471:** "With no board available for this paper". Same as item 39.
- **C3. C-L490-495:** the false Xtensa re-run sentence and the `% ORCHESTRATOR` comment. Same as item 42.
- **C4. C-L227-228 and C-L477-479:** stale libgcc helper statements. Same as items 15 and 40.
- **C5. C-L262:** "tag fin-m2", which does not exist (F3).
- **C6. C-L257-260, C-L278-280, C-L282-287:** `make measure` as the only path, the two-pass right-sizing and the provenance sidecar. None of these happened for the committed captures (F1, F2).
- **C7. C-L405-408:** the `tab:device` caption says TFLM's "Arena cell is ---", but the table prints 9 and 44 KB.
- **C8. C-L250-251, C-L415-416, C-L582-584:** "groups sum to the ELF total". False today (F4, F5).
- **C9. C-L526-527:** peak RAM compared with TFLM's shipped arena, without saying so.
- **C10. C-L569-572:** "the harness freeze rebuilds every image once more". Stale.
- **C11. C-L243-244:** "no hardware divide" (the RP2040 has the SIO divider).
- **C12. C-L489:** mixed-ISA ratio range.
- **C13. C-L101 and C-L581:** "every checkpoint we trained" and "three architectures" (N1).
- **C14. C-L434:** "The ESP32-S3 rows order the same way". onnx2c ties mcugrad for `mnist_cnn` (N10a).
- **C15. C-L114-125:** the claim omits the right-sizing clause of the registered R metric (item 11).

## 4. Macro requests (`bench/make_tables.py` is shared and append-only)

- **M1. ESP32 (LX6) macros.** Latency, ratios, peak RAM, hash and accuracy for the `esp32` board, e.g.
  `\DevWrover<Rt><Model>MsMedian` and `\DevLatRatioWrover<Rt><Model>`. Emit them **outside**
  `claim_macros`: adding `esp32` to `_BOARD` would turn the 16 registered legs into 24.
  Needed only if prose quotes ESP32 numbers (items 44, 45).
- **M2. `\ScaleRndTrainedCheckpoints`:** the number of distinct trained checkpoints in the sweep (items 6, 16).
- **M3. `\DevRunSpreadPctMax`:** the maximum `RunSpreadPct` over device rows, if the protocol paragraph quotes the spread. Every capture is 0.0 today.
- **M4. TFLM arena in bytes,** e.g. `\DevRpTflmMnistCnnArenaBytes`, or `\HostTflmArena*Kb`, to compare the
  board and host arenas in one unit. Optional; items 27 and 36 avoid the comparison.
- **M5. Fusion latency ratios** `\DevNofuseRatio<Board><Model>`. Optional.
- **M6. Kernel-library ratios** `tflm_ref/tflm` per cell, `\DevKernelRatio<Board><Model>`. Optional.
- **M7. ESP32-S3 per-image dump counts** from `results/logs/device/dump/esp32s3_vs_host.csv`. Optional;
  item 45 cites the path instead.
- **M8. TFLM right-sized peak RAM.** Do **not** derive it in `make_tables`; get it from
  `--tight-arena` captures (action A1), after which `\DevPeakRam*` update in place.

## 5. Evidence actions (not prose; each makes some `[IF-...]` variant true)

- **A1.** `make measure --tight-arena` for `tflm` and `tflm_ref` on the RP2040 and ESP32-S3 (8 images)
  -> `[IF-TIGHT-ARENA-RUN]`. Without it, leg R is not tested as registered.
- **A2.** `make sizes` (no board) -> `[IF-SIZES-RERUN]`. This also fixes
  `test_model_only_flash_matches_linkmap` and turns the RP2040 TFLM and onnx2c size files into
  harness-v2 builds.
- **A3.** Fix `test_static_cells_match_the_committed_size_files` for the `esp32` rows: either capture
  ESP32 `.size` files or exempt rows sized from the board log. `make test` is red until then.
- **A4.** Create tag `fin-m2` at `0b5539f` (or `c26cbf8`), or keep the papers' wording commit-based (item 26).
- **A5.** `make emu --isa xtensa` at the device flags -> `[IF-EMU-RERUN]`.
- **A6.** Refresh the stale evidence files:
  - `results/notes/esp32s3_build.md` and the helper list in `results/MILESTONE_7.md` (F6), or commit
    `bench/check_generated_c.sh` output as a note;
  - the results table in `results/notes/emulation.md` (pre-`5f51cf3`);
  - the headers of `HARDWARE_TODO.md` and `docs/DEVICE_RUNBOOK.md` ("not run on hardware");
  - the "sum to the byte" line in `results/sizes/LINKMAP.md`.
- **A7.** Investigate F10 (TFLM-ref on the ESP32-S3) before quoting the S3 reference-kernel ratio as interpreter overhead.
- **A8.** Finish and commit the background scale and fuzz runs -> `[IF-SCALE-RERUN]`, `[IF-FUZZ-RERUN]`.
  Then regenerate `numbers.tex`.
- **A9.** Optional: re-capture the ESP images from a clean tree (their banners say `-dirty`).

## 6. `\todo{MEASURE}` and PENDING cells that still print in the journal

| where | what prints | explained in the text today? | fix |
|---|---|---|---|
| L1631 `\EnergyRpMcugradMnistCnnUj` | "[MEASURE] μJ" | partly ("is not measured") | delete the parenthetical (item 48) |
| `tab:latency` (`device_latency.tex` L27), esp32 onnx2c cifar | 3 x [MEASURE] | **no**: the journal never mentions the ESP32 | caption (item 45) |
| `tab:devmem` (`device_memory.tex` L30), same row | 3 x literal "PENDING DEVICE" (not `\todo`, unlike the `paper/README.md` convention) | **no** | caption (item 34); optional generator fix |
| `tab:device` (`device.tex`), same row | "---" x 2 | **no** | caption (item 32) |
| L1106 literal `\todo{MEASURE}` | "[MEASURE]" in running text | n/a | removed by item 26 |
| L1701 and L1729 | "[MEASURE]" describing the convention | yes (intended) | L1729 rewritten by item 57 |

No other journal macro resolves to `\todo{MEASURE}`. All 373 numeric macros the journal uses are defined.

## 7. Not verified

- The full test suite (~31 min) was not run. I ran 4 of its files: 2 failures, 34 passes.
- R verdicts under a right-sized arena: derived arithmetic only, no captures.
- The cause of F10, and what the `-dirty` trees contained.
- On the RP2040, output identity is by 32-bit hash only. Only the ESP32-S3 has a per-image dump.
- The background scale and fuzz runs had not finished. No `[IF-SCALE-RERUN]` or `[IF-FUZZ-RERUN]` macro value was checked.
- The journal PDF was not rebuilt.
