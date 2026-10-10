# Prior art, datasheets and protocol for the "mcugrad vs TFLM" claim

Retrieved 2026-10-10. Rule followed throughout: a number or statement appears here only if I read it in a
page or PDF I retrieved in this session. Things I could not open are said so explicitly ("NOT OPENED").
Where a number comes from a vendor's own marketing or README it is labelled vendor-reported.

The claim under test (orchestrator SPEC): on RP2040 (Cortex-M0+, 125 MHz) and ESP32-S3 (Xtensa LX7, 240 MHz),
for the same int8 MNIST CNN and CIFAR-10 MobileNet graphs, same test images in flash, same compiler flags,
mcugrad's generated C99 has (a) lower median per-inference latency than TFLM with portable reference kernels,
(b) lower peak RAM and (c) lower model+runtime flash than TFLM with reference or vendor kernels (CMSIS-NN,
ESP-NN), (d) at identical top-1; TFLM+vendor kernels is a secondary comparison with no latency claim.

---

## A. Runtime-vs-codegen comparisons on MCUs

Citation keys are those in `paper/refs.bib`; keys marked NEW were appended by this task.

### A1. TFLM (`david2021tflm`)
- URL: https://proceedings.mlsys.org/paper_files/paper/2021/hash/6c44dc73014d66ba49b28d483a8f8b0d-Abstract.html (abstract page and PDF opened). No DOI on that page.
- Boards/metrics: Sparkfun Edge (Apollo3, Cortex-M4 @ 96 MHz, 1 MB flash, 0.38 MB RAM) and a Cadence Tensilica HiFi Mini DSP @ 10 MHz. Models VWW and a scrambled-weight Google Hotword. Total cycles, calculation cycles, memory (persistent / non-persistent).
- Headline numbers (Table 2a, Cortex-M4): VWW reference 18,990.8K cycles vs CMSIS-NN-optimized 4,857.7K ("more than a 4x speedup", Section 5.2 text); interpreter overhead < 0.1 % on VWW, 3.3 % to 4.1 % on Hotword. Table 3: VWW reference kernels 81.79 kB total memory (26.50 kB persistent + 55.30 kB non-persistent). HiFi Mini: 7.7x from optimized kernels.
- Implication: this is the baseline we beat. Interpreter overhead is negligible for long models, so any latency win over TFLM *reference* kernels must come from better kernels/loop structure, not from removing the interpreter; the RAM/flash win is where codegen should show. TFLM's own paper shows vendor kernels are > 4x faster than reference on an M4, which is why the SPEC makes no latency claim against them.

### A2. MCUNet / TinyEngine (`lin2020mcunet`; repo NEW `tinyenginegh`)
- URLs: https://arxiv.org/abs/2007.10319 (abs + PDF opened); https://github.com/mit-han-lab/tinyengine (README opened).
- Boards: STM32F746 (Cortex-M7, 320 kB SRAM) by default, F412/F765/H743 also; latencies normalised to 216 MHz F746. No Cortex-M0+.
- Headline numbers (paper): TinyEngine reduces memory by up to 4.8x and speeds inference 1.7x to 3.3x vs TF-Lite Micro and CMSIS-NN; Fig. 4 caption: "3x and 1.6x faster than TF-Lite Micro and CMSIS-NN". Mechanisms listed: code generation instead of interpretation, model-adaptive memory scheduling, in-place depthwise conv, im2col/op fusion/loop unrolling/tiling kernel specialisation. README (vendor-reported, STM32H743): mcunet-vww0 TFLM 587 ms, CMSIS-NN 53 ms, TinyEngine 27 ms; peak SRAM 163 kB / 163 kB / 59 kB.
- Implication: codegen *plus hand-specialised kernels* beats TFLM+CMSIS-NN on M7. Their latency gain is mostly kernel quality (CMSIS-NN already uses the M7 DSP/SIMD); it does not transfer automatically to M0+ or to scalar plain C. Their RAM gain (in-place depthwise, whole-graph scheduling) is the closest precedent for mcugrad's planner.

### A3. Edge Impulse EON compiler (blog, docs, and `hymel2022edgeimpulse`; NEW `edgeimpulse_eon`)
- URLs: https://edgeimpulse.com/blog/introducing-eon ; https://docs.edgeimpulse.com/studio/projects/deployment/eon-compiler ; https://arxiv.org/abs/2212.03332 (PDF opened). All opened. There is no separate "EON white paper" that I found; the platform paper has a short section 5.3.
- Boards/metrics: blog: keyword-spotting 2D-CNN on Cortex-M4F; two boards listed (Cortex-M4F @ 80 MHz, Cortex-M7 @ 216 MHz) without saying which produced the example. Platform paper: *estimated* RAM/flash in kB.
- Headline numbers (all vendor-reported): blog "25-55 % less RAM, up to 35 % less flash", same accuracy, same latency ("same kernels"); example 32 % RAM and 37 % ROM reduction. Current docs: "25-65 % less RAM", "10-35 % less flash", "Faster inference" (this now contradicts the older blog's "unchanged"); RAM-optimised mode (Enterprise) 40-65 %, "sometimes at the cost of a slightly higher latency/flash". Platform paper Table 4 (estimates): int8 KWS RAM 38.5 -> 36.4 kB, flash 98.1 -> 65.3 kB; **but int8 VWW RAM got worse, 124.8 -> 131.0 kB**.
- Implication: EON is TFLM's own kernels called without the interpreter, so it is a ROM/RAM story at unchanged latency; it supports claim parts (b)/(c) in direction, not magnitude, and Table 4 shows RAM is not guaranteed to fall. EON gives no evidence on latency vs reference kernels. No independent third-party measurement found.

### A4. tflmc and MLonMCU (`tflmc`, `vankempen2023mlonmcu`)
- URLs: https://github.com/cpetig/tflite_micro_compiler (README opened); https://arxiv.org/pdf/2306.08951 (PDF opened); ACM DOI 10.1145/3615338.3618128 (Crossref record opened).
- tflmc: generates code that "bypasses the interpreter (directly calls into kernels)". README gives **no** RAM/ROM/latency numbers and no target list; build pinned to TensorFlow r2.3.
- MLonMCU: MLPerf Tiny int8 models (aww, vww, resnet, toycar) on esp32c3 (RV32, 160 MHz), stm32f4 (M4, 100 MHz), stm32f7 (M7, 216 MHz), esp32 (Xtensa LX6, 240 MHz); latency via ETISS instruction counts in the backend comparison. Headline: tflmc vs the TFLM interpreter, "ROM reduction between 15 and 30 kB", "RAM reduction of at least 12 %", invoke instruction counts equal (e.g. 153.144M vs 153.143M, ISS-based), one-off setup 73-92 % cheaper. Same paper, TVM AoT: invoke instruction counts 1.2x to 6x lower than TFLM kernels (ISS-based, Table III), but "TFLM outperforms TVM [in ROM/RAM] for more complex models, often even by a factor of two" (TVM legalisation upcasts int8 to 16 bit).
- Implication: removing the interpreter saves tens of kB ROM and >= 12 % RAM at *unchanged* latency (strongest published support for (b)/(c) with unchanged kernels). It also shows codegen does not automatically win on memory (TVM AoT lost to TFLM), so mcugrad's RAM claim rests on its planner and int8-native kernels, which must be shown, not assumed.

### A5. MicroFlow (`carnelos2024microflow`)
- URLs: https://arxiv.org/abs/2409.19432 (abs + PDF opened); DOI 10.1016/j.iot.2025.101498 (Crossref record opened: Internet of Things vol. 30, 2025-03). The arXiv v3 page lists no journal reference.
- Boards: ESP32 (Xtensa 240 MHz, original LX6 core, not S3), nRF52840 (M4 @ 64 MHz), SAMV71, LM3S6965 (QEMU), ATmega328. Models: sine, speech-command, person detector (MobileNet). Median of 100 iterations with a 95 % interval from MCU timers; memory from the compiled minimal firmware.
- Headline numbers: ESP32 sine model, MicroFlow uses ~65 % less flash than TFLM; nRF52840 RAM 5.296 kB vs 45.728 kB; speech model 9 % faster (ESP32) and 15 % faster (nRF52840); **person detector: TFLM about 6 % faster than MicroFlow**; person detector still saves "more than 15 %" memory; the gap shrinks as weights dominate memory.
- Implication: the closest published "compiler-generated vs TFLM on Xtensa" data point (LX6, not LX7). It shows that on a MobileNet the interpreter-free engine can be *slower* than TFLM, and that the memory win shrinks for large models. The paper does not say whether TFLM used ESP-NN or reference kernels (I did not find it in the sections I read), so the latency comparison is not reproducible from it.

### A6. onnx2c (`kraiskil_onnx2c`)
- URL: https://github.com/kraiskil/onnx2c (README opened).
- README: ONNX to C, one C file, compile-time buffers, no dynamic allocation; mentions float16 mapping, **no int8/quantised support stated on the README page**; one benchmark on STM32F411 vs STM32CubeAI (490 us vs 20 us, older onnx2c version, author asks for "more datapoints"); no TFLM comparison.
- Implication: closest design to mcugrad (single self-contained C file) but fp-oriented with no TFLM numbers; it gives no precedent for int8 vs TFLM. Not a competitor on the claimed pairing.

### A7. DORY (`burrello2021dory`)
- URLs: https://arxiv.org/abs/2008.07127 (abs opened); DOI 10.1109/TC.2021.3066883 (Crossref: IEEE Trans. Computers 70(8):1253-1268); https://github.com/pulp-platform/dory (README opened).
- Boards: GreenWaves GAP8 (PULP RISC-V cluster) vs STM32-F746. Generates ANSI C with DMA tiling for scratchpad memories.
- Headline: up to 2.5x MAC/cycle over GreenWaves' proprietary software, 18.1x over prior state of the art on an STM32-F746; 1.0-MobileNet-128 at 4.3 fps and 63 pJ/MAC, reported as 15.4x better than the STM32-F746 (the abstract's metric wording was not captured beyond that). The abstract does not name CMSIS-NN as the baseline.
- Implication: codegen wins here come from DMA tiling on a scratchpad machine; not transferable to cache-based RP2040/ESP32-S3. No TFLM comparison.

### A8. Deeploy (`scherer2024deeploy`)
- URLs: https://arxiv.org/abs/2408.04413 (abs opened); DOI 10.1109/TCAD.2024.3443718 (Crossref: TCAD 43(11):4009-4020, 2024).
- Target: multicore RISC-V MCU with NPU; small language models. Headline: 490 uJ/token, 340 token/s. No TFLM comparison in the abstract.
- Implication: C-emitting AOT compiler for MCUs; no bearing on latency/RAM vs TFLM on M0+/LX7. Cite only as related work.

### A9. microTVM and the AOT executor (`microtvm`, `liu2022microtvmaot`, `tvmusmp`)
- URLs: https://tvm.apache.org/2020/06/04/tinyml-how-tvm-is-taming-tiny (opened); https://arxiv.org/abs/2304.04842 (PDF opened); https://github.com/apache/tvm/pull/9704 (opened). The `howpublished` URL in refs.bib (tvm.apache.org/docs/v0.8.0/topic/microtvm/index.html) returned HTTP 404 from this machine on 2026-10-10, as did the versioned `micro_aot` how-to pages; I could not open official AOT executor documentation. What I know about the AOT executor therefore rests on the MLonMCU paper (A4) and the Liu et al. paper.
- Boards: 2020 blog: STM32F746 (M7), vs CMSIS-NN 5.7.0, no TFLM comparison, no absolute numbers in text ("~2x" from autotuning). Liu et al.: Cortex-M4F gesture recognition, no TFLM comparison.
- Implication: microTVM latency wins (MLonMCU: 1.2x-6x fewer invoke instructions than TFLM kernels, simulator counts) come from AutoTVM-tuned kernels, but ROM/RAM can be worse than TFLM. Supports the point that "AOT" alone is neither a latency nor a memory guarantee.

### A10. uTensor (`utensor`)
- URL: https://github.com/uTensor/uTensor (README opened).
- Offline tool emits .cpp/.hpp; Arm / Mbed targets, optional CMSIS kernels ("experimental"); README claims a ~2 KB core runtime and a RAM bound at code-gen time; no TFLM comparison; page labelled "Test Release", no version.
- Implication: earlier codegen-for-MCU design with the same static-RAM goal; no data against TFLM. Related work only.

### A11. CMSIS-NN (`lai2018cmsisnn`; repo NEW `cmsisnn_gh`)
- URLs: https://arxiv.org/abs/1801.06601 (abs + PDF opened); https://github.com/ARM-software/CMSIS-NN (README opened).
- Paper: Cortex-M7 (NUCLEO-F746ZG @ 216 MHz), CIFAR-10 CNN, 4.6x runtime and 4.9x energy vs a **CMSIS-DSP baseline** (arm_conv based), *not* vs TFLM reference kernels; 79.9 % int8 accuracy vs 80.3 % pre-quantised.
- README: optimisations target cores with DSP extension (M4, M33+DSP, M7) and MVE (M55, M85); "There is always a pure C implementation ... used for processors like Arm Cortex-M0 or Cortex-M3". M0+ is not named explicitly.
- Implication: on RP2040 "TFLM with CMSIS-NN" most likely runs the pure-C path (inference from the README; not measured here), so its latency advantage over reference kernels on M0+ may be small. The Raspberry Pi write-up (`rpi2024tflm`, opened) reports pico-tflmicro person detection 824 ms -> 588 ms (x1.4) from splitting the CMSIS-NN Conv2D across both RP2040 cores, i.e. a dual-core effect. If the TFLM baseline uses both cores and mcugrad one, that is not like-for-like; pin both to core 0 or say so.

### A12. ESP-NN (`espnn`, `esptflitemicro`)
- URLs: https://github.com/espressif/esp-nn ; https://components.espressif.com/components/espressif/esp-tflite-micro (both opened).
- Vendor-reported (README), ESP32-S3 @ 240 MHz, QPI flash 80 MHz, 64 KB data cache: kernel tick ratios ANSI C -> optimised of 3.5x (elementwise mul) to 14.2x (1x1 conv); `invoke()` person detection (VWW int8) **2300 ms without ESP-NN -> 54 ms with** (47 ms with internal RAM); MobileNetV3 Small 26,679 -> 729 ms. Chips: S3 uses assembly with vector instructions; ESP32 and C3 only "generic optimizations" (ESP32 person detection 4084 -> 380 ms). Optional dual-core enable (`esp_nn_dual_core_enable()`).
- Implication: **this is the single biggest threat to any latency claim on ESP32-S3.** TFLM+ESP-NN is ~43x faster than TFLM-without-ESP-NN on a VWW-class model; scalar C cannot approach that. See D.

### A13. MLPerf Tiny (`banbury2021mlperftiny`, `mlperftinyrules`; EnergyRunner NEW `eembc_energyrunner`)
- URLs: https://arxiv.org/abs/2106.07597 (abs + PDF opened); https://github.com/mlcommons/tiny and its `benchmark/` README and `MLPerfTiny_Rules.adoc` (opened via raw URL); https://www.eembc.org/energyrunner/ (opened).
- What it is: four benchmarks (KWS, VWW, IC, AD); reference implementations use TFLM on Mbed; reference board STM32L4R5ZI; 50+ organisations.
- Implication: see section C. Its closed division explicitly allows other runtimes (TFLM, CMSIS-NN, microTVM) and code generation, so a TFLM-vs-codegen comparison is a legitimate use of it. mcugrad's "MNIST CNN + CIFAR-10 MobileNet" are not MLPerf Tiny models, so the work is "MLPerf-Tiny-style", not an MLPerf Tiny submission.

---

## B. Datasheets and timers

### B1. RP2040 (`rp2040datasheet`, NEW; PDF opened, build-version 3184e62-clean)
URL: https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf
- System timer: Section 4.6.1 Overview: "A single 64-bit counter, incrementing once per microsecond" (1 MHz tick derived from the watchdog block / reference clock); 4.6.2 Counter: read TIMELR then TIMEHR (reading L latches H), or TIMERAWL/TIMERAWH unlatched. So wall-clock resolution is 1 us = 125 CPU cycles at 125 MHz.
- No cycle counter: Section 2.4.2.2 (M0+ features) lists a 24-bit SysTick; Section 2.4.2.4 (debug features) lists four breakpoints, two watchpoints and a PC sampling register. The datasheet does not mention DWT or a cycle counter. That the Cortex-M0/M0+ have no DWT CYCCNT is stated by Keil: https://www.keil.com/support/docs/3999.htm ("due to the lack of DWT CYCCNT (CPU cycle counter) in these CPUs"; opened) (NEW `keil_dwt`). The Arm M0+ TRM page I tried (support.arm.com ddi0484) returned no content, so I did not read the primary Arm statement.
- SysTick as a cycle source: Section 2.4.5.1.1: 24-bit, clocked either from the 1 us tick or the system clock (CLKSOURCE). At 125 MHz it wraps every 2^24 / 125e6 = 134 ms (derived), so it only works for short regions; use the 64-bit 1 MHz timer for whole inferences.
- SRAM: Section 2.6.2: 264 kB total, six banks, software may treat it as one contiguous region. The same section notes two extra blocks (the 16 kB XIP cache when caching is disabled, and 4 kB of USB DPRAM when USB is unused), "a total of 284kB"; the 264 kB main SRAM is the figure to use for the arena budget.
- XIP flash cache: Section 2.6.3.1: 16 kB, two-way set associative, 1-cycle hit; flash code/data execute through it; disabling it "has a significant impact on XIP code execution performance". Consequence: latency of code and weights in flash depends on cache behaviour, so TFLM (large interpreter + kernels) and generated C have different I-cache footprints; identical linker placement (e.g. both in XIP, or both copied to SRAM) is required.

### B2. ESP32-S3 (`esp32s3trm`, NEW; TRM Version 1.8 PDF opened)
URL: https://www.espressif.com/sites/default/files/documentation/esp32-s3_technical_reference_manual_en.pdf
- CPU: two Xtensa LX7 cores (TRM memory chapter intro). The TRM does **not** document the Xtensa CCOUNT special register (no occurrence of "CCOUNT" in the text).
- CPU cycle counter: ESP-IDF API reference https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-reference/system/misc_system_api.html (opened), `esp_cpu_get_cycle_count`: "Each CPU core maintains an internal counter ... that increments every CPU clock cycle" (NEW `espidf_cpu`). Counter width (32-bit) is stated in ESP32 forum posts that I did not open; at 240 MHz a 32-bit counter wraps in 17.9 s (derived, width unverified), so wrap-safe unsigned subtraction is needed for long inferences.
- esp_timer: https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-reference/system/esp_timer.html (opened) "Time resolution: one microsecond"; `esp_timer_get_time()` is fast and lock-free (NEW `espidf_esptimer`). The page names "systimer" only in an ETM note.
- SYSTIMER: TRM Chapter 11 (11.1, 11.2): two 52-bit counters, `CNT_CLK` from 40 MHz XTAL "with an average frequency of 16 MHz in two counting cycles".
- Cache / external memory: TRM Section 4.3.3.2 (Cache): dual-core-shared ICache 16 or 32 KB, block 16 or 32 B; DCache 32 or 64 KB, block 16/32/64 B; configurable, carved out of internal SRAM; external flash/PSRAM accessed through it (Section 4.3.3.3 lists write-back, invalidate, preload, lock). ESP-NN README numbers (A12) are with a 64 KB data cache. Consequence: cache sizes, whether weights sit in flash/PSRAM or internal RAM, and flash/PSRAM mode must be identical for both runtimes; the ESP-NN README shows a 47 ms vs 54 ms difference for internal vs external RAM on its own.

---

## C. Standards and protocols

### C1. MLPerf Tiny latency, from what I opened
- Paper (arXiv 2106.07597, Section 5.3, EEMBC runner): latency = "perform this five times: download an input stimulus, load the input tensor, run inference for a minimum of 10 seconds and 10 iterations, measure the inferences per second (IPS); report the median IPS of the five runs". So the official statistic is a median of five throughput runs, **not** a per-inference latency median, and there is no explicit warm-up in that text. Accuracy is a separate full pass on the validation set; energy is "identical to latency" plus total energy in the window, median of five.
- Rules file (`benchmark/MLPerfTiny_Rules.adoc`, v1.2): single-stream only; pre/post-processing untimed; the file **does not define a latency statistic, run length or warm-up** (those live in the paper/runner); the closed division requires an equivalent model with the reference weights and allows "arbitrary frameworks and runtimes" (TFLM, CMSIS-NN, microTVM named); quantisation only with provided calibration data, no retraining; allowed: fusing, different conv algorithm, mathematically equivalent transforms; disallowed: weight replacement, pruning, input-based optimisation; accuracy thresholds KWS 90 %, VWW 80 %, IC 85 %, AD 0.85 AUC. The EEMBC runner is being phased out in favour of an MLCommons runner (permitted for the summer-2025 round; after that only the MLCommons runner).
- Therefore a like-for-like claim should: use one binary harness for both runtimes, report median (and spread) of many timed invocations of the *same* input set, say explicitly that it is per-inference latency rather than MLPerf IPS, and include a discarded warm-up (cache and flash XIP fill), since the MLPerf text I read has none.

### C2. Energy (EEMBC EnergyRunner, ULPMark-style)
- Paper appendix A.1: energy mode adds an IO Manager (electrical isolation proxy, Arduino UNO) and an energy monitor (STMicro LPM01A, Joulescope JS110 or Keysight N6705); only power delivered to the DUT core is counted; one supply only (no batteries/supercaps); the energy score is uJ per inference, median of five runs.
- EEMBC page: EnergyRunner supports IoTMark and SecureMark and lists the three monitors; the page does not mention MLPerf Tiny (the paper and tiny repo README link them).
- Not in scope of the SPEC claim; if energy is added later, RP2040 and ESP32-S3 dev boards need the monitor on the core rail and USB/regulator losses excluded.

### C3. What a like-for-like comparison requires (derived from A, B, C1)
1. Same int8 graph and same per-channel quantisation parameters; check each runtime's outputs against the same oracle. Requantisation rounding differs across implementations (see D4).
2. Same toolchain, same `-O` level, same LTO/section-GC settings, same linker script placement for code, weights and arena (XIP vs SRAM on RP2040; flash vs PSRAM and cache config on ESP32-S3).
3. One timing method: 64-bit 1 MHz timer on RP2040; CCOUNT or `esp_timer` on ESP32-S3; start/stop around the invoke only; interrupts/scheduler state identical; core(s) identical (A11).
4. Warm-up discarded, N >= 100 timed runs, report median plus min/max (MicroFlow used median of 100 with 95 % interval).
5. RAM defined once: `.data+.bss` from the ELF plus measured stack high-water, including the TFLM arena as configured (minimum arena size found by shrinking), including any heap used by the IDF/FreeRTOS in the TFLM image; flash = `.text+.rodata(+.data init)` of the same minimal firmware with no printf (MicroFlow's method).
6. TFLM version, commit and kernel set pinned and disclosed; the ESP-NN and CMSIS-NN builds disclosed with exact flags.
7. Accuracy: same N test images, report per-image disagreement count between runtimes, not only equal top-1 percentage.

---

## D. Does prior work already settle the claim?

No, and the claim has to be narrowed in two places.

What is known (and I read it): (1) removing the TFLM interpreter saves ROM and RAM at unchanged latency: MLonMCU/tflmc 15-30 kB ROM, >= 12 % RAM, identical invoke instruction counts; EON reports 25-55 % less RAM and up to 35 % less flash (vendor-reported, with one counter-example in its own Table 4); MicroFlow reports ~65 % less flash on a tiny model on ESP32 and > 15 % memory saving even on a MobileNet person detector. (2) TinyEngine beats TFLM and CMSIS-NN on M7 by 1.7x-3.3x, but through specialised SIMD-era kernels plus codegen. (3) AoT alone is not a memory guarantee: TVM AoT used up to 2x more ROM/RAM than TFLM in MLonMCU.

What is NOT known for exactly this pairing: no source I found measures a plain-C99, scalar, int8 generated model against TFLM *reference* kernels on a Cortex-M0+ (RP2040) or on an LX7 (ESP32-S3). The nearest are MicroFlow (LX6, Rust, TFLM kernel set undisclosed in what I read; TFLM was 6 % *faster* on the MobileNet) and MLonMCU (LX6/M4/M7/RV32; no M0+, no LX7; TFLM-vs-tflmc equal latency by construction). I also found no peer-reviewed measurement of TFLM+CMSIS-NN on an M0+, only the Raspberry Pi write-up (824 -> 588 ms, from dual-core) and the CMSIS-NN README's statement that cores without DSP use the pure-C path.

Recommended narrowing:
1. **Latency vs reference kernels is plausible but unproven and must be measured, not asserted.** Interpreter overhead is < 0.1 % on long models (TFLM paper), so any win must come from mcugrad's kernels (fused requantisation, loop order, no per-op dispatch/`TfLiteEvalTensor` indirection). MicroFlow's MobileNet result (TFLM faster by 6 %) is a warning for the CIFAR MobileNet graph specifically. Keep the claim as "median latency not higher than / lower than TFLM-reference per graph per board", and let the data decide per graph.
2. **Vendor-optimised comparison, ESP32-S3: expect to lose, by a large factor.** ESP-NN uses S3 vector instructions: 3.5x-14x per kernel and 2300 ms -> 54 ms (43x) on VWW (vendor-reported). Scalar C99 will not close that gap, and the SPEC's "no latency claim" for vendor kernels is necessary and should be stated in the abstract and the table caption, with the ESP-NN latency number printed so readers see the gap. RAM/flash vs ESP-NN is still a fair comparison but ESP-NN builds add scratch buffers and assembly, so flash may favour mcugrad more than RAM does.
3. **Vendor-optimised comparison, RP2040:** CMSIS-NN is the pure-C path on M0-class cores, so the gap to generated C may be small; but pico-tflmicro's published speedup is dual-core. Pin cores; otherwise this comparison is not like-for-like in either direction.
4. **"Identical top-1" needs a precise definition.** Reimplementing TFLite requantisation is error-prone: tensorflow#104605 (Conv2D off by -1 on ~1 % of values, never root-caused) and AmbiqAI helia-core-tester#215 (float32 vs double effective scales gave 1-LSB mismatches, fixed in #219) are both in `refs.bib`; MicroFlow also saw one-LSB differences vs TFLM and slightly different precision/recall. State "identical top-1 on the N test images" and report per-image disagreements; if the runtimes are bit-exact on those inputs say so, otherwise do not call accuracy identical in general.
5. **RAM and flash claims are directional, not guaranteed.** Savings shrink as weights/activations dominate (MicroFlow: ~65 % less flash on the tiny sine model on ESP32, but only > 15 % memory saving on the person detector); EON's own Table 4 has a case where codegen increased RAM. For the CIFAR MobileNet the claim depends on mcugrad's planner vs TFLM's arena; measure it.
6. **Latency statistic wording:** say "median per-inference latency over N invocations", not "MLPerf Tiny latency" (which is median IPS of five >= 10 s runs); do not describe results as an MLPerf Tiny submission.

---

## Reference audit table (all `paper/refs.bib` keys plus new keys)

"opened" = I retrieved the page, PDF, API record or repository named in the URL column in this session and checked it matches the entry. "arXiv metadata" = arXiv API record (title, first author, date) matched the entry; venue/pages in the bib not independently confirmed. "Crossref" = Crossref work record for the DOI matched title, venue, volume/issue/pages. URLs/DOIs in the table are the ones added to `paper/refs.bib` as a `url` field (or the existing `doi`).

| key | doi/url | opened? | note |
|---|---|---|---|
| david2021tflm | https://proceedings.mlsys.org/paper_files/paper/2021/hash/6c44dc73014d66ba49b28d483a8f8b0d-Abstract.html | yes | abstract page + PDF read; no DOI on page |
| chen2018tvm | https://arxiv.org/abs/1802.04799 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed; USENIX page not opened |
| lai2018cmsisnn | https://arxiv.org/abs/1801.06601 | yes | abs + PDF read |
| lin2020mcunet | https://arxiv.org/abs/2007.10319 | yes | abs + PDF read; NeurIPS 2020 confirmed on abs page |
| lin2021mcunetv2 | https://arxiv.org/abs/2110.15352 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| lin2022ondevice | https://arxiv.org/abs/2206.15472 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| jacob2018quantization | https://arxiv.org/abs/1712.05877 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| krishnamoorthi2018quantizing | https://arxiv.org/abs/1806.08342 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| lecun1998gradient | doi:10.1109/5.726791 | yes | Crossref record matched (vol 86, no 11, pp 2278-2324) |
| krizhevsky2009cifar | https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf | yes | PDF read: title, author, 8 Apr 2009; old cs.toronto.edu/~kriz URL 301-redirects here |
| pisarchyk2020efficient | https://arxiv.org/abs/2001.03288 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| banbury2021micronets | https://arxiv.org/abs/2010.11267 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| ioffe2015batchnorm | https://arxiv.org/abs/1502.03167 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| microtvm | https://tvm.apache.org/2020/06/04/tinyml-how-tvm-is-taming-tiny | yes | added url is the 2020 microTVM blog (opened); the existing howpublished URL (docs/v0.8.0/topic/microtvm/index.html) returned HTTP 404 on 2026-10-10 and should be replaced |
| paszke2019pytorch | https://arxiv.org/abs/1912.01703 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| howard2017mobilenets | https://arxiv.org/abs/1704.04861 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| picosdk | https://github.com/raspberrypi/pico-sdk | yes | repo page opened; 'Version 2.1.1' in bib not verified (no release shown) |
| picotflmicro | https://github.com/raspberrypi/pico-tflmicro | yes | repo page opened; commit dfea53b not verified; page does not say which kernels |
| tflitemicro | https://github.com/tensorflow/tflite-micro | yes | repo page opened; commit 9f638f1 not verified; page does not mention LiteRT |
| espidf | https://github.com/espressif/esp-idf | yes | repo page opened; v5.x not verified; S3 support not stated on that page |
| esptflitemicro | https://components.espressif.com/components/espressif/esp-tflite-micro | yes | component page opened; integrates ESP-NN |
| utensor | https://github.com/uTensor/uTensor | yes | README opened |
| kraiskil_onnx2c | https://github.com/kraiskil/onnx2c | yes | README opened; author name still UNVERIFIED (bib comment) |
| nnom | https://github.com/majianjia/nnom | yes | repo page opened |
| tinymaix | https://github.com/sipeed/TinyMaix | yes | repo page opened |
| espnn | https://github.com/espressif/esp-nn | yes | README opened; benchmark tables read |
| burrello2021dory | doi:10.1109/TC.2021.3066883 | yes | Crossref matched incl. issue 8 (resolves the UNVERIFIED number comment); arXiv 2008.07127 abs opened |
| garofalo2020pulpnn | doi:10.1098/rsta.2019.0155 | yes | Crossref matched (vol 378, no 2164) |
| capotondi2020cmixnn | doi:10.1109/TCSII.2020.2983648 | yes | Crossref matched (vol 67, no 5, pp 871-875) |
| scherer2024deeploy | doi:10.1109/TCAD.2024.3443718 | yes | Crossref matched vol 43 no 11 pp 4009-4020 (resolves UNVERIFIED comment); arXiv 2408.04413 abs opened |
| hymel2022edgeimpulse | https://arxiv.org/abs/2212.03332 | yes | abs + PDF read; arXiv preprint, no venue listed on abs page |
| carnelos2024microflow | doi:10.1016/j.iot.2025.101498 | yes | Crossref matched (Internet of Things vol 30, art. 101498, 2025-03; resolves UNVERIFIED comment); arXiv 2409.19432 abs + PDF read |
| liu2022microtvmaot | https://arxiv.org/abs/2304.04842 | yes | abs + PDF read |
| rotem2018glow | https://arxiv.org/abs/1805.00907 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| liu2022tinyiree | doi:10.1109/MM.2022.3178068 | yes | Crossref matched vol 42 no 5 pp 9-16 (resolves UNVERIFIED comment) |
| lin2023tinymlprogress | doi:10.1109/MCAS.2023.3302182 | yes | Crossref matched vol 23 no 3 pp 8-34 |
| kahn2022flashlight | https://arxiv.org/abs/2201.12465 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed; PMLR page range not checked |
| karpathy2020micrograd | https://github.com/karpathy/micrograd | yes | repo page opened |
| karpathy2024llmc | https://github.com/karpathy/llm.c | yes | repo page opened |
| tinygrad | https://github.com/tinygrad/tinygrad | yes | repo page opened |
| buchsbaum2003opt | doi:10.1145/780542.780624 | yes | Crossref matched (STOC 2003 pp 556-564) |
| kierstead1988firstfit | doi:10.1137/0401048 | yes | doi found via Crossref title search; title/journal/year 1988 matched |
| kierstead2016firstfit | doi:10.1016/j.ejc.2015.05.015 | yes | doi found via Crossref title search; title/journal/year 2016 matched |
| ahn2020ordering | https://arxiv.org/abs/2003.02369 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| liberis2019reordering | https://arxiv.org/abs/1910.05110 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| steiner2023model | https://proceedings.mlr.press/v202/steiner23a.html | yes | PMLR v202 page opened: pp 32618-32632 |
| maas2023telamalloc | doi:10.1145/3567955.3567961 | yes | Crossref matched (ASPLOS vol 1, pp 123-137; Crossref year 2022 online, ASPLOS 2023) |
| moffitt2023minimalloc | doi:10.1145/3623278.3624752 | yes | Crossref matched (ASPLOS vol 4, pp 238-252) |
| tvmusmp | https://github.com/apache/tvm/pull/9704 | yes | PR page opened; merged 2022-01-14 matches |
| tflitequantspec | https://developers.google.com/edge/litert/models/quantization_spec | yes | page opened (ai.google.dev URL in bib 301-redirects here); int8 symmetric per-axis weights confirmed |
| gemmlowp | https://github.com/google/gemmlowp | yes | repo opened; doc/quantization.md exists (opened) |
| nagel2021whitepaper | https://arxiv.org/abs/2106.08295 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| gholami2021survey | https://arxiv.org/abs/2103.13630 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| nagel2020adaround | https://arxiv.org/abs/2004.10568 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| nagel2019dfq | https://arxiv.org/abs/1906.04721 | yes | arXiv metadata matched; jref ICCV 2019 |
| banner2019post | https://arxiv.org/abs/1810.05723 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| migacz2017tensorrt | none | no | COULD NOT LOCATE a retrievable copy: searches found nothing; the on-demand.gputechconf.com .../s7310-8-bit-inference-with-tensorrt.pdf URL returned HTTP 200 but the body was not a PDF, so I did not verify it is this talk. No url added. |
| wu2020integer | https://arxiv.org/abs/2004.09602 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| sheng2018quantfriendly | https://arxiv.org/abs/1803.08607 | yes | arXiv metadata matched; arXiv record links EMC2 2018 (doi 10.1109/EMC2.2018.00011), publisher page not opened |
| banbury2021mlperftiny | https://arxiv.org/abs/2106.07597 | yes | abs + PDF read; the abs page lists no venue, so 'NeurIPS 2021 D&B' in the bib is not confirmed by what I opened |
| mlperftinyrules | https://github.com/mlcommons/tiny | yes | repo + benchmark/README + MLPerfTiny_Rules.adoc (v1.2) opened |
| vankempen2023mlonmcu | doi:10.1145/3615338.3618128 | yes | Crossref matched (CODAI 2023 pp 32-36); arXiv 2306.08951 PDF read |
| hasanpour2025edgemark | doi:10.1016/j.sysarc.2025.103488 | yes | Crossref matched vol 167 art. 103488 (resolves UNVERIFIED comment) |
| hoefler2015scientific | doi:10.1145/2807591.2807644 | yes | Crossref matched (SC'15, pp 1-12) |
| chhetri2026rp2040 | https://arxiv.org/abs/2603.19340 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed; arXiv record carries a Zenodo doi 10.5281/zenodo.19393777 |
| liu2023nnsmith | doi:10.1145/3575693.3575707 | yes | Crossref matched (ASPLOS vol 2, pp 530-543) |
| liu2022tzer | doi:10.1145/3527317 | yes | Crossref matched (PACMPL 6 OOPSLA1) |
| lin2023deepdiffer | doi:10.1109/QRS60937.2023.00066 | yes | Crossref matched pp 616-627 (resolves UNVERIFIED doi comment) |
| rpi2024tflm | https://www.raspberrypi.com/news/a-big-bang-update-for-tensorflow-lite-for-microcontrollers/ | yes | article opened: person detection 824 -> 588 ms via dual-core CMSIS-NN Conv2D |
| tflmc | https://github.com/cpetig/tflite_micro_compiler | yes | README opened; no numbers on page |
| shin2026int8portable | https://arxiv.org/abs/2609.16085 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| chen2026deterministic | https://arxiv.org/abs/2609.00363 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| tf104605 | https://github.com/tensorflow/tensorflow/issues/104605 | yes | issue opened: opened 2025-11-17, closed 2026-06-17 |
| acmbadging | none | no | https://www.acm.org/publications/policies/artifact-review-and-badging-current returned HTTP 403 to my fetch; a search result lists that URL as the current-version page. Existence NOT verified by opening. Entry already carries a \url{} in howpublished; no field added. |
| pineau2021reproducibility | https://jmlr.org/papers/v22/20-303.html | yes | JMLR page opened: vol 22 no 164 pp 1-20 |
| bouthillier2021variance | https://arxiv.org/abs/2103.03098 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| picard2021seed | https://arxiv.org/abs/2109.08203 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| jordan2024variance | https://arxiv.org/abs/2304.01910 | yes | arXiv metadata matched; ICLR 2024 venue not confirmed (OpenReview page was a bot-check screen) |
| heliacoretester215 | https://github.com/AmbiqAI/helia-core-tester/issues/215 | yes | issue opened: opened 2026-09-26, closed 2026-09-27, fix PR #219 |
| chen2026integeralibi | https://arxiv.org/abs/2608.13756 | yes | arXiv metadata matched; venue/pages in bib not independently confirmed |
| rp2040datasheet (NEW) | https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf | yes | PDF read (build 3184e62-clean): timer 4.6, SysTick 2.4.5.1.1, SRAM 2.6.2, XIP cache 2.6.3.1 |
| esp32s3trm (NEW) | https://www.espressif.com/sites/default/files/documentation/esp32-s3_technical_reference_manual_en.pdf | yes | PDF read: SYSTIMER ch. 11, cache 4.3.3.2; no CCOUNT in TRM |
| espidf_cpu (NEW) | https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-reference/system/misc_system_api.html | yes | page opened; cycle count increments every CPU clock cycle |
| espidf_esptimer (NEW) | https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-reference/system/esp_timer.html | yes | page opened; 1 us resolution |
| keil_dwt (NEW) | https://www.keil.com/support/docs/3999.htm | yes | page opened; Arm Cortex-M0+ TRM (ddi0484) page returned no content, so primary Arm statement not read; no year given in entry (not captured) |
| cmsisnn_gh (NEW) | https://github.com/ARM-software/CMSIS-NN | yes | README opened: pure C fallback for cores without DSP |
| tinyenginegh (NEW) | https://github.com/mit-han-lab/tinyengine | yes | README opened (vendor-reported STM32H743 table) |
| edgeimpulse_eon (NEW) | https://edgeimpulse.com/blog/introducing-eon | yes | blog opened (vendor-reported); no year given in entry (not captured); docs page https://docs.edgeimpulse.com/studio/projects/deployment/eon-compiler also opened |
| eembc_energyrunner (NEW) | https://www.eembc.org/energyrunner/ | yes | page opened; lists LPM01A, Joulescope JS110, Keysight N6705; does not mention MLPerf Tiny |
| mlperftinyrulesadoc (NEW) | https://raw.githubusercontent.com/mlcommons/tiny/master/benchmark/MLPerfTiny_Rules.adoc | yes | file opened via raw URL; no year given in entry |
