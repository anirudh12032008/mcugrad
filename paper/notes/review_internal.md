# Internal adversarial review of `paper/main.tex` (tree at `543bc18`, 2026-10-03)

Two simulated reviewers, written to be as hostile as a real program committee and no more. Every
number below was read from `paper/tables/numbers.tex` (macro named), `paper/tables/*.tex`,
`results/*.csv`, `results/logs/`, `results/sizes/` or `results/notes/`; the source sits beside it.
"(derived)" marks simple arithmetic on such numbers. Line numbers refer to `paper/main.tex`.
Earlier review: `paper/notes/REVIEW.md` (tree `ea719dc`); items it raised that are now fixed are
not repeated.

---

## Reviewer 1: systems / compilers (CGO, LCTES, DATE)

### Summary
The paper presents mcugrad, a stdlib-only Python framework that trains small CNNs, lowers them
through a five-pass IR, plans a static arena, quantizes post-training to TFLite's int8 scheme and
emits one freestanding C99 file. Each stage is checked against the previous one. The headline
result is that deriving requantization multipliers from float64 instead of float32 scales changes
`\ScaleRndTrainedMultsDiffPct`=99.1% of multipliers in the trained graphs and, on the CIFAR-10
MobileNet, `\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff`=32 of 10,000 images' logits and
`\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips`=2 predicted classes. Footprint is reported from linked
ELFs on RP2040 and ESP32-S3 against TFLM (CMSIS-NN/ESP-NN and reference kernels) and onnx2c;
"performance" is reported only as QEMU instruction counts.

### Strengths
1. Unusually disciplined evidence chain: every scalar is a generated macro, PENDING cells are
   explicit, and the limitations section is candid (L436-458).
2. Root-causing the TFLM disagreement to the multiplier, not a kernel, is careful work
   (`results/notes/tflm_mismatch.md`: rewriting only the multiplier arrays removes all
   differences).
3. Fair-baseline intent is visible: TFLM is built with vendor and with reference kernels on both
   boards, and the paper refuses to read latency into instruction counts (L428-434).
4. Generated C is genuinely freestanding (`-ffreestanding -nostdlib -Werror`, three compilers,
   only libgcc integer helpers, L195-198) and logits are byte-identical under emulation on both
   ISAs (`\EmuRuns`=12 runs, `results/notes/emulation.md`).

### Weaknesses (most serious first)
1. **No timing of any kind on a real core, and the abstract leads with an emulated ratio that the
   paper itself cannot explain.** Abstract (L57): "retires `\EmuRatioMin`--`\EmuRatioMax`$\times$
   fewer instructions" = 2.5-7.5x. The upper end is Xtensa (`\EmuXtRatioMnistCnn`=7.54,
   `\EmuXtRatioCifarMobilenet`=7.55), and L424 says "we have not yet explained why the Xtensa ratio
   is larger". `results/notes/emulation.md` adds that the ratio was 4.22/4.28 before a kernel
   rewrite that cut Xtensa counts 43-44% but ARMv6-M `mnist_cnn` by 0.8%, and that the ESP-IDF
   build is `-O2` while ARM is `-O3`. An unexplained, flag-sensitive number should not be in the
   abstract. Counts also exclude XIP-cache misses, which on the RP2040 hit weight streaming
   (flash-resident `static const` weights) much harder than TFLM's arena-resident tensors.
2. **Baseline choice per metric in the abstract (L54-56).** Flash is compared to TFLM
   (`\FlashModelOnlyRpMnistCnn`=52 vs `\FlashModelOnlyRpTflmMnistCnn`=172 KB), RAM to onnx2c
   (`\StaticRamRpMnistCnn`=23 vs `\StaticRamRpOnnxTwocMnistCnn`=95 KB). Each metric picks the
   weaker baseline. The omitted pairs are close: flash vs onnx2c 52 vs
   `\FlashModelOnlyRpOnnxTwocMnistCnn`=56 KB, RAM vs right-sized TFLM 23 vs
   `\StaticRamRpTflmMnistCnnTightArena`=28 KB. The onnx2c RAM figure is for a float32 QDQ build
   (L373-379), so it is not an int8 baseline at all.
3. **"Model-only flash" is mostly not model, and the paper's own limitation is stale.** L449:
   "Model-only flash is derived by subtraction rather than from a linker map." A linker map now
   exists (`results/sizes/LINKMAP.md`): the subtraction is exact (delta 0 B on every link), but
   the figure includes the whole platform. RP2040 `mnist_cnn`: mcugrad platform 38,708 B vs TFLM
   81,244 B; model+runtime 14,404 B vs 95,124 B (TFLM-CMSIS) and 73,384 B (TFLM-ref). So roughly a
   third of the 52-vs-172 KB gap is harness/C++ platform, not interpreter (derived: platform
   difference 42,536 of a 123,256 B total difference). On ESP32-S3 "model-only" `mnist_cnn` is
   200 KB of which 193,314 B is ESP-IDF platform (LINKMAP.md). The table should report
   model+runtime from the map.
4. **Planner contributes nothing measurable and the ablation baseline is a strawman.** All three
   strategies hit the LOAD bound on every graph (`paper/tables/planner_peaks.tex`), so the
   hill-climb (`mcugrad/planner/heuristic.py::hill_climb`) exits before its first iteration. The
   "planner on vs off" ablation (`\PlannerSavingPctMnistCnn`=41.2%, `\PlannerSavingPctCifarMobilenet`
   =69.3%) compares against no buffer reuse at all, which no deployed runtime does; the relevant
   comparator is TFLM's greedy planner, which L175 says mcugrad reimplements. For chain-like CNNs
   LOAD is easy to reach; claiming it "including a residual one" (L177) needs an adversarial graph.
5. **The cross-runtime bit-exactness claim is narrower than written.** L294-296: "agrees with the
   generated C on every logit of every image of both models". The TFLM comparison covers the
   emitted subsets only (1,000 MNIST and 400 CIFAR images, `results/MILESTONE_6.md` compare lines;
   `\HostTflmAccCifarMobilenet`=83.25 is 333/400), uses TFLM reference kernels on the host, and
   never exercises `ADD` (ResNet-8 is never exported or compared; `tflm_mismatch.md` L325 says
   `add`/`softmax` float32-scale behaviour is unmeasured). Whether CMSIS-NN/ESP-NN TFLM builds are
   bit-exact with reference TFLM (and hence with mcugrad) is untested; QEMU ran `tflm_ref` only.
6. **Generality.** Two deployed models (9,122 and 38,602 parameters, `\ParamsMnistCnn`,
   `\ParamsCifarMobilenet`), static shapes, one input, CNN ops only. ResNet-8, the one
   MLPerf-shaped model, is trained but never quantized, emitted, sized or compared; it appears only
   in the planner table and as untrained controls.
7. **The differential-testing story undersells itself and the limitation is stale.** L447-448
   calls bit-exactness "a two-implementation differential test, far from NNSmith-style fuzzing",
   but `results/fuzz_codegen.csv` has 1,000 random-model seeds, all `ok`, 0 mismatched inputs of
   8,000 (`results/notes/fuzz_codegen.md`). It is still sim-vs-C (both mcugrad), not vs TFLM, which
   should be said.
8. **Scalar kernels vs vendor kernels.** Latency against TFLM-CMSIS-NN will conflate kernel
   quality with interpreter overhead (acknowledged L440). The reference-kernel build separates
   them for instruction counts but not for flash-resident weight streaming.
9. Minor: author block still reads "TODO Affiliation" (L40); `\EmuRatioMin`--`\EmuRatioMax` mixes
   ISAs that L429 says are "not comparable across ISAs".

### Questions to the authors (systems)
1. Why does the abstract quote a 2.5-7.5x range across two ISAs whose counts you say are not
   comparable, when the upper end is unexplained?
2. What changes in the Xtensa ratio if the ESP-IDF app is built `-O3` (or the ARM image `-O2`)?
3. The kernel rewrite cut Xtensa counts 43-44% but ARMv6-M `mnist_cnn` 0.8%
   (`emulation.md`). Was it tuned while watching the Xtensa count? Is TFLM-ref's Xtensa count
   inflated by something specific (e.g. 64-bit multiply helpers, `-O2` of the TFLM library)?
4. Run the existing `tflm` (CMSIS-NN) RP2040 ELF under the same Cortex-M0 QEMU: CMSIS-NN's M0
   path has no DSP instructions. What is the count, and is it bit-exact with TFLM-ref?
5. How do you expect XIP-cache behaviour (16 KB cache, weights in flash) to change the ranking
   relative to instruction counts? Would copying weights to SRAM be feasible for `cifar_mobilenet`?
6. Which flash figure should a reader use: subtraction (`tab:device`) or LINKMAP model+runtime?
   Why does the paper still say no linker map exists?
7. What share of the RP2040 flash gap is the C++ runtime and `tflm_main.cc` harness rather than
   the interpreter? (LINKMAP: platform 81,244 vs 38,708 B.)
8. Why is RAM compared to onnx2c in the abstract but flash to TFLM? Give all four pairs.
9. Is onnx2c in QDQ/float form a meaningful baseline for an int8 compiler? Did you try
   onnx2c on a per-tensor, non-depthwise model where `QLinearConv` works?
10. TFLM's host arena is `\HostTflmArenaMnistCnn`=10,368 B vs mcugrad's `\ArenaMnistCnn`=7,840 B.
    How much of that is activations? TFLM can print its memory plan; did you compare placements?
11. Your hill-climb never runs. Why describe it as part of the emitted plan rather than as an
    unused fallback, and why not show one real graph where greedy misses LOAD?
12. Is "planner off" (no reuse) a baseline any real system uses? What does TFLM's planner give on
    your graphs?
13. Does the planner's in-place opportunity (TinyEngine-style) or op reordering matter at these
    sizes, or is LOAD already the binding constraint?
14. The paper's bit-exact TFLM check is on 1,000/400 images. Why not all 10,000 on the host?
15. ResNet-8 has residual `ADD`, whose TFLite requantization uses two input multipliers. Is
    mcugrad bit-exact with TFLM on `ADD`? The exporter already defines `ADD`
    (`bench/tflite_export/export.py`).
16. What prevents emitting ResNet-8 and reporting its flash, RAM and TFLM agreement?
17. Code size scaling: `.text` is `\TextRpMnistCnn`=36 KB vs `\TextRpTflmMnistCnn`=136 KB.
    How does mcugrad's code grow with layer count, given per-layer specialised calls, versus
    TFLM's constant interpreter?
18. Your C uses 64-bit multiplies via `__aeabi_lmul` on the M0+. How many cycles does that helper
    cost per requant, and how does CMSIS-NN avoid or pay it?
19. Is the 1,000-seed fuzz campaign (`results/fuzz_codegen.csv`) also run against TFLM, or only
    against your own simulator?
20. Could the same scale-precision hazard appear inside a single toolchain (e.g. TFLite converter
    vs TFLM) or only across your exporter and TFLM?
21. What is the compile time and generated-source size for `cifar_mobilenet`, and does it matter?
22. Is the stack usage (`emulation.md`: 560-1,656 B) included in your RAM comparison? TFLM's?

### Scores (1-5, 5 best)
| Overall | Confidence | Novelty | Soundness | Reproducibility |
|---|---|---|---|---|
| 2 (weak reject at CGO/LCTES; borderline at a DATE short/WiP track) | 4 | 2 | 3 | 5 |

---

## Reviewer 2: ML / quantization (MLSys, TinyML)

### Summary
A post-training int8 pipeline in TFLite's scheme, with a bit-exact simulator, applied to MNIST
and a small CIFAR-10 MobileNet. The paper's ML-facing claim is that the float precision of scales
before multiplier derivation changes outputs on a small fraction of images without moving
accuracy, so argmax/accuracy agreement is an inadequate acceptance test. Secondary claims:
int8 loses no detectable accuracy, seed spread exceeds quantization effects.

### Strengths
1. Statistical restraint is better than typical TinyML papers: binomial half-widths
   (`\QuantIntPerChannelAccCi`=0.22, `\QuantCifarMobilenetIntPerChannelAccCi`=0.73 pp), seed
   t-intervals, and an explicit refusal to claim per-tensor is free (L340-342).
2. Untrained controls (`\ScaleRndRandinitModels`=18 graphs) separate the mechanism from a lucky
   checkpoint.
3. The point that argmax agreement hides divergence is useful operationally and stated crisply.

### Weaknesses (most serious first)
1. **Novelty of the main finding is thin.** The TFLite format stores scales as float32 (L87-88,
   `\cite{tflitequantspec}`), so "derive multipliers from the scales the consumer will read" is a
   conformance requirement a careful converter author would follow; Chen 2026 already shows scale
   representation decides bit-exactness on GPUs (L143-145). The title calls it "the
   Scale-Precision Rule"; the evidence is 4 trained checkpoints of 2 architectures
   (`\ScaleRndTrainedModels`=8 graphs). The contribution is a quantification, and should be sold
   as one.
2. **The trained part of the scale study is small and skips available checkpoints.** CIFAR seeds
   1 and 2 (`results/weights/cifar10-sgd-s{1,2}.mcg`) and trained ResNet-8
   (`results/weights/cifar10_resnet-sgd-s0.mcg`) exist but are not in Table `tab:scale`. Only 2
   class flips on the trained CIFAR model (`\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips`) and 3
   trained overall (`\ScaleRndTrainedArgmaxFlips`); no interval is given for any rate.
3. **Checkpoint selection on the test set.** L320-322: "keeps the checkpoint with the best accuracy
   on the test split, which also serves as the validation set". `\TrainBestFinalMaxGap`=0.11 pp
   bounds epoch selection only (it comes from ResNet-8: best 86.11 at epoch 38, final 86.00 at
   epoch 40, `results/logs/cifar10_resnet-sgd-s0.jsonl`). It does not cover recipe choices (5 vs 10
   epochs for MNIST, lr, schedule) made while looking at the same numbers. Every int8 accuracy is
   also reported on that same split.
4. **Seed analysis is weak and confounded.** n=3 gives `\SeedsCifarOneZeroSgdBestValMean`=83.88
   +/- `\SeedsCifarOneZeroSgdBestValCi`=1.33 (t-interval, std 0.54); with t at 2 degrees of freedom
   the interval is nearly uninformative. Seeds 1 and 2 were resumed once with momentum reset
   (footnote, L315-319) while seed 0 was not, so the spread mixes seed and procedure. The deployed
   seed is the lowest (`\SeedsCifarOneZeroSgdBestValMin`=83.34); the paper spins this as "not a
   favourable draw", but it also means every reported CIFAR number is for the worst checkpoint.
5. **ResNet-8 at 86.11% invites an MLPerf Tiny comparison it cannot support.** The model has
   "the topology of MLPerf Tiny's image-classification reference" (L204-205) and
   `\TrainCifarOneZeroResnetSgdSZeroBestVal`=86.11 sits just above that benchmark's 85% quality
   target (literature figure, `paper/notes/research_planner_quant.md:170`). But it is fp32, single
   seed, test-selected, resumed twice with momentum reset, and never quantized; MLPerf's target is
   for the submitted (deployed) model. Either quantize it and report int8, or say explicitly that
   no MLPerf claim is made.
6. **No QAT, one calibrator, tiny models.** Global min/max on `\QuantCalibN`=512 images is the
   weakest standard calibrator; with 16-128 channels the paper cannot observe any regime where
   int8 hurts, so "loses no accuracy" (L340) is uninformative about the method. MobileNet at
   32x32 input with 6 blocks is far from the ImageNet MobileNet where per-tensor collapse is known.
7. **Unpaired, under-powered accuracy differences stated causally.** L401-402: "Accuracy drops by
   `\CodegenMnistCnnNofuseAccDrop`=0.10 and `\CodegenCifarMobilenetNofuseAccDrop`=0.20 pp from the
   extra rounding" on n=`\CodegenMnistCnnNofuseN`=1,000, i.e. one and two images (derived).
   `results/MILESTONE_5.md` itself puts the binomial standard error at n=1,000, p=0.83 at 1.2 pp.
   The same applies to per-tensor scoring above per-channel on CIFAR (83.21 vs 83.08,
   `tab:quant`). Per-image predictions (for McNemar) are not recorded (`MILESTONE_5.md`).
8. **Inconsistent denominators confuse readers.** int8 accuracy is reported on 10,000 images
   (`tab:quant`: 98.69/83.08), bit-exactness on 1,000 (`\BitexactCifarMobilenetN`), TFLM agreement
   on 1,000/400 (`\HostTflmAccMnistCnn`=98.20, `\HostTflmAccCifarMobilenet`=83.25), emulation on
   1,000/400, scale-study controls on 1,000. The text does not always say which.
9. Minor: "Re-running every bench after the fix changed ... no reported accuracy" (L297-298) sits
   beside a table with a +0.01 pp delta for `cifar10-sgd-s0-nofuse`; clarify that the sentence
   refers to the emitted artifacts.

### Questions to the authors (ML / quantization)
1. Is the float64-vs-float32 finding anything more than "follow the TFLite spec"? Which shipping
   converters or runtimes actually keep float64 scales today?
2. Would the effect exist under single-rounding requantization (`TFLITE_SINGLE_ROUNDING`) or
   CMSIS-NN's requant, and with what frequency?
3. Why are CIFAR seeds 1-2 and ResNet-8 absent from `tab:scale` when their weights are committed?
4. Give a confidence interval for the per-image divergence rate (e.g. 32/10,000) and the flip rate.
5. Is divergence concentrated on low-margin images? Report the top-1/top-2 logit margin of the 32
   divergent images versus the rest.
6. Does divergence grow with depth or number of requant steps? Unfused has 3x the steps and 133 vs
   32 images (`\ScaleRndCifarOneZeroSgdSZeroNofuseImagesLogitDiff`); is that a trend or two points?
7. Why does the deployed `mnist_cnn` show zero differing logits while all 34 multipliers differ
   (`\ScaleRndMnistSgdSZeroMultsDiff`)? Is that a property of the narrow logit range?
8. With test-split checkpoint selection, how do the headline accuracies change if you report the
   final epoch instead of the best?
9. Why should we trust a t-interval at n=3? Report min/max and individual seeds instead.
10. Seeds 1-2 were resumed with momentum reset; seed 0 was not. Is the 0.54 pp std a seed effect or
    a resume effect?
11. Why was the lowest of three seeds deployed? Was seed 0 chosen before the others finished?
12. Is ResNet-8 at 86.11% comparable to MLPerf Tiny's 85% target, given fp32, single seed,
    test-selected, resumed twice?
13. Why no QAT? Would QAT change which scales are produced and hence the frequency of the hazard?
14. How sensitive are the conclusions to the calibrator (percentile, MSE, KL)? Different
    calibrators give different scales, hence different rounding-boundary hits.
15. MobileNet at 32x32: how many depthwise layers operate at 4x4 or smaller, and does that make
    the model unrepresentative of real MobileNet deployments?
16. Per-tensor scored above per-channel on CIFAR. Do you claim anything from that, and can a
    paired test on per-image predictions resolve it?
17. The unfused accuracy "drop" is one and two images. Is it real?
18. Why are calibration images drawn from the training set while divergence is measured on test?
    Does calibration-set choice change the multiplier set materially?
19. Would the hazard matter for safety certification (a deployed program differing from the
    validated one) more than for accuracy? Can you show a practical case?
20. Are float32-rounded scales also what PyTorch's quantized backends or ONNX Runtime use when
    consuming QDQ models, i.e. does the rule generalise beyond TFLite consumers?
21. What is the accuracy of the int8 ResNet-8 and is it bit-exact with TFLM?
22. Is there any accuracy-relevant regime (larger model, harder dataset) where you expect the
    hazard to move accuracy, or is it purely an equivalence issue?

### Scores (1-5, 5 best)
| Overall | Confidence | Novelty | Soundness | Reproducibility |
|---|---|---|---|---|
| 2 (weak reject at MLSys; accept-able as a TinyML workshop paper after fixes 1-6 below) | 4 | 2 | 3 | 4 |

---

## Fixes ranked by impact / effort

Effort: S = minutes of editing, M = an hour or two, L = hours of compute. All edits to tables or
macros go through `bench/make_tables.py` (shared, append-only), never typed into `main.tex`.

| # | Impact | Effort | Fix |
|---|---|---|---|
| 1 | High | S | **Abstract baselines (W1.2).** Replace L54-58 with symmetric figures: "52 KB flash vs 172 (TFLM) and 56 (onnx2c); 23 KB static RAM vs 28 (TFLM, right-sized arena) and 95 (onnx2c, float QDQ)". Use the macros `\FlashModelOnlyRpOnnxTwocMnistCnn`, `\StaticRamRpTflmMnistCnnTightArena`. |
| 2 | High | S | **Drop the Xtensa ratio from the abstract (W1.1).** Quote ARMv6-M only: `\EmuArmRatioMnistCnn`--`\EmuArmRatioCifarMobilenet` (2.54-2.70x), "TFLM with reference kernels, QEMU, not latency". Keep Xtensa in Sec. V-E with the -O2/-O3 caveat. |
| 3 | High | S+M | **Linker-map flash (W1.3).** Delete "derived by subtraction rather than from a linker map" (L449); add one sentence citing `results/sizes/LINKMAP.md` (subtraction exact; platform share). Add `make_tables.py` macros for the map's model+runtime column and report it beside model-only flash (RP2040 `mnist_cnn` 14,404 vs 95,124 B). |
| 4 | High | S | **Fuzzing (W1.7).** Replace "far from NNSmith-style fuzzing" with: 1,000 random-CNN seeds, 0 mismatched inputs of 8,000, sim vs C only, still not vs TFLM (`results/notes/fuzz_codegen.md`). Needs a `make_tables.py` macro from `results/fuzz_codegen.csv`. |
| 5 | High | L | **Extend `tab:scale` with the committed checkpoints (W2.2).** `python3 bench/bench_scale_rounding.py --weights results/weights/cifar10-sgd-s1.mcg results/weights/cifar10-sgd-s2.mcg results/weights/cifar10_resnet-sgd-s0.mcg --fusion both` (the script prints seconds per row; the 10,000-image trained rows dominate). Moves trained coverage from 4 to 7 checkpoints and 2 to 3 architectures, and puts residual `ADD` in a trained graph. |
| 6 | High | L | **ResNet-8 end to end (W1.5, W1.6, W2.5).** Quantize, emit, host bit-exact, export to TFLite, `compare_tflm_host.py`, cross-build for both boards. Gives the first TFLM check of `ADD`, an int8 accuracy for the MLPerf-shaped model, and a third device row. If any step needs a new model key, that is a small bench change, not a new feature. |
| 7 | Med | L | **CMSIS-NN under QEMU (W1.1, W1.5, W1.8).** Run the existing RP2040 `tflm` (CMSIS-NN) image under `bench/run_emulated.py`'s Cortex-M0 machine. Yields an instruction count against the vendor-kernel build and tests whether CMSIS-NN TFLM is logit-identical to TFLM-ref (an extra bit-exactness data point, or a second portability finding). |
| 8 | Med | S | **Bit-exactness wording (W1.5, W2.8).** L294-296: "on every logit of the 1,000 MNIST and 400 CIFAR-10 images compiled into the firmware". State n beside every accuracy. |
| 9 | Med | S | **Unfused accuracy (W2.7).** L401-402: "accuracy differs by one and two of 1,000 images, below what this n resolves". |
| 10 | Med | S | **Test-set selection (W2.3).** Report final-epoch accuracy as primary (already in `results/train_curves.csv` / logs) and best-epoch as secondary; add "recipes were not tuned on a held-out split" to Limitations. Zero compute. |
| 11 | Med | S | **ResNet-8 framing (W2.5).** Add "fp32, single seed, test-selected; we make no MLPerf Tiny quality claim" next to `\TrainCifarOneZeroResnetSgdSZeroBestVal`, unless fix 6 lands. |
| 12 | Med | M | **Per-image predictions + McNemar (W2.7).** Make `bench_quant.py` / `bench_codegen.py` write per-image argmax so fp32-vs-int8, per-channel-vs-per-tensor and fused-vs-unfused become paired tests. |
| 13 | Med | S | **Retitle / reframe novelty (W2.1).** E.g. "...and a Measurement of Scale Precision in Cross-Runtime Int8 Bit-Exactness". Say "a conformance requirement implied by the TFLite format, quantified" instead of "rule" in the intro. |
| 14 | Med | M | **Planner section (W1.4).** Either cut the hill-climb from Sec. III (say "greedy reaches LOAD on all graphs, so no refinement runs") or add one graph where greedy misses LOAD. Compare against TFLM's printed plan for activation bytes, not against "no planner". |
| 15 | Low | S | Seeds: list per-seed values (`\TrainCifarOneZeroSgdS{Zero,One,Two}BestVal` = 83.34/84.41/83.90) next to the t-interval and mention that s1/s2 were resumed and s0 was not. |
| 16 | Low | S | Author block "TODO Affiliation" (L40). |
| 17 | Low | M | Explain or bound the Xtensa ratio: rebuild ESP-IDF app at `-O3` and re-run `make emu` for the 4 Xtensa rows. |

Cheapest high-value bundle before submission: fixes 1-4, 8-11, 13, 16 (all text or a macro,
under a day), then 5 (one overnight run). Fixes 6-7 are the ones a CGO/LCTES committee would
most likely ask for in a rebuttal.
