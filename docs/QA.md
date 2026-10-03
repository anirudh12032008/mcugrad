# mcugrad: questions you will be asked, and honest answers

Companion to `paper/main.tex` and `docs/EXPLAINER.md`. EXPLAINER Section 6 already answers 25
reviewer questions (no device latency, QEMU counts vs latency, "the bug was in your own
quantizer", flash includes the test set, TFLM arena capacity, scalar vs CMSIS-NN, onnx2c fairness,
"you wrote both sides", 400-image test set, test-set selection, and more). This file does not
repeat them; where a question here touches one, it points there and adds what changed since.

**Number rule.** Every number is from `paper/tables/numbers.tex` (macro in backticks),
`paper/tables/*.tex`, `results/*.csv`, `results/logs/`, `results/sizes/` or `results/notes/`, with
the source beside it. "(derived)" marks arithmetic on such numbers. If EXPLAINER and
`numbers.tex` disagree, `numbers.tex` wins. Volatile numbers below carry an invisible
`<!-- macro:NAME -->VALUE` annotation and `python3 bench/check_doc_numbers.py` (`make check-docs`, run by
`make lint`) fails on drift. Today the QEMU range is <!-- macro:EmuRatioMin -->3.1-<!-- macro:EmuRatioMax -->8.4x
(`\EmuRatioMin`, `\EmuRatioMax`; the Xtensa end is `-O2` vs `-O3` and caveated) and the best-minus-final
bound is <!-- macro:TrainBestFinalMaxGap -->0.11 pp (`\TrainBestFinalMaxGap`). Paper line numbers are not cited here
because the paper keeps being revised; section names are.

**Demo commands** run from the repo root. Commands marked *(writes results/)* rewrite a committed
CSV; run them in a scratch worktree or `git checkout results/` afterwards.

Adversarial companion: `paper/notes/review_internal.md` (two simulated reviewers, ranked fixes).

---

## A. Professor / viva: fundamentals

**A1. What is the one-sentence contribution?**
A measurement: deriving int8 requantization multipliers from float64 instead of float32 scales
changes `\ScaleRndTrainedMultsDiffPct`=99.1% of multipliers in the trained graphs and, on the
CIFAR-10 MobileNet, the logits of `\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff`=32 of 10,000 test
images and 2 predicted classes, with accuracy unchanged. It was found by a train-to-C99 pipeline
built so that every stage has a differential oracle. Rounding every scale to float32 first makes
the generated C agree with TFLM on every logit tested.

**A2. Why would two programs running the same integer kernels disagree at all?**
Because the integer program is not fully determined by the weights: each layer also carries a Q31
multiplier and shift derived from real scales, `M = s_x s_w / s_y`. If one side computes `M` from
float64 scales and the other from float32 scales, `M` differs by at most
`\ScaleRndTrainedMaxRelMult`=1.2e-7 relative. That flips a rounded output only when the product
lands within that distance of a .5 boundary. The worked example is in
`results/notes/tflm_mismatch.md` (6463.499949 vs 6463.500032).
*Demo:* `sed -n 110,140p results/notes/tflm_mismatch.md`

**A3. What is "double rounding" in TFLite requantization?**
TFLite's default path first does a saturating rounding doubling high multiply (SRDHM) of the int32
accumulator by the Q31 multiplier, then a rounding right shift (RDBPOT). Each step rounds, so a
value can straddle a boundary twice. `tflm_mismatch.md` shows the differing element doing exactly
that. The rule is only claimed for this path.

**A4. Why is argmax agreement a bad acceptance test for a port?**
Most divergent images keep their class: on CIFAR, 32 images differ but only 2 flip
(`\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips`), and accuracy does not move because flips cancel.
The first host comparison with TFLM passed argmax on every image and still disagreed on 13 logits
(`tflm_mismatch.md`). A port that is "accurate" can still be a different program from the one you
validated.

**A5. What does each stage get checked against?**
Gradients by float64 finite differences (`tests/test_grad_*.py`); each IR pass by a reference
interpreter against eager fp32 (`paper/tables/ir_passes.tex`); the generated C byte-for-byte
against the bit-exact simulator (`paper/tables/host_bitexact.tex`, 0 mismatches); the simulator
and C against TFLM through a hand-written flatbuffer exporter (`results/MILESTONE_8.md`).
*Demo:* `make test`

**A6. Why is the trace bit-identical to eager but the passes are not?**
Tracing records the same operations in the same order, so `\IrMnistCnnTracedMaxRelErr`=0.
BatchNorm folding and fusion reassociate float arithmetic, which changes last bits: max relative
logit error `\IrMnistCnnDceMaxRelErr`=7.2e-4 and `\IrCifarMobilenetDceMaxRelErr`=1.4e-4, with every
argmax kept (`paper/tables/ir_passes.tex`).

**A7. What does the memory planner do, in one paragraph?**
Liveness gives every intermediate tensor an interval of operator indices. Placement is
size-descending first-fit (TFLM's strategy), and a hill-climb over placement order would refine it,
stopping at the LOAD bound, the maximum over time of total live bytes
(`mcugrad/planner/heuristic.py`). Greedy already hits LOAD on every graph here
(`paper/tables/planner_peaks.tex`), so the hill-climb never iterates.
*Demo:* `pytest -q tests/test_planner.py`

**A8. Why can't a planner go below LOAD?**
At the moment of peak liveness all those tensors must exist simultaneously in disjoint bytes, so
any placement needs at least their sum. Going lower requires changing the schedule (reordering) or
operator semantics (in-place, patch-based), which mcugrad does not do.

**A9. What does BatchNorm folding compute?**
`w' = w*gamma/sqrt(var+eps)` and `b' = beta + (b - mu)*gamma/sqrt(var+eps)` folded into the
preceding conv or matmul, which removes the BN node at inference. It is exact in
real arithmetic and changes only float last bits in practice (A6).

**A10. Why per-channel weights and per-tensor activations?**
It is TFLite's scheme: symmetric per-channel weight scales track the per-filter range, which
matters when BN spreads ranges, while per-tensor asymmetric activations keep the kernel's inner
loop cheap. Here per-tensor weights were not worse (`tab:quant`: 83.21 vs 83.08 on CIFAR), which
the paper does not generalise.

**A11. Why is the int32 bias at scale `s_x * s_w`?**
So it can be added directly to the int32 accumulator of `x_q * w_q` products, which already sit at
that scale; no extra multiply is needed before requantization.

**A12. What is the "bit-exact simulator" and why is its accuracy the C's accuracy?**
`mcugrad/quant/sim.py` executes the same integer arithmetic the emitted C performs, and on the
host it can call the very C kernels (`int8ops.load_c()`). The C matches it on every emitted
image (`\BitexactMnistCnnMismatch`=0 of 1,000, `\BitexactCifarMobilenetMismatch`=0 of 1,000), so the
simulator's 10,000-image accuracy is strong evidence, not proof, of the artifact's accuracy on the host:
agreement was tested on those 1,000 images per model and on the fuzz corpus, not exhaustively.

**A13. What does the generated C file contain?**
`static const` weights and requant tables, one static `int8_t` arena at planner offsets, and a
straight-line `model_run()` calling fused kernels with compile-time shapes. It includes only
`stdint.h`/`stddef.h`, has no malloc or VLA, and never links libm.
*Demo:* `bash bench/check_generated_c.sh`

**A14. Why does the C need libgcc at all?**
The requant step multiplies two 32-bit values into 64 bits and shifts; on a Cortex-M0+ that is a
helper call (`__aeabi_lmul`, `__aeabi_llsl`), and shape arithmetic uses a divide helper because the
core has no divide instruction. EXPLAINER Q21 lists the exact symbols.

**A15. What is the RP2040 and why is it a hard target?**
A Cortex-M0+ with 264 KB SRAM and 2 MB flash on the Pico, no hardware divide, SIMD or DWT cycle
counter. Weights live in flash read through an XIP cache, so code size and
memory traffic matter more than on larger cores.

**A16. Why did you write your own autograd instead of using PyTorch?**
Project rule (core is stdlib + own C kernels) and the paper's thesis: one codebase lets every
stage be tested against the previous one. EXPLAINER Q16 has the long answer. The cost is real:
CIFAR-10 MobileNet took `\TrainCifarOneZeroSgdSZeroWallHours`=<!-- macro:TrainCifarOneZeroSgdSZeroWallHours -->42.3 h, ResNet-8
`\TrainCifarOneZeroResnetSgdSZeroWallHours`=<!-- macro:TrainCifarOneZeroResnetSgdSZeroWallHours -->101.7 h, on a shared machine. The fp32
training kernels have since been given bit-identical fast paths (`bench/profile_train.py`,
`tests/test_train_bitexact.py`), so a re-run is faster with the same numbers; no committed CSV records the
speed-up, so quote none.

**A17. What is QEMU telling you, and what not?**
That the cross-compiled images produce logits byte-identical to the host on ARMv6-M and Xtensa
(`\EmuRuns`=12 runs), and a deterministic instruction count. Not latency: no flash wait states,
XIP cache or pipeline model.
*Demo:* `make emu` (needs the pico-tflmicro path and both QEMUs; see `results/notes/emulation.md`)

**A18. What is MLPerf Tiny's role in the paper?**
Two things only: the latency protocol the firmware harness implements (median of runs), and the
ResNet-8 topology. No MLPerf Tiny result is claimed.

---

## B. Committee: rigor and statistics

**B1. Your CIFAR seed interval is 83.88 +/- 1.33 from three seeds. Is that meaningful?**
Barely. With n=3 the t critical value is large, so the 95% interval (`\SeedsCifarOneZeroSgdBestValCi`
=1.33) is wide even though the std is `\SeedsCifarOneZeroSgdBestValStd`=0.54 pp. Better to show
the three values: 83.34, 84.41, 83.90 (`\TrainCifarOneZeroSgdS{Zero,One,Two}BestVal`). The only use
the paper makes of it is "seed spread exceeds every quantization difference", which holds either way.

**B2. Isn't selecting the best epoch on the test set cheating?**
It biases upward, and the paper says the test split is the validation split. The epoch
selection bias is bounded: best minus final is at most `\TrainBestFinalMaxGap`=0.11 pp, the worst
case being ResNet-8 (86.11 at epoch 38, 86.00 at epoch 40, `results/logs/cifar10_resnet-sgd-s0.jsonl`).
What it does not bound is recipe tuning; the honest fix is to report final-epoch numbers as primary.
See EXPLAINER Q25 (updated to the same 0.11).

**B3. Why was the deployed CIFAR seed the worst of three?**
Seed 0 was trained and deployed first; seeds 1 and 2 finished later. It is the minimum
(`\SeedsCifarOneZeroSgdBestValMin`=83.34), so int8 results are not a favourable draw, but they are
also the worst checkpoint. The scale-study result does not depend on accuracy.

**B4. Seeds 1-2 and ResNet-8 were resumed after reboots with momentum reset. Does that taint them?**
It changes their trajectories: each resumed from its best checkpoint with SGD momentum reset to
zero, while the schedule and data order were replayed (paper footnote on resumes; headers in
`results/logs/*.jsonl`). The seed spread therefore mixes seed and procedure, since seed 0 was not
resumed. ResNet-8 discarded and re-ran logged epochs 11-13.
*Demo:* `grep -c '"header"' results/logs/cifar10_resnet-sgd-s0.jsonl` (3 header lines: original + two resumes)

**B5. Is the fp32-to-int8 drop real?**
Not resolvable: MNIST 98.70 vs 98.69, CIFAR 83.34 vs 83.08 (`tab:quant`), both inside the 95%
binomial half-widths `\QuantIntPerChannelAccCi`=0.22 and `\QuantCifarMobilenetIntPerChannelAccCi`
=0.73 pp. The claim is only that no loss is detectable with one seed and one test set.

**B6. The paper says fusion-off "drops" accuracy by 0.10 and 0.20 pp. Real?**
No. That is one and two images out of `\CodegenMnistCnnNofuseN`=1,000 (derived), and
`results/MILESTONE_5.md` puts the binomial standard error at n=1,000, p=0.83 at 1.2 pp. The
sentence should say "differs by", not "drops ... from the extra rounding" (review fix 9).

**B7. Why not a paired McNemar test?**
Because `bench_quant.py` records accuracy counts, not per-image predictions (`MILESTONE_5.md`).
Recording argmax per image is a small change and the right next step.

**B8. How big is the scale-study sample?**
26 graphs (`\ScaleRndAllModels`) and 98,000 image evaluations (`\ScaleRndAllNImages`), but only 8
trained graphs from 4 checkpoints of 2 architectures (`\ScaleRndTrainedModels`); the other 18 are
untrained controls on 1,000 images each. Flips are rare: `\ScaleRndAllArgmaxFlips`=4 in total.

**B9. Give me a rate with uncertainty for "images with a differing logit".**
The point estimates are 0.22% of trained-graph images (`\ScaleRndTrainedImagesDiffPct`) and 0.35% of
control images (`\ScaleRndRandinitImagesDiffPct`). The paper gives no interval; per-model counts
vary from 0 to 133 per 10,000 (`paper/tables/scale_rounding.tex`), so a pooled rate is not very
meaningful. Report per-model counts.

**B10. Why do untrained controls count as evidence?**
They show that the mechanism is about rounding-boundary hits in the integer program, not about a
lucky trained checkpoint: 13 of 18 control graphs show at least one differing logit
(`\ScaleRndRandinitGraphsWithDiff`). They include ResNet-8 with residual adds.

**B11. Do f64 and f32 variants differ in anything besides multipliers?**
0 biases, 0 zero points, 2 int8 weights across all 26 graphs (one weight of one untrained checkpoint,
counted fused and unfused: `\ScaleRndAllWeightsDiff`). EXPLAINER Q5 has the decisive
multiplier-only rewrite.

**B12. How do you know the TFLM build you compare against is really TFLM's arithmetic?**
It is TFLM itself (`libtensorflow-microlite.a`) built from upstream on the host, fed a flatbuffer
written by `bench/tflite_export/`. The exporter's two real bugs (FC and depthwise layouts) were
found by that comparison (`results/MILESTONE_8.md` "Exporter bugs").
*Demo:* `pytest -q tests/test_tflite_export.py`

**B13. How many images back "agrees with TFLM on every logit"?**
1,000 MNIST and 400 CIFAR-10 images, the ones compiled into firmware: 0 differing elements of
10,000 and 4,000 logits (`results/MILESTONE_6.md`, TFLM cross-check lines). The paper now gives
these n beside the claim (`\HostTflmNMnistCnn`, `\HostTflmNCifarMobilenet`).

**B14. Why does host TFLM accuracy (98.20%) differ from your int8 accuracy (98.69%)?**
Different image sets: `\HostTflmAccMnistCnn`=98.20 is on the 1,000 firmware images (982/1000),
`tab:quant`'s 98.69 is on all 10,000. On the same 1,000 images mcugrad also scores 982
(`results/notes/emulation.md`).

**B15. Is the calibration data disjoint from the test set?**
Yes: global min/max over `\QuantCalibN`=512 training images.

**B16. Are all numbers really generated? Show me.**
`bench/make_tables.py` writes `paper/tables/numbers.tex` and the tables from `results/*.csv`; a
missing or incomplete run prints PENDING.
*Demo:* `make -C paper tables && git diff --stat paper/tables`

**B17. Does wall-clock matter for any claim?**
Only "inadequate as a training framework" (the logged hours pre-date the fp32 fast paths; see A16). EXPLAINER Q19: wall times are on a
shared machine and indicative.

---

## C. Conference reviewer

**C1. Isn't this just "follow the TFLite spec"?**
Largely yes, and the paper should say so: the format stores scales as float32, so a converter that
must agree with a `.tflite` consumer has to derive multipliers from float32. What is new is the
measurement (how often, how big, that argmax hides it) and that it is easy to get wrong in a Python
quantizer or with ONNX float64 initializers. Chen 2026 shows the same lever on GPUs.

**C2. Why "Rule" in the title for what is a conformance requirement?**
Fair criticism. A safer title phrase is "a measurement of scale precision"; the internal review
recommends the change (`paper/notes/review_internal.md`, fix 13).

**C3. Your abstract compares flash to TFLM and RAM to onnx2c. Why?**
It picks the weaker baseline per metric. The full picture on RP2040 `mnist_cnn`: flash 52 vs 172
(TFLM) vs 56 KB (onnx2c); static RAM 23 vs 65 (TFLM shipped) vs 28 (TFLM right-sized,
`\StaticRamRpTflmMnistCnnTightArena`) vs 95 KB (onnx2c float QDQ) (`paper/tables/device.tex`). So
vs a right-sized TFLM the RAM win is small; vs onnx2c the flash win is small.

**C4. How much of the flash gap is the interpreter?**
Less than "52 vs 172" suggests. The linker map (`results/sizes/LINKMAP.md`) splits RP2040
`mnist_cnn` into model / runtime / platform: model+runtime is 14,404 B for mcugrad vs 95,124 B for
TFLM-CMSIS and 73,384 B for TFLM-ref, while platform (SDK, libc, harness, C++ runtime) is 38,708 vs
81,244 B. About a third of the total gap is platform (derived).
*Demo:* `sed -n 1,40p results/sizes/LINKMAP.md`

**C5. How is "model-only" flash obtained, and is it a linker-map number?**
The abstract and the footprint section now use the linker-map attribution (model plus runtime). `tab:device`'s
"model-only" column is still ELF total minus the test set, and the map shows that subtraction is exact
(delta 0 B on every link); what it hides is the platform share (C4).

**C6. Is the QEMU ratio range in the abstract defensible?**
The abstract quotes the ARMv6-M range only: `\EmuArmRatioMnistCnn`=<!-- macro:EmuArmRatioMnistCnn -->3.64 and
`\EmuArmRatioCifarMobilenet`=<!-- macro:EmuArmRatioCifarMobilenet -->3.05 fewer instructions than TFLM-ref. The Xtensa
<!-- macro:EmuXtRatioMnistCnn -->8.41/<!-- macro:EmuXtRatioCifarMobilenet -->7.49 is unexplained (paper: "we have not yet explained why"), compares an
`-O2` ESP-IDF image with the `-O3` ARM one (`results/notes/emulation.md`), and moved a lot across kernel
rewrites. `\EmuRatioMin`-`\EmuRatioMax` (<!-- macro:EmuRatioMin -->3.1-<!-- macro:EmuRatioMax -->8.4) spans both ISAs. Lead with ARMv6-M and keep
Xtensa in the body, caveated.

**C7. Why didn't you compare instruction counts against CMSIS-NN?**
Not done; QEMU runs used TFLM reference kernels only. The existing CMSIS-NN RP2040 build has no
ARMv7-M instructions on the M0+ path, so it could likely run under the same QEMU machine; that is
the cheapest extra experiment (review fix 7). EXPLAINER Q13 covers the latency side.

**C8. Your planner reaches LOAD. So does greedy. What is the planner contribution?**
None beyond correctness, and the paper says the meaningful ablation is on vs off. The hill-climb
exits before iterating on every graph (`mcugrad/planner/heuristic.py`). EXPLAINER Q9-Q10.

**C9. "Planner off" means no reuse at all. Who does that?**
Nobody in deployment; it is a bound on what reuse buys (`\PlannerSavingPctCifarMobilenet`=69.3%),
not a comparison with TFLM's planner. TFLM's host arena (`\HostTflmArenaMnistCnn`=10,368 B vs
`\ArenaMnistCnn`=7,840 B) includes metadata, so it is not a planner comparison either.

**C10. What breaks when you go beyond these CNNs?**
Static shapes, one input, one output, CNN ops (conv, depthwise, pools, add, FC, pad, reshape,
transpose, softmax). No RNNs, attention, dynamic shapes or int16 activations. The 1,000-seed fuzz
(`results/notes/fuzz_codegen.md`) covers random CNNs within that op set, nothing outside it.

**C11. Was the residual ADD ever checked against TFLM?**
No. ResNet-8 appears as a trained fp32 model, in the planner table and as untrained controls in the
scale study; it was never exported or compared with TFLM. `tflm_mismatch.md` notes that `add` and
`softmax` float32-scale behaviour is argued from TFLite source, not measured.

**C12. Is your fuzzing NNSmith-style?**
Smaller in scope but real: 1,000 random-CNN seeds through the whole pipeline, all `ok`, 0
mismatched inputs of 8,000 (`results/fuzz_codegen.csv`). It checks the C against mcugrad's own
simulator, not TFLM. The paper now describes it (`sec:fuzz`) and its Limitations call it narrower than NNSmith: it
draws only supported operators, runs no sanitizer or cross-compiler, and shares the simulator, so a bug
common to simulator and C kernels would escape it.
*Demo:* `make fuzz FUZZ_N=20` *(writes results/)*

**C13. Is the scale hazard reproducible by me?**
Yes, without TFLM: the bench quantizes each checkpoint twice from the same ranges and diffs through
the simulator.
*Demo:* `python3 bench/bench_scale_rounding.py --weights results/weights/mnist-sgd-s1.mcg --n 10000` *(writes results/)*;
expect 3 images with a differing logit (`\ScaleRndMnistSgdSOneImagesLogitDiff`).

**C14. Is there a unit test that pins the fix?**
Yes: `tests/test_quant_scales.py` checks every int8 scale is float32-exact, that multipliers are
reproducible from float32 scales, and that the bench changes only multipliers.
*Demo:* `pytest -q tests/test_quant_scales.py`

**C15. Why should CGO/LCTES care about a quantizer detail?**
Because it is a compiler-correctness result: two semantically "equal" lowerings of the same graph
are different programs, and only a differential test with per-logit comparison sees it. The venue
fit is better at a TinyML/LCTES workshop or tool track than a CGO main track without device numbers.

**C16. How does mcugrad differ from onnx2c, microTVM AOT or TinyEngine?**
Same artifact shape (straight-line C, static arena). Differences: mcugrad owns training, so every
stage is testable in one codebase; it emits integer per-channel and depthwise convs, which onnx2c
cannot (`results/notes/onnx2c_baseline.md`); it does not do TinyEngine's in-place or patch-based
memory reduction or microTVM's tuning.

**C17. Why is onnx2c's RAM so high?**
It could not compile this graph with integer operators (`QLinearConv` rejects per-channel scales,
`ConvInteger` rejects depthwise), so the int8 model was exported in QDQ form, which onnx2c runs as
float32 convs with weights dequantized into RAM. It is a float baseline in RAM terms.

**C18. Do the ESP32-S3 rows add anything?**
Correctness across a second ISA (QEMU logits identical) and the same ordering of sizes. Flash
figures there are dominated by ESP-IDF: platform is 193,314 B of `mnist_cnn`'s
204,967 B model-only figure (`results/sizes/LINKMAP.md`), and `.flash.text` pads, so onnx2c and
mcugrad `mnist_cnn` images are byte-equal in total (989,967 B, `results/notes/onnx2c_baseline.md`).

---

## D. Industry / practical

**D1. Would you ship this instead of TFLM?**
Not today. There is no on-device latency, no vendor-kernel speed, a narrow op set, and training
in pure Python. What is usable now is the rule (round scales to float32 when targeting a `.tflite`
consumer) and the verification method.

**D2. What would it take to measure latency?**
A Pico and an ESP32-S3 board. The firmware, parser and procedure exist
(`results/MILESTONE_7.md` "On-device procedure", `MILESTONE_8.md` "Exact on-device procedure");
results land in `results/device.csv` and the PENDING DEVICE cells fill automatically.

**D3. Is the generated code faster than TFLM?**
Unknown on hardware. ARMv6-M QEMU says fewer instructions than TFLM-ref (C6). An old host table in
`results/MILESTONE_8.md` shows TFLM faster on a laptop, but its mcugrad figure (1,935 us) matches the
unoptimised `-O0` row of `results/MILESTONE_6.md` (1,925 us before) and the file itself says not to
read a speedup from it; at `-O2` after the kernel rewrite mcugrad's host median is 116 us. Do not
cite either as MCU latency.

**D4. Is the flash saving worth it on a 2 MB part?**
For these models, flash is not the binding constraint: the test set alone is
`\TestsetFlashRpMnistCnn`=767 KB. The saving matters on smaller parts or when the interpreter is
shared by many models. RAM is usually the binding constraint on MCUs, and there the honest TFLM
comparison is 23 vs 28 KB (C3).

**D5. How do I use the rule in my own converter?**
Round every scale (activations and per-channel weights) to float32 at creation, before computing
any multiplier; mcugrad does it in one helper, `mcugrad/quant/quantize.py::_f32`. Then verify by
diffing per-logit outputs against TFLM on a few thousand images, not by accuracy.

**D6. Does the rule matter if I only ever use TFLM?**
No: TFLM derives multipliers from its own float32 scales consistently. It matters when something
else (a Python simulator, a code generator, an accelerator compiler) must reproduce TFLM's outputs
bit for bit, e.g. for golden-vector tests or certification.

**D7. Can I trust the TFLM-ref vs CMSIS-NN outputs to be identical?**
Not established here. QEMU ran reference kernels only; CMSIS-NN bit-exactness against reference
TFLM is untested in this repo.

**D8. What happens with a model that does not fit the op set?**
The pipeline raises at the stage that cannot handle it (trace, quantize or emit), as the fuzz
harness records per stage (`results/schema.md` `fuzz_codegen.csv`). There is no fallback to a
runtime.

**D9. How long does a full rebuild of the paper's numbers take?**
Training dominates: hours for MNIST (`\TrainMnistSgdSZeroWallHours`=1.1 h for 5 epochs), days for
CIFAR (42.3 h, 101.7 h as logged, before the fast paths of A16). Everything downstream of committed weights (quantize, emit, sizes, QEMU,
tables) is much shorter. `make -C paper tables` alone takes the committed CSVs as given.

**D10. What toolchains are needed?**
Python 3.12+, a host C compiler, `arm-none-eabi-gcc` with pico-sdk, ESP-IDF v5.5.5 with its xtensa
gcc, and for baselines a TFLM checkout, pico-tflmicro and onnx2c (`results/MILESTONE_7.md`,
`results/notes/onnx2c_baseline.md`).

**D11. Why does the RP2040 TFLM size change if I rebuild in another directory?**
TFLM's `TF_LITE_ENSURE` embeds `__FILE__`, so `.rodata` grows with checkout path length;
`results/sizes/LINKMAP.md` gives the `-fmacro-prefix-map` flags that reproduce the committed sizes.

**D12. Is there anything here a product team could adopt tomorrow?**
The acceptance test: compare int8 logits element-wise against the reference runtime, not argmax or
accuracy, and keep a multiplier-only diff tool. Both are cheap.

---

## E. Curveballs

**E1. If the effect never changes accuracy, why is it the headline?**
Because equivalence, not accuracy, is what a port promises; 2 CIFAR predictions changed
(`\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips`). EXPLAINER Q4.

**E2. Your deployed MNIST model had zero differing logits. So for it the bug did not exist?**
For that checkpoint, by luck: all 34 multipliers differ (`\ScaleRndMnistSgdSZeroMultsDiff`), and
seeds 1 and 2 of the same recipe differ on 3 and 1 images. The earlier agreement was luck, not
construction.

**E3. ResNet-8 gets 86.11%. Did you beat MLPerf Tiny's target?**
Do not claim it. MLPerf Tiny's image-classification quality target is 85% top-1 (literature figure,
`paper/notes/research_planner_quant.md:170`), but 86.11 (`\TrainCifarOneZeroResnetSgdSZeroBestVal`)
is fp32, one seed, test-selected, resumed twice with momentum reset, and never quantized or deployed.

**E4. Why is MobileNet at 32x32 a sensible model?**
It is a MobileNet-v1-shaped network of six depthwise-separable blocks sized for CIFAR-10
(`\ParamsCifarMobilenet`=38,602 parameters), chosen to exercise depthwise and pointwise int8 kernels,
not to be a competitive classifier. Its fp32 accuracy (83.34) is below ResNet-8's.

**E5. Why no QAT?**
Out of scope: PTQ with min/max already loses no detectable accuracy here (B5), and QAT would change
the scales, not the mechanism. With QAT the hazard still exists wherever float64 scales meet a
float32 consumer.

**E6. Could the fix itself be wrong, e.g. TFLM computes `M` in float for some ops?**
For conv/depthwise/FC the agreement is measured on every logit tested (B13). For `add` and `softmax`
it is argued from TFLite source, not measured (C11). That is the open edge.

**E7. What if a reviewer says you just tuned your kernels until QEMU looked good?**
Two kernel rewrites changed no output bit (`results/MILESTONE_6.md` "Kernel optimisation"; commit
`5f51cf3` for the closed-form requant and pair-outer loops, logits identical on every image of all 12
runs). Only the mcugrad rows were re-run; the TFLM rows reproduce exactly. But the rewrites did move the
ratios (ARMv6-M to <!-- macro:EmuArmRatioMnistCnn -->3.64/<!-- macro:EmuArmRatioCifarMobilenet -->3.05, Xtensa to <!-- macro:EmuXtRatioMnistCnn -->8.41/<!-- macro:EmuXtRatioCifarMobilenet -->7.49), and the Xtensa
jump is not diagnosed (`emulation.md`). Hence: instruction counts are an engineering measurement, not a
benchmark claim, and do not lead with Xtensa.

**E8. Is "verifiable" in the title overclaiming?**
"Verified by differential testing" is accurate; "verifiable" can be read as formal verification,
which this is not. Nothing is proved; everything is tested.

**E9. Would the hazard appear between two TFLM builds?**
Not from scales, since both read the same float32 values. It could appear between TFLM and a
runtime with single rounding or float requantization, which the paper explicitly excludes.

**E10. What would make you abandon the main claim?**
A converter-to-TFLM comparison where float32-derived multipliers still disagree on conv/FC, or
evidence that TFLM itself computes multipliers from float64 metadata somewhere. Neither has been
observed; `ADD` remains untested.

**E11. Single author, no affiliation, 2026 citations: why should we believe the numbers?**
Every number is generated from committed CSVs and logs, and each milestone file has the exact
commands. The author block still says "TODO Affiliation", which should be fixed.

**E12. What is the weakest table in the paper?**
`tab:device`'s "model-only" flash, because it includes the platform (C4), and the abstract's
per-metric baseline choice (C3).

---

## Pitches (defense versions)

EXPLAINER Section 0 has long verbatim pitches (emulation figures refreshed 2026-10-04). These are shorter,
lead with what is measured, and say the limits out loud.

### 30 seconds
mcugrad trains a small CNN in a dependency-free Python package and compiles it to one C99 file
for microcontrollers, with a differential check at every stage. The final check against TensorFlow
Lite Micro found that deriving int8 requantization multipliers from float64 instead of float32
scales changes 99.1% of multipliers and, on a CIFAR-10 MobileNet, 32 of 10,000 images' logits and
2 predictions, while accuracy stays identical. Round scales to float32 first and the C matches TFLM
on every logit we tested. On-device latency is still pending a board.

### 2 minutes
1. *Problem (20 s).* MCU inference chains a trainer, a converter and a runtime with independent
   numerics; nobody owns the chain, so nobody can test it end to end.
2. *What I built (30 s).* One stdlib-only package: autograd checked by finite differences, a
   five-pass IR checked against eager execution, an int8 quantizer with a bit-exact simulator, and
   an emitter whose C matches the simulator on every image (`\BitexactCifarMobilenetMismatch`=0).
3. *Finding (45 s).* The TFLM comparison passed argmax but not logits. The cause was multiplier
   precision, not a kernel. Over 26 graphs, 99.1% of trained-graph multipliers differ by at most
   1.2e-7 relative; 32/10,000 CIFAR images change a logit, 2 change class, accuracy does not move.
   Argmax agreement hides it; rounding scales to float32 removes it.
4. *Footprint (15 s).* RP2040 `mnist_cnn`: 52 KB flash vs 172 for TFLM and 56 for onnx2c; 23 KB RAM
   vs 28 for a right-sized TFLM. Under QEMU, <!-- macro:EmuArmRatioCifarMobilenet -->3.05-<!-- macro:EmuArmRatioMnistCnn -->3.64x fewer ARMv6-M instructions than TFLM-ref.
5. *Limits (10 s).* No board yet, two deployed models, ADD untested against TFLM.

### 10 minutes (outline with timings)
- 0:00-1:00 Setting: RP2040 constraints; interpreters vs code generators; the multi-codebase chain.
- 1:00-3:00 mcugrad stage by stage, each with its oracle (A5); show `make test` running.
- 3:00-6:00 The finding: the 13-logit mismatch, per-node dump, multiplier diff, the 6463.4999 vs
  6463.5000 example (`tflm_mismatch.md`); the 26-graph sweep (`tab:scale`); why argmax hides it;
  the rule and its scope (double rounding only).
- 6:00-8:00 Footprint with all four baselines (C3) and the linker-map split (C4); planner on/off
  as a reuse bound, not a novelty (C8); fusion ablation (+60% arena,
  `\CodegenMnistCnnNofuseArenaPct`).
- 8:00-9:00 Emulation: logits identical on both ISAs; ARMv6-M counts; why counts are not latency.
- 9:00-10:00 Limits and next steps: board latency, CMSIS-NN under QEMU, ResNet-8 end to end with
  ADD vs TFLM, trained checkpoints added to the scale study.

---

## Things NOT to claim

- That mcugrad is faster than TFLM. No latency exists; QEMU counts are not latency.
- A speed-up from any ratio, or an Xtensa ratio (<!-- macro:EmuXtRatioCifarMobilenet -->7.49-<!-- macro:EmuXtRatioMnistCnn -->8.41x) as a headline (unexplained, `-O2` vs `-O3`).
- That the flash gap is all interpreter (a third is platform/harness, `LINKMAP.md`).
- That mcugrad's RAM is 4x smaller than TFLM's (that is vs onnx2c float QDQ; vs right-sized TFLM it
  is 23 vs 28 KB).
- That the planner is novel or beats TFLM's (same algorithm; hill-climb never runs).
- Bit-exactness with TFLM on `ADD`, `softmax`, ResNet-8, or with CMSIS-NN/ESP-NN kernels.
- Bit-exactness on "every image" without the n (1,000 MNIST, 400 CIFAR for TFLM).
- That int8 loses zero accuracy (only: no loss detectable at this n and one seed).
- That per-tensor weights are as good as per-channel in general.
- That fusion-off costs accuracy (one and two images of 1,000).
- Any MLPerf Tiny result, including "ResNet-8 beats the 85% target".
- That the scale-precision effect changes accuracy, or that it is a TFLM bug.
- That the finding generalises beyond TFLite's double-rounding requantization or beyond the
  checkpoints in `tab:scale`.
- That mcugrad is a usable training framework (42.3 h / 101.7 h runs), or a specific training speed-up
  (the fp32 fast paths are bit-identical and profiled by `bench/profile_train.py`, with no committed figure).
- "Formally verified" or "proved correct".

---

## Mock viva: 40 harder follow-ups

Chains of 2-4 questions that keep digging into one answer. Same number rule as above. Written
2026-10-04 against tree `25b3eeb`; round-2 review in `paper/notes/review_round2.md`.

**Stale figures above (superseded here).** The int8 kernel rewrite `5f51cf3` changed the
emulated ratios: ARMv6-M is now `\EmuArmRatioMnistCnn`=3.64 / `\EmuArmRatioCifarMobilenet`=3.05
(not 2.54/2.70), Xtensa `\EmuXtRatioMnistCnn`=8.41 / `\EmuXtRatioCifarMobilenet`=7.49 (not
7.54/7.55), range `\EmuRatioMin`=3.0 to `\EmuRatioMax`=8.4. The paper now quotes flash as
linker-map model+runtime (14 vs 93 KB), not "52 vs 172". On ARMv6-M the generated C no longer
calls `__aeabi_lmul`/`__aeabi_llsl` (A14 is stale; see V14). This affects the header note, A14,
C3, C6, the pitches and `results/notes/emulation.md`'s tables.

### Chain 1: floating point in the training kernels

**V1. Why does every multiply-accumulate in the fp32 kernels call `fmaf()` explicitly?**
So the rounding of `a*b+c` is fixed by the source, not by the compiler. Before commit `cd436c6`,
Apple clang on arm64 fused the scalar accumulates but emitted separate multiply and add in the
vectorised backward loops, and GCC on x86-64 fused nothing, so conv results differed by
compiler, ISA and even vector-versus-remainder iteration (`mcugrad/_kernels/kernels.c` L5-11).
One `fmaf` is one rounding, everywhere.

**V2. Then why also `-ffp-contract=off`?**
`fmaf` pins the accumulates you wrote; contraction could still fuse other `a*b+c` expressions,
notably in the f64 "Python-exact" kernels, which must round exactly like the Python expression
they replace (`kernels.c` L519-522). The flag forbids the compiler from adding
fusions you did not write (`mcugrad/_kernels/Makefile` L3).

**V3. So is training bit-reproducible across machines now?**
For the C kernels, by construction, given a correctly rounded `fmaf` (C99 requires the single
rounding; the platform libm must honour it), and `tests/test_train_bitexact.py` pins the fast
paths to digests. But be honest: every committed CIFAR-10 run predates `cd436c6` (log SHAs
`7ffe60f`, `19829bd`, `77f6b7e`, `d8c511d` in `results/logs/cifar10*-sgd-s*.jsonl`; none
contains the fix). Retraining at HEAD will not reproduce those checkpoints bit for bit; check
out the logged SHA. Everything downstream of the committed weights is bit-reproducible.

### Chain 2: another core

**V4. What breaks on a Cortex-M4 with an FPU?**
Nothing in the deployed path: the generated C is integer-only and never links libm
(`bash bench/check_generated_c.sh`), so the FPU is irrelevant. What changes is code generation:
ARMv7E-M has a 32x32->64 multiply and hardware divide, so `MG_SRDHM_SPLIT16` (enabled only for
`__ARM_ARCH_6M__`, `mcugrad/codegen/kernels/mg_int8.h`) is off and the int64 SRDHM compiles
inline, and average-pool division needs no `__aeabi_idiv`.

**V5. Would it still be bit-exact with TFLM there?**
It should: the arithmetic is defined integer C plus one implementation-defined assumption,
arithmetic right shift of negative `int32_t`, which GCC and clang define that way (`mg_int8.h`
comment at `mg_rq_apply`). But it is untested: no Cortex-M4 image was built or emulated. The
cheap check is a third QEMU target on an M4 board model and the same logit diff as `make emu`.

**V6. And against TFLM with CMSIS-NN on that M4?**
Unknown. CMSIS-NN would use DSP (SMLAD) kernels; whether its outputs equal TFLM-ref's is not
tested in this repo for any core (D7). That is round-1 fix 7.

### Chain 3: accumulators

**V7. Why do int32 accumulators suffice?**
Each product of two int8 values is at most 128 x 128 = 2^14 in magnitude, so a K-tap dot product
is bounded by K x 2^14 plus the bias; int32 holds 2^31, so K up to 2^17 taps minus bias headroom
(derived). The C computes `sum x*w + fbias`, with the zero point folded into
`fbias = bias - x_zp * sum w` at codegen (`mg_int8.h`, "conv/fc").

**V8. Is that bound checked or assumed?**
Checked: `mcugrad/quant/int8ops.py::fold_bias` rejects any layer whose partial sums, bounded by
`|fbias| + K*128*128`, could leave int32, at codegen time, rather than emitting code that wraps.

**V9. Does the zero-point fold change any result versus TFLite's `(x - x_zp) * w` form?**
No: it is an exact integer identity, and padded taps add `x_zp * w` back
(`mg_padsum_s8`). The host bit-exact table (0 mismatches, `results/codegen.csv`) and the TFLM
agreement on 1,000/400 images test it end to end.

### Chain 4: requantization shift

**V10. What if a layer's requant shift exceeds 31?**
It is rejected. `int8ops.check_shift` enforces -31 <= shift <= 31 in the simulator and at emit
time, because a C shift of 32 or more on `int32_t` is undefined
(`tests/test_quant_large_shift.py`). A shift above 31 means a real multiplier of at least 2^31,
which is not a meaningful requant scale.

**V11. And below -31?**
`quantize_multiplier` flushes it to (0, 0) as TFLite does, so the layer outputs the zero point
(`int8ops.py` L91-92). The test file covers reals around that flush (`TINY`).

**V12. TFLite has no `shift > 30` clamp on the double-rounding path. Did you ever have one?**
Yes, and it was removed during the TFLM diagnosis, because TFLite clamps only under
`TFLITE_SINGLE_ROUNDING` (`int8ops.py` L93-94). The journal notes no reported model has a shift
above zero, so the clamp had never fired (`paper/journal/main.tex` L970-971).

### Chain 5: the rounding arithmetic

**V13. Why is your SRDHM written as `floor((a*b + 2^30) / 2^31)` instead of gemmlowp's nudge?**
Fewer operations, same result: `mg_int8.h` proves the equivalence for both signs of `a*b`, with
`INT32_MIN * INT32_MIN` special-cased to `INT32_MAX`. The commit that introduced it reports
identical logits on every image on both ISAs (`5f51cf3` message; `results/emulated.csv`
`logits_identical_vs_host`).

**V14. Why split it into four 16x16 products on the Cortex-M0+?**
ARMv6-M has no 32x32->64 multiply, so `(int64_t)a*b` calls `__aeabi_lmul`, a full 64x64 product.
The split keeps every partial product in 32 bits with carries tracked by hand (`mg_int8.h`,
`MG_SRDHM_SPLIT16`). Today `arm-none-eabi-nm -u` on `mnist_cnn`'s object shows no libgcc helper
and on `cifar_mobilenet`'s only `__aeabi_idiv` (checked 2026-10-04). Correctness evidence:
`tests/test_int8_kernels.py` builds that path on the host against a bigint reference, including
limb-boundary cases.

**V15. Was the 1,000-model fuzz campaign re-run on the new requant?**
No. `results/fuzz_codegen.csv` was last written in `20af5bf` (2026-09-26), before `5f51cf3`
(2026-10-03). The shipped models were re-checked (host 0 mismatches, QEMU identical on both
ISAs); the fuzz re-run is open (review round 2, N2).

### Chain 6: the planner bound

**V16. Why is the maximum live set a lower bound on the arena?**
At the step where the total size of simultaneously live tensors peaks, all of them must occupy
disjoint bytes, so any placement needs at least that sum. That is the LOAD bound
(`mcugrad/planner/`, paper L187-192).

**V17. Is LOAD always achievable?**
No. Placement is contiguous, so fragmentation can force a peak above LOAD; that is why offline
storage allocation is hard. The repo's own hand-built sets show it: on a nine-buffer adversarial
set greedy reaches 2096 and best-fit 2272 against a bound of 1488 that the hill-climb attains
(`results/MILESTONE_4.md`, quoted in `paper/journal/main.tex` L582-586).

**V18. Then why does greedy hit LOAD on every real graph?**
At these graphs' peaks the live tensors are power-of-two multiples of the alignment and tile
the arena exactly, even ResNet-8 with three live buffers at its peak (journal L586-590). Hitting
the bound is a certificate of optimality for the given schedule, which is why the hill-climb
never iterates. To go below LOAD you must change the schedule or operator semantics (A8).

### Chain 7: arena, stack and the RTOS on ESP32-S3

**V19. Where does the arena live on the ESP32-S3?**
In static internal RAM: `.bss` of the model object equals `MODEL_ARENA_BYTES` (7,840 / 20,480 B,
`results/notes/esp32s3_build.md` size table), which ESP-IDF places in `.dram0.bss`. It is not on
any FreeRTOS task stack and not on the heap.

**V20. Then what does the task stack hold, and is it big enough?**
Only `model_run`'s frames and the harness. The emulated high-water mark of the main task is
1,528 B (`results/emulated.csv`, `stack_bytes`, via `uxTaskGetStackHighWaterMark`) against a
configured `CONFIG_ESP_MAIN_TASK_STACK_SIZE` of 16384 (`esp32s3_build.md`). On the RP2040 the
painted figure is 560-604 B. Device stack cells are PENDING.

**V21. What if two tasks, or both cores, call `model_run`?**
They corrupt each other: one static arena makes `model_run` non-reentrant. Serialise it with a
mutex or give it one owning task; two concurrent models need two emitted files with distinct
arenas. Not exercised in this repo.

**V22. Do interrupts or the watchdog disturb the measurement?**
Under QEMU, Xtensa counts include FreeRTOS tick-ISR work, about 0.02% (`results/notes/emulation.md`
"Deterministic work comparison"), and the runner disables the timer-group watchdog
(`-global ...wdt_disable`). On a board, interrupts add jitter, which is why the harness reports
the median of runs; the task should be pinned to one core. Not yet measured.

### Chain 8: statistics with three seeds

**V23. Why a t-interval with n=3?**
Because the sample standard deviation from three runs underestimates the spread, and the t
distribution with 2 degrees of freedom accounts for that; a normal interval would be falsely
narrow. The price is width: `\SeedsCifarOneZeroSgdBestValCi`=1.33 pp from a std of
`\SeedsCifarOneZeroSgdBestValStd`=0.54, an implied multiplier of about 4.3 on the standard error
(derived: 1.33 / (0.54 / sqrt 3)).

**V24. So is the interval useful?**
Only for the paper's one use: seed spread is larger than every quantization difference. Report
the three values as well: 83.34, 84.41, 83.90 (`\TrainCifarOneZeroSgdS{Zero,One,Two}BestVal`). The
interval also assumes independent, identically produced runs, and seeds 1-2 were resumed with
momentum reset while seed 0 was not (B4), so it mixes seed and procedure.

**V25. How many seeds would make it informative?**
For MNIST the repo already shows the effect of more runs: 5 seeds at 10 epochs give
+/- `\SeedsMnistSgdEOneZeroBestValCi`=0.45 with std 0.36 (multiplier about 2.8, derived). For
CIFAR, holding std at 0.54, a half-width near 0.5 pp needs roughly 7 seeds (derived with standard
t quantiles), i.e. about four more 40-epoch runs of `\TrainCifarOneZeroSgdSZeroWallHours`=42.3 h.

### Chain 9: the size of the scale effect

**V26. 99.1% of multipliers differ, so why do only 32 of 10,000 CIFAR images change?**
Each differs by at most `\ScaleRndTrainedMaxRelMult`=1.2e-7 relative, and an output changes only
when the exact product lies within that distance of a rounding boundary of SRDHM or RDBPOT. Per
activation that is rare; an image has thousands of activations, so per image it is occasional
(`\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff`=32, 52 logits, each by 1 LSB, `tab:scale`).

**V27. Why does the unfused model diverge on more images and by up to 2 LSB?**
Three times as many requantization steps, each another chance to land on a boundary, and a
1-LSB change early can propagate: 133 images, max 2 LSB (`\ScaleRndCifarOneZeroSgdSZeroNofuseImagesLogitDiff`,
`\ScaleRndCifarOneZeroSgdSZeroNofuseMaxAbsLogitDiff`). Two points are not a trend; do not claim a
law in depth.

**V28. And the deployed MNIST model with 0 images?**
All 34 multipliers differ, but no product landed on a boundary in 10,000 images; seeds 1 and 2
of the same recipe show 3 and 1 images. Luck, not construction (E2).

### Chain 10: trusting the external oracle

**V29. You wrote the TFLite exporter yourself. How do you know TFLM ran the graph you meant?**
The exporter's structure is verified by reflection (`tests/test_tflite_export.py`), and the TFLM
comparison itself found two real exporter bugs, in FC and depthwise layouts
(`results/MILESTONE_8.md` "Exporter bugs"). Agreement on every logit of 1,000/400 images is hard
to reach with a misread graph.

**V30. But if the exporter and the simulator share a misreading of the spec?**
Then TFLM would agree with a program the official converter never produces. Not excluded: no
TensorFlow-converter `.tflite` was ever imported. The honest test is to convert one model with
TensorFlow's converter and compare flatbuffer fields, or import it into the simulator. Open
(review round 2, question 7).

**V31. Why only 400 CIFAR images in the TFLM check?**
They are the images compiled into the firmware test set, which has a flash budget (the MNIST
test set alone is `\TestsetFlashRpMnistCnn`=767 KB). The host comparison has no such limit and
could run all 10,000 (review fix, effort M).

### Chain 11: emulation

**V32. Why are ARM counts exact but Xtensa counts "25 x CCOUNT"?**
ARM: a 100-line TCG plugin counts retired instructions and is self-checked on a known loop.
Espressif's QEMU build has no plugin support, so Xtensa uses the cycle counter under
`-icount shift=0`, calibrated at `\EmuXtInstrPerTick`=25 instructions per tick, including both
cores' ISR work (`results/notes/emulation.md`).

**V33. The rewrite cut ARMv6-M `mnist_cnn` from 3,917,679 to 2,732,632 instructions but Xtensa
`cifar_mobilenet` went up, 18,889,200 to 19,031,475. Did you tune on the ARM count?**
The rewrite's largest change, the 16-bit split SRDHM, is compiled only for ARMv6-M
(`MG_SRDHM_SPLIT16`), so ARM was the intended win; the pair-outer loops apply to both ISAs. No
count was used as a held-out check, and neither ratio is explained beyond that; the two
builds differ in `-O3` vs `-O2`. Say so; do not lead with Xtensa (`git show 5f51cf3 --
results/emulated.csv`).

**V34. Does fewer instructions mean faster on an RP2040?**
Not necessarily. QEMU models no flash wait states, XIP cache or pipeline. mcugrad streams
`static const` weights from flash through the XIP cache, so cache misses can cost more cycles
per instruction than an arena-resident interpreter pays. Only a board answers it (A17).

### Chain 12: footprint

**V35. Which flash number should I quote?**
Linker-map model+runtime: RP2040 `mnist_cnn` `\LinkmapRpMcugradMnistCnnModelRuntimeKb`=14 KB vs
`\LinkmapRpTflmMnistCnnModelRuntimeKb`=93 (TFLM-CMSIS), `\LinkmapRpTflmRefMnistCnnModelRuntimeKb`=72
(TFLM-ref), `\LinkmapRpOnnxTwocMnistCnnModelRuntimeKb`=18 (onnx2c). TFLM's runtime figure is a
lower bound, because merged string pools are charged to the platform (paper L424-426).

**V36. Are those sizes from the code you ship today?**
No. `results/sizes/` was captured on 2026-09-26 (`575a3e3`), before the requant rewrite; the
regenerated `mnist_cnn` `model.c` grew from 56,048 to 61,261 bytes of source (`results/codegen.csv`
before and after `5f51cf3`) and its ESP `.text` from 10,702 to 11,092 B
(`results/notes/esp32s3_build.md`). Re-capture before quoting to the byte.

**V37. Static RAM is 23 KB, but the arena is 7,840 B. What is the rest?**
`results/device.csv` gives 23,880 B static RAM for RP2040 `mnist_cnn`, so 16,040 B (derived) is
pico-sdk, newlib and harness `.data`/`.bss`. RAM is not yet attributed by linker map as flash
is, so the 23 vs 28 KB TFLM comparison carries each harness's RAM too.

### Chain 13: fuzzing and novelty

**V38. 0 differing bytes in 201,104. How do I know the fuzzer can find anything?**
It found four real bugs upstream of the kernels: a bias axis inferred from tensor sizes during
tracing, a layout pass that transposed user transposes a second time, unused helpers that broke
clang `-Werror`, and quantization that replaced non-zero pad values with the zero point (paper
L378-382). What it cannot find is a bug shared by simulator and C (paper L504-507). A
mutation test (inject a 1-LSB tie-rule change in the C only) would measure its sensitivity; not
done.

**V39. Why should a fuzzer that compares mcugrad with mcugrad count as evidence at all?**
Because the simulator is Python integer arithmetic written from the formulas in `mg_int8.h`,
and the C is a separately optimised implementation (pair-outer loops, zero-point folding, 16-bit
split); they share a specification, not code. The external oracle is TFLM, on the shipped models
only.

**V40. The helia-core-tester issue #215 reported the same mechanism a week before. What is left
of your contribution?**
The mechanism is theirs to have reported first, for a kernel-test generator
(`paper/notes/citations.md` item 1; paper L155-160). What this work adds: incidence across 26
graphs (`\ScaleRndAllModels`), that argmax and accuracy hide it, the effect on a deployed
artifact compiled to C and checked on two ISAs, and an end-to-end pipeline that found it
independently. That is a characterization, not a discovery, and the title should say so.

---

## Cheat sheet: 15 numbers to memorise

| # | Number | What it is | Source |
|---|---|---|---|
| 1 | 99.1% (3,574 of 3,608) | trained-graph multipliers that differ, f64 vs f32 scales | `\ScaleRndTrainedMultsDiffPct`, `\ScaleRndTrainedMultsDiff`, `\ScaleRndTrainedNMults` |
| 2 | 1.2e-7 (trained), 1.3e-7 (all) | largest relative multiplier difference | `\ScaleRndTrainedMaxRelMult`, `\ScaleRndAllMaxRelMult` |
| 3 | 32 of 10,000; 52 logits; 2 flips | CIFAR MobileNet seed 0, fused, images with a differing logit | `\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff`, `...LogitsDiff`, `...ArgmaxFlips` |
| 4 | 133 images, max 2 LSB | same checkpoint unfused | `\ScaleRndCifarOneZeroSgdSZeroNofuseImagesLogitDiff`, `...NofuseMaxAbsLogitDiff` |
| 5 | 26 = 8 trained + 18 controls; 4 flips total | scale-study size | `\ScaleRndAllModels`, `\ScaleRndTrainedModels`, `\ScaleRndRandinitModels`, `\ScaleRndAllArgmaxFlips` |
| 6 | 1,000 MNIST + 400 CIFAR, 0 differing logits | TFLM (reference kernels, host) agreement after the rule | `\HostTflmNMnistCnn`, `\HostTflmNCifarMobilenet`; `results/MILESTONE_6.md` |
| 7 | 0 mismatches of 1,000 per model | generated C vs simulator, host | `\BitexactMnistCnnMismatch`, `\BitexactCifarMobilenetN` |
| 8 | 1,000 models, 8,000 inputs, 0 of 201,104 bytes | random-CNN fuzz, sim vs C (pre-rewrite kernels) | `\FuzzModels`, `\FuzzInputs`, `\FuzzBytesDiff`, `\FuzzBytes` |
| 9 | 14 / 93 / 72 / 18 KB | RP2040 `mnist_cnn` model+runtime flash: mcugrad / TFLM / TFLM-ref / onnx2c | `\LinkmapRp*MnistCnnModelRuntimeKb`; `paper/tables/linkmap.tex` |
| 10 | 23 / 28 / 65 / 95 KB | RP2040 `mnist_cnn` static RAM: mcugrad / TFLM right-sized / TFLM shipped / onnx2c float | `\StaticRamRpMnistCnn`, `...TflmMnistCnnTightArena`, `...TflmMnistCnn`, `...OnnxTwocMnistCnn` |
| 11 | 7,840 / 20,480 B; 41.2% / 69.3% | arena `mnist_cnn` / `cifar_mobilenet` (= LOAD); saving vs no reuse | `\ArenaMnistCnn`, `\ArenaCifarMobilenet`, `\PlannerSavingPct*` |
| 12 | 3.64x / 3.05x (2.7 vs 10.0 M; 16.1 vs 49.2 M) | ARMv6-M QEMU instructions, TFLM-ref / mcugrad; counts, not latency | `\EmuArmRatio*`, `\EmuArm*MInstr`; `results/emulated.csv` |
| 13 | 98.70 -> 98.69; 83.34 -> 83.08 (half-widths 0.22, 0.73 pp) | fp32 -> int8 per-channel accuracy, 10,000 images | `paper/tables/quant.tex`; `\QuantIntPerChannelAccCi`, `\QuantCifarMobilenetIntPerChannelAccCi` |
| 14 | 83.88 +/- 1.33 (std 0.54, n=3; 83.34/84.41/83.90) | CIFAR seed spread, 95% t-interval | `\SeedsCifarOneZeroSgdBestVal{Mean,Ci,Std}`, `\TrainCifarOneZeroSgdS*BestVal` |
| 15 | 9,122 / 38,602 / 78,042 params; 42.3 h / 101.7 h | model sizes; CIFAR MobileNet / ResNet-8 training wall time | `\ParamsMnistCnn`, `\ParamsCifarMobilenet`, `\ParamsCifarResnetTiny`, `\Train*WallHours` |

Do not quote: the Xtensa ratio (8.41/7.49) without "-O2 vs -O3, unexplained"; ResNet-8's 86.11%
next to MLPerf; any latency (all PENDING DEVICE).
