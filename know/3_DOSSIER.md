# mcugrad: the complete knowledge dossier

For Anirudh Sahu, to present the project at a conference (CODAI 2027, Glasgow, 18 January 2027; the call is in `paper/codai/CALL_TEXT.md`), take questions, and show the Head of Department. It replaces `docs/EXPLAINER.md`, `docs/QA.md` and `paper/codai/DEFENSE_BRIEF.md`, and merges the review logs, the claims ledger, the gate status, the related-work map, the conference paper (`paper/main.tex`), `docs/DECISIONS.md`, `docs/DESIGN.md`, `docs/PRIOR_ART.md`, `results/MILESTONE_*.md` and `results/ABLATIONS.md`.

## How to read this document

- **Number rule.** `paper/tables/numbers.tex` is the source of truth. Every measured number that exists there is written as `<!-- macro:Name -->value`, an invisible comment followed by the value; `python3 bench/check_doc_numbers.py` fails if the value drifts. A number that is not in `numbers.tex` names its file (a row of `paper/codai/CLAIMS_LEDGER.md`, or a `results/` path). "Derived" means arithmetic on such numbers, done in this document.
- **Three macros cannot be machine-checked** because their value is a power of ten, written in LaTeX with a closing brace that the checker's pattern cannot read: `ScaleRndTrainedMaxRelMult` (1.3 times 10 to the minus 7), `IrMnistCnnDceMaxRelErr` (7.2 times 10 to the minus 4) and `IrCifarMobilenetDceMaxRelErr` (1.4 times 10 to the minus 4). They are quoted by name, not annotated. Output hashes (such as `600e5883`) are quoted from the macro named beside them, also unannotated, because they are hexadecimal text, not numbers.
- **Measured on a board** means a number read from a UART log of a real RP2040, ESP32-S3 or ESP32. **Emulated** means a QEMU run (a CPU emulator); emulated numbers are instruction counts, never latency, and are labelled "QEMU" wherever they appear. **Derived** and **not recorded** are used literally; where the repository does not say something, this document says "not recorded" and does not guess.
- **Stale sources.** Several older documents still say "no board attached" or "PENDING DEVICE" (`README.md`, `results/README.md`, `PLAN.md`, `HARDWARE_TODO.md`, `docs/EXPLAINER.md`, `docs/QA.md`). The device runs of 2026-10-13/14 supersede them. `STATUS.md` (2026-11-07) and `results/notes/evidence_audit_2026-10-21.md` are current. Where `docs/QA.md` or `docs/EXPLAINER.md` give an older number (for example 26 graphs in the scale study, 99.1% of multipliers, or 10,000-image fuzz byte counts) the current macro value replaces it.

## The three pitches (current numbers)

**30 seconds.** mcugrad is a small machine-learning framework and compiler written from scratch in Python. It trains a convolutional network, converts it to 8-bit integers, plans memory, and writes one self-contained C file for a microcontroller. Because one codebase owns every stage, each stage is tested against the previous one. The last test, against Google's TensorFlow Lite Micro (TFLM), found a disagreement that an accuracy check cannot see: if the compiler derives its rescaling constants from 64-bit instead of 32-bit scale values, a CIFAR-10 network changes the raw output of <!-- macro:ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff -->32 of <!-- macro:ScaleRndCifarOneZeroSgdSZeroNImages -->10,000 test images and the predicted class of <!-- macro:ScaleRndCifarOneZeroSgdSZeroArgmaxFlips -->2, at unchanged accuracy. With the fix, the C produces byte-identical output to TFLM on two boards, and on a Raspberry Pi Pico it runs <!-- macro:DevLatRatioRpTflmMnistCnn -->1.43 and <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20 times faster than TFLM with Arm's CMSIS-NN kernels. On the ESP32-S3, Espressif's SIMD kernels are faster than my scalar C.

**2 minutes.** (1) Problem, 20 s: microcontroller inference chains a trainer, a converter and a runtime, three codebases with independent numerics, so nobody can test the chain end to end. (2) What I built, 30 s: one package whose core uses only the Python standard library: autograd checked by finite differences, a five-pass graph compiler checked against eager execution, an int8 quantizer with a bit-exact simulator, a planner that packs activations into one static array, and an emitter whose C matches the simulator (<!-- macro:FuzzBytesDiff -->0 differing bytes in <!-- macro:FuzzBytes -->199,808 fuzzed outputs). (3) Finding, 45 s: the first TFLM comparison agreed on every predicted class but not on every output value; the cause was the precision of the scales used to derive each layer's multiplier. Over <!-- macro:ScaleRndTrainedModels -->24 trained graphs, <!-- macro:ScaleRndTrainedMultsDiffPct -->99.0% of multipliers change, <!-- macro:ScaleRndTrainedGraphsWithDiff -->17 graphs show a differing output, and accuracy does not move. (4) Boards, 20 s: a claim written down before the first measurement (commit `34bd0a7`, 2026-10-10) holds in all <!-- macro:DevClaimLegsHolds -->16 leg verdicts; the C is bit-identical to TFLM on every board; on the RP2040 it uses <!-- macro:LinkmapRpMcugradMnistCnnModelRuntimeKb -->15 KB of model-plus-runtime flash against <!-- macro:LinkmapRpTflmMnistCnnModelRuntimeKb -->93 KB. (5) Limits, 5 s: scalar C loses to vendor SIMD on the ESP32-S3, two models, two boards, no residual network compared with TFLM yet.

**10 minutes (timings).**
0:00-1:00 setting: a microcontroller has kilobytes of RAM; interpreters such as TFLM cost flash and RAM; the usual chain spans several codebases. 1:00-3:00 the stages and the oracle for each (section 2 below). 3:00-6:00 the finding: the first mismatch (13 of 10,000 output values), the single rounding example (6463.499949 against 6463.500032), the 42-graph study, why accuracy hides it, the rule. 6:00-8:00 the registered claim and the boards: RP2040 table, then the ESP32-S3 losses said out loud. 8:00-9:00 what the fuzzer and QEMU add and cannot add. 9:00-10:00 limits (section 5) and next steps (section 10).

## Numbers to memorise

| What | Value | Macro |
|---|---|---|
| Registered claim, leg verdicts that hold | <!-- macro:DevClaimLegsHolds -->16 of 16 | `DevClaimLegsHolds` |
| RP2040 latency, TFLM CMSIS-NN over mcugrad | <!-- macro:DevLatRatioRpTflmMnistCnn -->1.43 (MNIST), <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20 (CIFAR-10) | `DevLatRatioRp*` |
| RP2040 latency, TFLM reference kernels over mcugrad | <!-- macro:DevLatRatioRpTflmRefMnistCnn -->3.94, <!-- macro:DevLatRatioRpTflmRefCifarMobilenet -->3.28 | `DevLatRatioRpTflmRef*` |
| ESP32-S3, TFLM time as a fraction of mcugrad's (below 1 means TFLM is faster) | <!-- macro:DevLatRatioEspTflmMnistCnn -->0.47, <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26 | `DevLatRatioEspTflm*` |
| Model-plus-runtime flash on the RP2040, mcugrad / TFLM CMSIS-NN (KB) | <!-- macro:LinkmapRpMcugradMnistCnnModelRuntimeKb -->15 / <!-- macro:LinkmapRpTflmMnistCnnModelRuntimeKb -->93 (MNIST); <!-- macro:LinkmapRpMcugradCifarMobilenetModelRuntimeKb -->61 / <!-- macro:LinkmapRpTflmCifarMobilenetModelRuntimeKb -->143 (CIFAR-10) | `Linkmap*ModelRuntimeKb` |
| Multipliers changed by float64 scales | <!-- macro:ScaleRndTrainedMultsDiffPct -->99.0% (trained graphs) | `ScaleRndTrainedMultsDiffPct` |
| Trained graphs with a differing output / graphs tested | <!-- macro:ScaleRndTrainedGraphsWithDiff -->17 / <!-- macro:ScaleRndTrainedModels -->24 | `ScaleRndTrained*` |
| Deployed CIFAR-10 network: images with a differing output, class flips | <!-- macro:ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff -->32 of <!-- macro:ScaleRndCifarOneZeroSgdSZeroNImages -->10,000; <!-- macro:ScaleRndCifarOneZeroSgdSZeroArgmaxFlips -->2 | `ScaleRndCifarOneZeroSgdSZero*` |
| Fuzzer: compiled graphs, inputs, differing bytes of total | <!-- macro:FuzzCompileOk -->989, <!-- macro:FuzzInputs -->7,912, <!-- macro:FuzzBytesDiff -->0 of <!-- macro:FuzzBytes -->199,808 | `Fuzz*` |
| Arena (activation memory), MNIST / CIFAR-10 (bytes) | <!-- macro:ArenaMnistCnn -->7,840 / <!-- macro:ArenaCifarMobilenet -->20,480 | `Arena*` |
| Accuracy on the embedded test sets, all runtimes except one onnx2c row | <!-- macro:DevRpMcugradMnistCnnAcc -->98.20% (n=<!-- macro:DevRpMcugradMnistCnnN -->1,000), <!-- macro:DevRpMcugradCifarMobilenetAcc -->83.25% (n=<!-- macro:DevRpMcugradCifarMobilenetN -->400) | `Dev*Acc` |
| fp32 to int8 accuracy, MNIST (10,000 images) | <!-- macro:QuantFpAcc -->98.70% to <!-- macro:QuantIntPerChannelAcc -->98.69% | `Quant*` |
| fp32 to int8 accuracy, CIFAR-10 (10,000 images) | <!-- macro:QuantCifarMobilenetFpAcc -->83.34% to <!-- macro:QuantCifarMobilenetIntPerChannelAcc -->83.08% | `QuantCifarMobilenet*` |

## Glossary (one clause each; each term is also defined where first used)

- **Microcontroller (MCU):** a small chip with a processor, kilobytes of RAM and flash memory on one die; here the RP2040 and ESP32-S3.
- **Flash:** non-volatile memory holding code and constant data (weights).
- **RAM:** working memory for changing data (activations, stack).
- **int8 quantization:** storing numbers as 8-bit integers with a scale and zero point instead of 32-bit floats.
- **Scale and zero point:** a real value equals scale times (integer minus zero point).
- **Per-tensor / per-channel:** one scale for a whole tensor, or one for each output channel.
- **Accumulator:** the 32-bit sum of int8 products inside a convolution.
- **Requantization:** the step that rescales a 32-bit accumulator back to an 8-bit value by multiplying by a fixed-point constant and shifting.
- **Multiplier and shift (Q31):** the fixed-point encoding of that constant, a 31-bit fraction times a power of two.
- **Logit:** a raw output number of the network before the class is chosen; argmax picks the largest.
- **Bit-exact / bit-identical:** every output byte equal, not just the predicted class.
- **TFLM:** TensorFlow Lite for Microcontrollers, Google's interpreter that reads a model file at run time.
- **Interpreter versus code generator:** an interpreter reads the model and dispatches each layer at run time; a generator writes the layer calls as source code in advance.
- **CMSIS-NN, ESP-NN:** vendor kernel libraries (Arm, Espressif) with hand-optimised int8 layers.
- **SIMD:** one instruction working on several numbers at once.
- **Cortex-M0+ (RP2040), Xtensa LX7 (ESP32-S3):** the two processor cores used.
- **Arena:** one fixed block of RAM in which all intermediate results live.
- **Liveness:** the interval from when a tensor is produced to when it is last read.
- **Autograd:** automatic differentiation: record operations, replay them backwards to get gradients.
- **Finite-difference check:** compare a formula's gradient with the slope measured by nudging an input.
- **IR (intermediate representation):** the graph of operations the compiler passes rewrite.
- **Fusion:** merging convolution, bias and ReLU into one step.
- **BatchNorm folding:** baking a BatchNorm layer's constants into the preceding convolution's weights.
- **PTQ / QAT:** post-training quantization (convert a finished model) versus quantization-aware training (train with rounding in the loop).
- **Calibration:** running sample images to record the value range of each layer.
- **Differential testing:** running two implementations of one specification and treating any disagreement as a bug.
- **Fuzzing:** generating many random inputs (here random networks) to find bugs.
- **QEMU:** a CPU emulator; used here for correctness and instruction counts only.
- **FNV-1a hash:** a simple 32-bit hash; here computed over every output byte so any single-byte difference shows.
- **Linker map:** the file the linker writes saying which object file occupies each byte of flash.
- **XIP cache:** the RP2040 reads code and constants straight from external flash through a small cache.
- **Pre-registration:** writing the claim and its refutation rule down, in a dated commit, before measuring.
- **McNemar test:** a paired test on two classifiers' per-image right/wrong outcomes.

---

# 1. Origin and research question; every claim and its verdict

## 1.1 Origin

The project was started on 2026-09-19 (first commit `6e83b4b`, "repo skeleton and conventions"; `STATUS.md` gives the same start date). The rules of the repository are in `CLAUDE.md`: a from-scratch deep-learning framework plus an ahead-of-time compiler that emits one self-contained C99 file for an RP2040 or ESP32-S3; the core may import only the Python standard library and its own C kernels; no PyTorch, TensorFlow, JAX, tinygrad or ONNX anywhere, including tests; every number in `results/` must be a real measurement. Milestones `m1` to `m9` were tagged in order (autograd, trained models, graph IR, planner, quantization, C code generation, firmware, TFLM baseline, ablations and studies). From 2026-10-10 a second phase ("mcugrad-finish", tags `fin-m1`; the plan is `PLAN.md`) added a host-driven measurement path and the on-device runs.

Why the author started it, in the author's own words: **not recorded** in the repository. What is recorded is the framing the papers use: microcontroller inference usually chains a trainer, a converter and a runtime from different codebases, so the chain cannot be tested end to end (`paper/main.tex`, Introduction); small from-scratch codebases such as micrograd and llm.c show how little a training stack needs (`paper/codai/DEFENSE_BRIEF.md`, Part 3).

## 1.2 The research question

Stated plainly, as the papers state it: **if one small codebase owns every stage from gradient to C, so that each stage can be tested against the previous one, can the emitted C be made bit-identical to TensorFlow Lite Micro (TFLM), and what does it cost or gain in latency, flash and RAM on real boards?** A second, unplanned question came out of the first TFLM comparison: **why did two programs doing the same integer arithmetic disagree on a few raw output values, and how often does that matter?** The second question became the measured finding (section 4.2). Neither the "first" claim nor the mechanism is claimed as new (section 7).

How the work evolved, from the commit log and notes:

1. Sept 2026: stages m1 to m6 built and each tested against its predecessor. The first draft of the conference paper made **no latency claim at all**, only footprint, bit-exactness and QEMU instruction counts (`docs/SPEC.md`, section 1, claims C1 to C5).
2. The first TFLM host comparison (milestone 8): `cifar_mobilenet` agreed on all 1,000 predicted classes but 13 of 10,000 raw output values differed by one. Diagnosis in `results/notes/tflm_mismatch.md` traced all of it to the requantization multipliers; the fix is the float32-scale rule.
3. Scale study, then extended on 2026-10-21/22 from 8 trained graphs to <!-- macro:ScaleRndTrainedModels -->24 trained graphs of <!-- macro:ScaleRndTrainedArchs -->3 architectures plus <!-- macro:ScaleRndRandinitModels -->18 untrained controls (`results/notes/evidence_audit_2026-10-21.md`, item 9).
4. 2026-10-10: `docs/SPEC.md` was committed with one falsifiable statement (below), after an adversarial review ("plan attack") of 17 findings (`docs/DECISIONS.md`).
5. 2026-10-13/14: first board captures. 2026-10-21: an audit of those captures found problems that are disclosed in section 5.
6. 2026-11-05 to 11-07: a one-page abstract for CODAI 2027 (deadline 2026-11-15 AoE), reviewed in four simulated program-committee rounds (section 6).

## 1.3 The pre-registered claim

**Where and when.** `docs/SPEC.md`, section 2, committed as `34bd0a7` on 2026-10-10 14:52 (`results/notes/evidence_audit_2026-10-21.md`, item 7); the earlier commit `34bd793` the same day introduced the first version, and `34bd0a7` is the revision after the plan attack. The first board capture is dated 2026-10-13 (ESP32-S3, committed in `29322f3` on 2026-10-13 17:19; RP2040 in `d0e5d2d`, 2026-10-14). So the claim predates the first capture by three days. Commit time stamps are what a reader can check in the named repository; an anonymised paper cannot show them.

**The statement (paraphrased from SPEC section 2).** On an RP2040 (Cortex-M0+ at 125 MHz) and an ESP32-S3 (Xtensa LX7 at 240 MHz), running the same int8 `mnist_cnn` and `cifar_mobilenet` graphs over the same flash-resident test images, built with the same compiler and optimisation level, mcugrad's generated C99 has:

- **L (latency):** a lower median per-inference latency than TFLM with its portable reference kernels;
- **R (peak RAM):** a lower peak RAM (static `.data` plus `.bss` plus stack high-water) than TFLM with either reference or vendor kernels;
- **F (flash):** less model-plus-runtime flash than TFLM with either kernel set;
- **A (output):** the same output as TFLM's reference kernels, checked by accuracy and by a hash over every output byte.

**Refutation rule (SPEC section 2).** One failing leg in one (board, model) cell refutes the claim; no averaging. A latency win whose five run-medians overlap is "inconclusive", not "holds". There are 2 boards times 2 models times 4 legs = 16 verdicts. Vendor-kernel latency (CMSIS-NN, ESP-NN) and every onnx2c figure are **reported, not claimed**. The SPEC states in advance that the scalar C will probably lose to ESP-NN on the ESP32-S3 and that the paper will say so.

**Verdicts (from `paper/tables/numbers.tex`, computed by `claim_macros` in `bench/make_tables.py` from `results/device.csv` and `results/sizes/linkmap.csv`).** Overall: `holds`. Holds <!-- macro:DevClaimLegsHolds -->16, refuted <!-- macro:DevClaimLegsRefuted -->0, inconclusive <!-- macro:DevClaimLegsInconclusive -->0, pending <!-- macro:DevClaimLegsPending -->0.

| Cell | L latency | R peak RAM | F flash | A output |
|---|---|---|---|---|
| RP2040, mnist_cnn | holds | holds | holds | holds |
| RP2040, cifar_mobilenet | holds | holds | holds | holds |
| ESP32-S3, mnist_cnn | holds | holds | holds | holds |
| ESP32-S3, cifar_mobilenet | holds | holds | holds | holds |

**What the verdict does and does not mean (read this before presenting it).**

- The latency bar is **low by design**: reference kernels are portable C with run-time bounds handling. The brief and three reviewers say so (section 6). The more impressive comparison, against CMSIS-NN, was deliberately **not** registered.
- F, the static part of R, and host-side A were already known when the claim was written (the paper says so): it is an acceptance test written before the board data, not a blind prediction of unknown numbers. L, the stack part of R, and on-device A were genuinely unknown.
- Two departures from the written protocol inflate TFLM's figures and change **no** verdict: TFLM's arena was left at its shipped size (RAM leg decided against the shipped capacity, and re-checked with the arena tightened by arithmetic: <!-- macro:DevClaimRTightHolds -->4 of 4 cells hold, smallest margin <!-- macro:DevClaimRTightMinMarginPct -->6.8%, ESP32-S3 `mnist_cnn`); and the captured ESP32-S3 images kept ESP-IDF assertions on (section 5).
- The 16 verdicts are not 16 independent confirmations: they share one compiler, one harness and one pair of graphs, and each board type is one physical unit.

## 1.4 The other claims, and what became of each

| Claim | Where made | Verdict now | Evidence |
|---|---|---|---|
| **C1** less model-plus-runtime flash than TFLM (both kernel sets) and than onnx2c | `docs/SPEC.md` §1 | Holds against TFLM in all 4 cells (leg F). Against onnx2c: smaller on the RP2040 by a small margin (<!-- macro:LinkmapRpMcugradMnistCnnModelRuntimeKb -->15 against <!-- macro:LinkmapRpOnnxTwocMnistCnnModelRuntimeKb -->18 KB; <!-- macro:LinkmapRpMcugradCifarMobilenetModelRuntimeKb -->61 against <!-- macro:LinkmapRpOnnxTwocCifarMobilenetModelRuntimeKb -->65 KB); a **tie** on the ESP32-S3 (<!-- macro:LinkmapEspMcugradMnistCnnModelRuntimeKb -->14 and <!-- macro:LinkmapEspOnnxTwocMnistCnnModelRuntimeKb -->14 KB; <!-- macro:LinkmapEspMcugradCifarMobilenetModelRuntimeKb -->62 and <!-- macro:LinkmapEspOnnxTwocCifarMobilenetModelRuntimeKb -->62 KB) | `results/sizes/linkmap.csv` |
| **C2** less static RAM than TFLM and onnx2c | SPEC §1 | Holds for peak RAM against TFLM even with the arena tightened (<!-- macro:DevClaimRTightHolds -->4 of 4); against onnx2c a large margin (<!-- macro:DevPeakRamRpMcugradCifarMobilenet -->32 against <!-- macro:DevPeakRamRpOnnxTwocCifarMobilenet -->204 KB on the RP2040, CIFAR-10) | `results/device.csv` |
| **C3** identical int8 output to TFLM | SPEC §1 | Holds on the host (every logit of <!-- macro:HostTflmNMnistCnn -->1,000 MNIST and <!-- macro:HostTflmNCifarMobilenet -->400 CIFAR-10 images) and on all three boards by output hash (`600e5883` MNIST, `5c4dc2f0` CIFAR-10) | `results/device.csv`, `results/host_bitexact.csv` |
| **C4** fewer instructions than TFLM reference kernels (QEMU) | SPEC §1 | Holds as instruction counts: ARMv6-M <!-- macro:EmuArmRatioCifarMobilenet -->3.05 to <!-- macro:EmuArmRatioMnistCnn -->3.64 times fewer (QEMU, not latency). Later check: the emulated ARM ratio is within <!-- macro:EmuDevRatioMaxAbsDiffPctArm -->7.5% of the measured RP2040 latency ratio | `results/emulated.csv`; `EmuDevRatioDiffPct*` |
| **C5** no latency number | SPEC §1 | Closed on 2026-10-13/14 by the board runs | `results/device.csv` |
| **Prediction** scalar C loses to ESP-NN on the ESP32-S3 | SPEC §2 ("what is reported but not claimed"), `docs/PRIOR_ART.md` | **Confirmed**: TFLM with ESP-NN takes <!-- macro:DevLatRatioEspTflmMnistCnn -->0.47 and <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26 of mcugrad's time | `DevLatRatioEspTflm*` |
| **Hypothesis** the large Xtensa instruction ratio under QEMU was caused by flag and assertion asymmetry | `paper/journal/main.tex` (commit `2be624b`) | **Partly supported, not closed.** On the original ESP32 (LX6), built with assertions off, the reference-kernel ratios are <!-- macro:DevLatRatioLxSixTflmRefMnistCnn -->4.03 and <!-- macro:DevLatRatioLxSixTflmRefCifarMobilenet -->3.38, against <!-- macro:DevLatRatioEspTflmRefMnistCnn -->10.07 and <!-- macro:DevLatRatioEspTflmRefCifarMobilenet -->8.61 on the assertion-enabled ESP32-S3 images. A QEMU re-run under the corrected flags was attempted twice and did not finish under load, so the committed Xtensa counts keep their 2026-10-03 provenance | `results/notes/evidence_audit_2026-10-21.md` items 4 and 11 |
| **Exploratory finding** float64-derived multipliers change logits and classes (the float32-scale rule) | conference paper, abstract | **Not pre-registered.** Found by the first TFLM mismatch, then measured; the study design (quantize each graph both ways from identical calibration ranges and diff) was chosen after the finding. Supported by <!-- macro:ScaleRndAllModels -->42 graphs | `results/scale_rounding.csv` |
| **Abstract claim** "bit-identical to TFLM on every embedded test image" on the RP2040 | CODAI abstract | Holds for all **fused** captures; the unfused mcugrad capture has a different hash on purpose, because the unfused graph is a different integer program (`81654f18` MNIST, `b4e89f46` CIFAR-10) | `CLAIMS_LEDGER.md` section A |
| **Abstract claim** faster than TFLM with CMSIS-NN on one core | CODAI abstract | Holds on the RP2040 (<!-- macro:DevLatRatioRpTflmMnistCnn -->1.43, <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20); **not among the registered legs**; the CMSIS-NN build has no SIMD path on a Cortex-M0+ and runs part of the work on the second core | `DevLatRatioRpTflm*` |
| **Abstract claim** "on an ESP32-S3, TFLM's SIMD kernels stay faster" | CODAI abstract | Holds | `DevLatRatioEspTflm*` |
| **Abstract claim** a planner reaches the peak-liveness bound on every graph here | conference paper | Holds for the three graphs (arena equals the bound: <!-- macro:ArenaMnistCnn -->7,840, <!-- macro:ArenaCifarMobilenet -->20,480, <!-- macro:ArenaCifarResnetTiny -->49,152 bytes); this is a correctness check, not a planner result | `results/planner.csv` |
| **Abstract claim** residual add and ResNet-8 have no TFLM comparison | CODAI abstract and paper | **True, and stated as a limit.** The script exists but has not been run (section 5) | `GATE_STATUS.md` G4 |

Energy per inference was planned (schema in `results/energy.csv`, procedure in `docs/ENERGY_PROCEDURE.md`) and is **not measured**: every energy macro is `\todo{MEASURE}`. No energy claim is made anywhere.

---

# 2. Full method, stage by stage

The pipeline, in order: **train** (tensor, autograd, ops, C kernels) -> **trace** to a graph -> **five graph passes** -> **calibrate** -> **quantize to int8** -> **plan memory** -> **emit C99** -> **run on a board**. Beside it: the **bit-exact simulator** (Python version of the integer arithmetic), the **TFLite exporter** (to run the same int8 graph in TFLM), the **ONNX exporter** (for onnx2c), the **differential fuzzer**, and the **firmware harness**.

Each stage has an oracle, a second implementation it must agree with:

| Stage | Checked against | Evidence |
|---|---|---|
| Every operator's backward formula | finite differences in float64 | `tests/test_grad_*.py` |
| fp32 C training kernels | the pure-Python path | `tests/test_kernels_f32.py`, `tests/test_interp_c.py` |
| Traced graph | eager fp32 execution (bit-identical) | `results/ir.csv` |
| Each graph pass | eager fp32 execution (last-bit differences only) | `results/ir.csv` |
| Emitted C | the bit-exact simulator (zero byte mismatches) | `results/host_bitexact.csv` |
| Emitter on random networks | the simulator | `results/fuzz_codegen.csv` |
| Simulator and C | TFLM (an independent implementation) | `results/host_bitexact.csv`, device hashes |

For every decision below, three things are given: **why** it was taken, the **alternatives rejected**, and **what would change** if it had gone the other way. Where the repository does not record the alternatives that were weighed at the time, the entry says "alternatives not recorded" and then gives the obvious ones as the author's reconstruction, labelled as such. The only decisions with a written options table are in `docs/DECISIONS.md` (2026-10-10 and 2026-11-07).

## 2.1 Framework: tensors, autograd, operators, training

### D1. The core imports only the Python standard library and its own C kernels

- **What.** `mcugrad/` imports nothing but the standard library and `mcugrad._kernels` (C loaded through ctypes). NumPy is allowed only under `tests/` (as a reference oracle) and `mcugrad/data/` (dataset loading). No PyTorch, TensorFlow, JAX, tinygrad or ONNX anywhere (`CLAUDE.md`, hard rules).
- **Why.** So the whole numeric path from gradient to C can be read and tested in one place, and no library update changes results underneath the study. The paper's thesis depends on it: "one codebase buys a check between adjacent stages". NumPy's linear-algebra backend can change the order in which sums are accumulated from machine to machine, which would blur a study about last-bit differences (`DEFENSE_BRIEF.md`, Part 2).
- **Rejected.** NumPy everywhere (faster, but backend-dependent accumulation order); PyTorch (would make the "train to C in one codebase" argument empty and would import the thing being replaced).
- **If different.** Training would be orders of magnitude faster (the deployed CIFAR-10 network took <!-- macro:TrainCifarOneZeroSgdSZeroWallHours -->42.3 hours and the ResNet-8 <!-- macro:TrainCifarOneZeroResnetSgdSZeroWallHours -->101.7 hours on a shared machine), but the claim "every stage is tested against the one before it, in one codebase" would no longer be true, and the gradient tests would have had to compare against PyTorch, which the project forbids.

### D2. Tensor as a flat `array.array` plus shape, strides and an explicit layout tag

- **What.** `mcugrad/tensor.py`: `Tensor` holds a flat row-major `array.array` (typecode `'f'`, or `'d'` during gradient checks), a shape, and, for 4-D tensors, a layout string `"NCHW"` or `"NHWC"`. NCHW means batch, channel, height, width (channel first); NHWC puts channel last.
- **Why.** `array.array` is standard library and exposes a raw buffer that ctypes can hand to C without copying; making the layout part of the type stops silent mixing of layouts.
- **Rejected.** Alternatives not recorded; the obvious ones are nested Python lists (slow, not contiguous for C) and NumPy arrays (forbidden by D1).
- **If different.** With implicit layout, the NHWC normalisation pass (D9) could not check itself and a layout error would show only as wrong numbers.

### D3. Tape-based reverse-mode autograd with one hook that the tracer also uses

- **What.** Every operator ends by calling `tensor.result(data, shape, parents, backward, layout)`, which stores the parents and a backward function. `backward()` replays that record in reverse. The same `result()` function is the single place the graph tracer hooks into (when `tensor.TRACE` is a list it appends each call).
- **Why.** One place to get wrong, one place to test; and the traced graph is by construction the sequence of operations the training code really executed.
- **Rejected.** Alternatives not recorded; obvious ones are a separate symbolic graph-building API (two code paths to keep equal) and forward-mode differentiation (inefficient for many parameters).
- **If different.** Tracing would need a second description of each model, and "trace is bit-identical to eager" would be a weaker statement.

### D4. Every operator passes a float64 finite-difference test, tolerance rtol 1e-3, atol 1e-4

- **What.** `mcugrad/gradcheck.py` compares each operator's autograd gradient with central differences in float64 (the `DTYPE` switches from `'f'` to `'d'`), for conv in both layouts, groups=2, depthwise, stride 2 with padding, pooling, BatchNorm in train and eval, cross-entropy, and a whole small CNN. Milestone 1 recorded 125 gradient tests.
- **Why.** It catches a wrong backward formula with no reference framework in the loop. Float64 is used because float32 differences are too noisy for tolerances this tight.
- **Rejected.** Comparing against PyTorch gradients (forbidden by D1).
- **If different.** Without the float64 switch the tolerances would have to loosen by orders of magnitude. **Limit, stated in the paper:** the float64 check exercises the pure-Python path; the fp32 C kernels are separately tested against that path.

### D5. fp32 C kernels called through ctypes; the Python path stays as the oracle; plain loops with explicit fused multiply-add

- **What.** `mcugrad/_kernels/kernels.c`, built by `make kernels`: convolution, matrix multiply and pooling, forward and backward, as plain loops, no SIMD. Each multiply-accumulate uses `fmaf()` explicitly and the build passes `-ffp-contract=off`.
- **Why.** Pure Python is far too slow to train even a small CNN; the Python path remains as the reference. `fmaf` fixes the rounding of `a*b+c` in the source so results do not depend on whether the compiler fuses the operation: before commit `cd436c6`, Apple clang on arm64 fused some accumulations and not others, and GCC on x86-64 fused none, so results differed by compiler, instruction set and even vector versus remainder iteration (`docs/QA.md`, V1 and V2, citing `mcugrad/_kernels/kernels.c`).
- **Rejected.** Pure Python only (days per run); a C extension module or cffi (alternatives not recorded; ctypes needs no build step beyond `make kernels`).
- **If different.** Without `fmaf`, retraining on another machine would give different weights; as it stands, every committed CIFAR-10 run predates `cd436c6`, so **retraining at HEAD reproduces the committed checkpoints only statistically** (conference paper, Artifact paragraph). The C kernels are not bit-identical to the Python path (largest absolute logit difference about 7.6e-6 on MNIST, `docs/EXPLAINER.md` section 2.3), so "bit-identical trace" is defined against the Python path.

### D6. Training recipe: SGD with momentum, cosine schedule; the test split is also the validation split

- **What.** SGD, momentum 0.9, learning rate 0.05, batch 64, per-step cosine schedule; MNIST without weight decay or augmentation, 5 or 10 epochs; CIFAR-10 for <!-- macro:TrainCifarOneZeroSgdSZeroEpochs -->40 epochs with weight decay 5e-4, random crops from a 4-pixel pad and horizontal flips (`bench/train.py`, conference paper section "Experimental Setup"). Adam is implemented in `mcugrad/optim.py` but not used for the reported runs. Each run keeps the checkpoint with the best accuracy on the 10,000-image test split, which is also the only validation set.
- **Why.** A fixed recipe for all models; the networks are verification vehicles, not accuracy contenders.
- **Rejected.** A held-out validation split (not done; recorded in the paper as a limitation); Adam (alternatives not recorded for this choice).
- **If different.** Reported accuracies are slightly optimistic because of test-set selection. The optimism from *choosing the epoch* is bounded: on every completed run, best-epoch and final-epoch accuracy differ by at most <!-- macro:TrainBestFinalMaxGap -->0.11 percentage points (worst case ResNet-8). That bound does not cover choosing the recipe itself while looking at the test set.

### D7. The `.mcg` weight file format

- **What.** `mcugrad/io.py`: the bytes `MCG1`, a 32-bit little-endian header length, a JSON header describing every tensor (name, shape, dtype, offset, byte count) plus a `meta` block (seed, git SHA, epoch, validation accuracy, recipe), then the raw tensors, each 16-byte aligned; dtypes `f32`, `i8`, `i32`. `bench/train.py --resume` reads `meta` to validate a resumed run.
- **Why.** Standard-library only, self-describing, and the metadata ties a checkpoint to the commit that produced it. `CLAUDE.md` requires asking before choosing a file format; the options then considered were **not recorded** in the repository.
- **Rejected.** Obvious alternatives, labelled as reconstruction: Python pickle (unsafe to load, Python-only), NumPy `.npz` (needs NumPy), safetensors or ONNX (extra dependencies).
- **If different.** Only convenience; nothing in the results depends on the format.

### D8. Resumable training with the optimizer momentum reset

- **What.** Seeds 1 and 2 of CIFAR-10 and the ResNet-8 run were interrupted by host reboots and resumed from their best-validation checkpoint with the learning-rate schedule and data order replayed and **SGD momentum reset to zero** (optimizer state is not checkpointed). Seed 0, the deployed network, was not resumed. The ResNet-8 log has three header lines (the original run and two resumes); its logged epochs 11 to 13 were discarded and re-run (`docs/QA.md` B4; `results/MILESTONE_9.md` section 2).
- **Why.** Training takes days on one core; a reboot should not throw it away.
- **Rejected.** Restarting from scratch; checkpointing optimizer state (alternatives not recorded).
- **If different.** The seed spread of CIFAR-10 mixes seed and procedure, since only seeds 1 and 2 were resumed.

## 2.2 Graph IR and passes

### D9. Trace by running the model once; a single-level SSA graph; five passes in a fixed order

- **What.** `mcugrad/ir/trace.py` sets the module to eval mode, registers every parameter as a constant, runs one forward pass with the tracer hook on, and replays the recorded operations into a static single-assignment graph (each value is written once). Constant-only operations are folded at trace time; a 2-D reshape becomes `flatten`; adding a constant the size of one axis becomes `bias_add`; a BatchNorm in training mode raises an error; after construction the inferred shapes must reproduce every eager shape. The five passes run in this order from `mcugrad/ir/passes/__init__.py`: `fold_const`, `fold_bn`, `fuse`, `layout`, `dce`.
  1. **Constant folding** evaluates operations whose inputs are all constants.
  2. **BatchNorm folding** rewrites `conv -> BN` into a convolution with scaled weights `w' = w*gamma/sqrt(var+eps)` and shifted bias, so no BatchNorm exists at inference.
  3. **Fusion** turns `conv/matmul + bias_add + relu` chains into one node; a residual `add -> relu` becomes an add with a ReLU flag.
  4. **Layout normalisation** forces every 4-D activation to NHWC and inserts a transpose only where the outside (an NCHW input or the classifier head) expects the other order.
  5. **Dead-code elimination** deletes nodes and constants nothing reads (the original weights and BatchNorm statistics), so they never reach flash.
- **Why this order.** BatchNorm folding must precede fusion because after it BatchNorm no longer exists; the paper therefore says "BatchNorm folding into the preceding convolution or matmul" and "fusion of conv/matmul-bias-ReLU chains", not "conv-BN-ReLU fusion" (a reviewer's correction). Layout comes after fusion so fused nodes are converted once. Dead-code elimination is last because earlier passes leave dead constants.
- **Rejected.** Alternatives not recorded; obvious ones are TVM or MLIR as the IR (a dependency and a compiler stack larger than the project; `DEFENSE_BRIEF.md`), and no IR at all, emitting C straight from the modules (then fusion and planning have nothing to operate on). A multi-level IR was not needed because the op set is small.
- **If different.** Without folding BatchNorm, the int8 graph would carry BatchNorm layers that need their own quantization, and the C would be larger and slower.
- **Verification (`results/ir.csv`).** After each pass the graph is re-run through the reference interpreter and compared with eager fp32 on <!-- macro:IrMnistCnnN -->1,000 MNIST and <!-- macro:IrCifarMobilenetN -->100 CIFAR-10 images. The traced graph is bit-identical to eager (<!-- macro:IrMnistCnnTracedMismatch -->0 mismatching output values). BatchNorm folding is the one pass that changes bits, because it re-associates a floating-point product; after all passes <!-- macro:IrMnistCnnDceMismatch -->7,310 of 10,000 MNIST output values and <!-- macro:IrCifarMobilenetDceMismatch -->909 of 1,000 CIFAR-10 output values differ in the last bits, the largest relative error is 7.2e-4 on MNIST and 1.4e-4 on CIFAR-10 (macros `IrMnistCnnDceMaxRelErr`, `IrCifarMobilenetDceMaxRelErr`), dominated by logits near zero, and every image keeps its eager predicted class. Node counts: `mnist_cnn` <!-- macro:IrMnistCnnNodesTraced -->11 nodes down to <!-- macro:IrMnistCnnNodesDce -->8 (the two extra transposes are NHWC boundary conversions), `cifar_mobilenet` <!-- macro:IrCifarMobilenetNodesTraced -->43 down to <!-- macro:IrCifarMobilenetNodesDce -->16; constants <!-- macro:IrMnistCnnConstsTraced -->13 to <!-- macro:IrMnistCnnConstsDce -->6 and <!-- macro:IrCifarMobilenetConstsTraced -->68 to <!-- macro:IrCifarMobilenetConstsDce -->28.

### D10. NHWC is forced, not chosen per tensor

- **What.** The layout pass converts everything to channel-last. A reviewer asked for layout *selection*; the request was accepted as a wording fix: the pass forces NHWC.
- **Why.** The int8 kernels (`mg_int8.c`) are written for channel-last data, which keeps the per-pixel inner loops over channels contiguous.
- **Rejected.** Per-tensor layout selection (a cost-model search, out of scope). Keeping NCHW (alternatives not recorded).
- **If different.** Per-tensor selection might save the boundary transposes (`mnist_cnn` gains two nodes from them); nothing else.

## 2.3 Memory planner

### D11. Liveness intervals, size-descending first-fit, hill-climb refinement stopping at the peak-liveness bound

- **What.** `mcugrad/planner/`. Each intermediate tensor gets an interval of operator indices from its producer to its last consumer (`liveness.py`). Graph input and output are **outside** the arena (kernels read `input` and write `output` directly); `reshape` and `flatten` are aliases of their source. Three strategies place buffers into one arena with 16-byte alignment: **greedy by size** (TFLM's size-descending first-fit), **best fit** (Pisarchyk and Lee's greedy-by-size), and **hill climb** (up to 2,000 seeded random swaps of processing order, accepted if the peak does not get worse, stopping early when the peak equals the lower bound, in the style of TVM's USMP). The emitter uses hill climb. A fourth, `no_planner`, gives each tensor its own slot and exists only for the ablation.
- **The lower bound.** At any operator step, all live tensors must occupy disjoint bytes, so the arena can never be smaller than the largest total of simultaneously live (alignment-rounded) sizes. This is the "LOAD" bound of Buchsbaum et al. (STOC 2003) and the "maximum operator breadth" of Pisarchyk and Lee. To go below it one must reorder operators or change what operators do (in-place depthwise convolution, patch-based inference); mcugrad does neither.
- **Result.** All strategies reach the bound on all three graphs: arena <!-- macro:ArenaMnistCnn -->7,840, <!-- macro:ArenaCifarMobilenet -->20,480 and <!-- macro:ArenaCifarResnetTiny -->49,152 bytes. Without reuse: <!-- macro:ArenaNoPlannerMnistCnn -->13,328, <!-- macro:ArenaNoPlannerCifarMobilenet -->66,688, <!-- macro:ArenaNoPlannerCifarResnetTiny -->114,752 bytes; planning saves <!-- macro:PlannerSavingPctMnistCnn -->41.2%, <!-- macro:PlannerSavingPctCifarMobilenet -->69.3% and <!-- macro:PlannerSavingPctCifarResnetTiny -->57.2%. The hill climb performs zero iterations on every real graph because greedy already meets the bound. At the ResNet-8 peak, three 16,384-byte tensors are live and every size is a power-of-two multiple of the alignment, so they tile the arena exactly. The three strategies are shown to be different algorithms by `tests/test_planner.py::test_strategies_can_differ` on hand-built adversarial sets (greedy 2,096, best fit 2,272, hill climb 1,488 equal to the bound, on a nine-buffer set; `results/MILESTONE_4.md`).
- **Why.** Matching TFLM's own strategy makes the comparison fair, and hitting the bound is a certificate that the placement is optimal for that schedule.
- **Rejected.** No planner (arena <!-- macro:ArenaNoPlannerMnistCnn -->13,328 against <!-- macro:ArenaMnistCnn -->7,840 bytes); exact solvers (integer-programming planners); operator reordering. First-fit is not optimal in general (on interval graphs its worst-case ratio is at least 5), so reaching the bound is a property of these graphs, not of the algorithm.
- **If different.** On a network with a branchy or irregular graph the strategies could separate and the hill climb would matter. **The planner is not a research contribution;** the honest ablation is planner on versus off.

### D12. Hand-checked planner correctness: `check_plan`

- **What.** `check_plan` validates alignment, bounds and that no two lifetime-overlapping buffers share addresses, by an O(n squared) pair scan (marked with a `ponytail:` comment in the code, meaning a known ceiling), fine at a few hundred buffers.
- **Why.** The planner's result is only useful if the plan is valid; the scan is the independent check.
- **If different.** A sweep-line check would scale better; not needed at these sizes.

## 2.4 Calibration and int8 quantization

### D13. Post-training quantization (PTQ), not quantization-aware training (QAT)

- **What.** The trained fp32 weights are fixed; ranges are measured by running calibration images; the network is then converted.
- **Why.** PTQ is what most TFLM users do; it keeps the trained weights fixed so the exactness study has one variable; it loses almost nothing here (fp32 to int8 per-channel: MNIST <!-- macro:QuantFpAcc -->98.70% to <!-- macro:QuantIntPerChannelAcc -->98.69%, CIFAR-10 <!-- macro:QuantCifarMobilenetFpAcc -->83.34% to <!-- macro:QuantCifarMobilenetIntPerChannelAcc -->83.08%, on <!-- macro:QuantTestN -->10,000 test images; both differences are inside the 95% binomial half-widths of <!-- macro:QuantFpAccCi -->0.22 and <!-- macro:QuantCifarMobilenetFpAccCi -->0.73 percentage points).
- **Rejected.** QAT (better on harder models, but adds a training variable to the exactness study).
- **If different.** With QAT the float64-versus-float32 scale hazard would remain wherever float64 scales meet a float32 consumer; only the scales would differ.

### D14. TFLite's int8 scheme, exactly

- **What.** `mcugrad/quant/quantize.py`, fixed in `mcugrad/quant/QUANT.md`. Activations: int8, one scale and zero point per tensor (asymmetric): the range is widened to include zero, `scale = float32((hi - lo)/255)`, `zero_point = clamp(round(-128 - lo/scale), -128, 127)`. Weights: int8, one scale per output channel, symmetric (zero point 0), `scale_c = float32(max|w_c|/127)`, values clamped to [-127, 127]. Biases: int32 at scale `s_x * s_w,c`. Requantization: per channel `M_c = s_x * s_w,c / s_y`, encoded as a Q31 multiplier (a 31-bit fraction in [2^30, 2^31)) and a shift, applied with gemmlowp's saturating rounding doubling high multiply (SRDHM) followed by a rounding right shift (RDBPOT). A ReLU is absorbed by clamping the output at the output zero point. `add`, softmax, pooling, pad, transpose and reshape follow TFLite's rules for those operators (QUANT.md). The accumulator is `bias + sum((x - x_zp) * w)` in int32; padded taps are skipped, which equals padding with the zero point; average-pool division rounds half away from zero over in-bounds taps.
- **Why.** The only external integer oracle available without a board is TFLM; agreeing with it bit for bit means something only if the arithmetic is the same program. Any other scheme would make the comparison meaningless.
- **Rejected.** Per-tensor weights as the default (kept as an ablation: MNIST <!-- macro:QuantIntPerTensorAcc -->98.71%, CIFAR-10 <!-- macro:QuantCifarMobilenetIntPerTensorAcc -->83.21%, within noise; the published collapse of per-tensor MobileNets is on 1.0x-width ImageNet networks with 1,024 channels and is not shown at 16 to 128 channels, and the paper does not claim per-tensor is free in general); power-of-two scales (no multiplier needed, but not what a `.tflite` stores).
- **If different.** A different scheme (for example single rounding, or float requantization as onnx2c does) would be a different integer program; the float32-scale finding is measured for TFLite's double-rounding path only.

### D15. Calibration: global min/max over the first 512 training images

- **What.** `mcugrad/quant/calibrate.py` runs the fp32 graph over the first <!-- macro:QuantCalibN -->512 training images **in dataset order** (not a random sample) and records the global minimum and maximum of every activation; the calibration data is disjoint from the test set.
- **Why.** Simplest defensible choice; the study is about multiplier precision, not calibration quality.
- **Rejected.** Percentile, entropy (KL), mean-squared-error-optimal clipping, ACIQ, AdaRound and bias correction (all standard; none implemented; cited in Limitations).
- **If different.** Better calibration might improve accuracy on harder models; it is orthogonal to the bit-exactness claim.

### D16. Round every scale to float32 before deriving a multiplier (the float32-scale rule)

- **What.** `quantize.py::_f32(v)` packs a double into a 32-bit float and back; it is applied to each activation scale (`act_qparams`) and each weight scale (`_weight_scales`) at creation. The multiplier `M_c = s_x * s_w,c / s_y` is then computed in double from those three float32-exact numbers and decomposed by a frexp-style step into a Q31 mantissa and a shift, folding the case where the mantissa rounds to 2^31 into the shift, exactly as TFLM's `QuantizeMultiplier`.
- **Why.** A `.tflite` file stores every scale as a 32-bit float, and TFLM re-derives each multiplier from those stored values when it prepares the model. A producer that starts from 64-bit scales builds a slightly different integer program.
- **What is deliberately not rounded.** The int32 bias scale is the float64 product of two float32-exact scales; TFLM never computes with the stored bias scale, so only `s_x`, `s_w,c` and `s_y` need to be float32-exact. Across the study, <!-- macro:ScaleRndAllZpDiff -->0 zero points and <!-- macro:ScaleRndAllBiasDiff -->2 biases differ between the two variants (<!-- macro:ScaleRndTrainedWeightsDiff -->0 weights in trained graphs; <!-- macro:ScaleRndAllWeightsDiff -->2 in the controls).
- **Rejected.** Keeping float64 (what the quantizer did first). It is not wrong, it is a different integer program that disagrees with every TFLite consumer on some images. "Contract" means the convention one must match to agree, not the better choice.
- **If different.** The C would disagree with TFLM on a measurable fraction of images; see section 4.2.
- **Pinned by test.** `tests/test_quant_scales.py` checks that every stored scale is float32-exact and that recomputing the multipliers from the float32 scales read back from the exported flatbuffer reproduces the baked ones.

### D17. The double-rounding requantization path; no `shift > 30` clamp; shifts outside [-31, 31] rejected or flushed

- **What.** `requant(acc, mult, shift) = RDBPOT(SRDHM(acc << max(shift,0), mult), max(-shift,0))`, two roundings, as TFLite's default path. The quantizer has **no** clamp of `shift > 30` because TFLite applies it only under `TFLITE_SINGLE_ROUNDING` (it was removed during the TFLM diagnosis; it had never fired). A shift above 31 is rejected at quantization and emission, because a C shift of 32 or more on `int32_t` is undefined (`tests/test_quant_large_shift.py`); below -31 the multiplier flushes to (0, 0) as in TFLite.
- **Why.** To match TFLM bit for bit; to avoid undefined behaviour in C.
- **Rejected.** Single rounding (a different program); float requantization (what onnx2c does).
- **If different.** The rule would not be needed in the same form: single-rounding and float requantization diverge for other reasons.

### D18. Zero-point folding into the bias, with an int32 bound check

- **What.** The C computes `sum(x*w) + fbias` where `fbias = bias - x_zp * sum(w)` is computed at code-generation time. `int8ops.py::fold_bias` rejects any layer whose partial sums could leave int32 (bounded by `|fbias| + K*128*128`); padded taps add back `x_zp * w` (`mg_padsum_s8`). int32 suffices because each product is at most 2^14 in magnitude.
- **Why.** One fewer subtraction per multiply-accumulate in the inner loop; an exact integer identity, so no result changes.
- **Rejected.** TFLite's `(x - x_zp) * w` form inside the loop (slower; same results).
- **If different.** Same output, more instructions.

### D19. SRDHM as a closed form, split into 16-bit products on the Cortex-M0+

- **What.** `mg_srdhm` is written `floor((a*b + 2^30) >> 31)` (equivalence to gemmlowp's nudge form is argued in `mg_int8.h`, with the `INT32_MIN * INT32_MIN` case returning `INT32_MAX`). On ARMv6-M (`__ARM_ARCH_6M__`), which has no 32-by-32-to-64-bit multiply, four 16-by-16 products with hand-tracked carries replace a call to the library's 64-bit multiply (`MG_SRDHM_SPLIT16`). Per-channel requant parameters are computed once per channel, and convolution loops run output-channel pairs outer.
- **Why.** Fewer operations on the core where each costs most. Commit `5f51cf3` reports logits identical on every image on both instruction sets after this rewrite; in QEMU the ARMv6-M `mnist_cnn` fell from 3,917,679 to 2,732,632 instructions per image and `cifar_mobilenet` from 18,213,356 to 16,101,414 (`results/emulated.csv` and the commit message).
- **Rejected.** Using the compiler's 64-bit multiply (correct, slower on the M0+).
- **If different.** On a Cortex-M4 or larger the split is off and the 64-bit product compiles inline. That path is unbuilt and untested here (`docs/QA.md` V4 and V5).

## 2.5 The bit-exact simulator

### D20. A Python simulator of exactly the integer arithmetic the C executes

- **What.** `mcugrad/quant/sim.py::run_int8` executes every int8 node with the integer-only functions of `int8ops.py`; passing `ops=int8ops.load_c()` runs the same node sequence through the C kernels via ctypes. `tests/test_quant.py` asserts the two are byte-identical; `tests/test_int8_kernels.py` checks each kernel (including SRDHM and RDBPOT edge cases and limb-boundary cases for the 16-bit split) against a big-integer reference.
- **Why.** A host-side oracle for the C on thousands of images and for the fuzzer, and it lets the scale study run without a board. If Python and C agree byte for byte, the accuracy measured in Python is the accuracy of the C.
- **Rejected.** Comparing the C only to TFLM, which would make a TFLM-side quirk and a C bug indistinguishable.
- **If different.** Without it the scale study and the fuzzer would need a board or TFLM in the loop.
- **Limit.** The simulator and the emitter **share the quantizer**, so the simulator cannot detect a quantizer error. TFLM, which re-derives every multiplier from the stored scales, is the independent check on the integer program and the multiplier derivation, not on calibration or scale choice.

## 2.6 The C99 code generator

### D21. One freestanding C99 file: static arena, constant tables in flash, a straight-line `model_run()`

- **What.** `mcugrad/codegen/emit.py::emit(graph_int8, plan_strategy="hill_climb", alignment=16)` returns `model.h` and `model.c`; `emit_testset` returns `testset.h` and `testset.c` (labels, not logits, so the board computes its own accuracy). `model.c` contains, in order: the kernels this model actually calls (made `static`, taken from `mg_int8.h`), one `static int8_t mg_arena[MODEL_ARENA_BYTES]` aligned to 16 bytes, `static const` arrays for weights, biases, multipliers, shifts and softmax tables (so they live in flash, read in place), one `static void op_<i>_<op>()` per executed node with compile-time shapes and `mg_arena + OFFSET` pointers, and `void model_run(const int8_t *input, int8_t *output)` calling them in graph order. `model.h` exposes sizes and the input scale and zero point.
- **Constraints and how each is enforced.** C99, clean under `-Wall -Wextra -pedantic -Werror` (`hosttest.py`, CI cross-compiles every generated file); no `malloc`/`free` and no `float`/`double`/`math.h` (`tests/test_codegen.py` greps the file); no variable-length arrays (kernels use compile-time constants and `size_t` index math; not enforced by `-Werror=vla`, a reviewer's note); one static arena whose size equals the planner's peak; never links the maths library; exactly one exported symbol (`nm -g` shows only `model_run`); builds with host clang, `arm-none-eabi-gcc` and `xtensa-esp32s3-elf-gcc`.
- **The honest symbol statement.** Zero libc or libm symbols. On the Cortex-M0+, `mnist_cnn` references no external symbol and `cifar_mobilenet` references only `__aeabi_idiv`, a libgcc integer division helper (the core has no divide instruction; the pico-sdk routes it to the RP2040's hardware divider). Earlier text said "0 undefined symbols"; milestone 7 corrected it after cross-compiling.
- **Why.** Deterministic memory, no fragmentation, links on any bare-metal target, auditable with `size`. Compile-time shapes let the compiler unroll and constant-fold, and remove run-time dispatch and shape checks.
- **Rejected.** Heap allocation (what interpreters do; peak RAM then depends on allocator behaviour); generic kernels with run-time shapes (that is what TFLM's reference kernels are).
- **If different.** With run-time shapes the file could run any model but would be an interpreter in all but name; the flash and latency advantages would shrink.

### D22. Plain scalar C kernels, no intrinsics

- **What.** `mcugrad/codegen/kernels/mg_int8.c/.h`: loops only; per `CLAUDE.md`, no SIMD or intrinsics unless behind `#ifdef` with a scalar fallback (none are used).
- **Why.** Portability across Arm and Xtensa and auditability.
- **Rejected.** Calling CMSIS-NN or ESP-NN from the generated C (would make the output depend on vendor code and lose the "one file" property; a legitimate future option).
- **If different.** The ESP32-S3 losses (section 4.1) would shrink or disappear, at the cost of the single-file property; whether SIMD kernels could keep bit-identity is an open question a reviewer asked.

### D23. Graph input and output outside the arena; test set in a separate file

- **What.** Kernels read the input pointer and write the output pointer directly; the embedded test images live in `testset.c`, identical for every runtime.
- **Why.** The arena then holds only intermediates, so its size is the planner's peak; and every runtime reads the same images, so a difference can only be arithmetic.
- **If different.** Counting input and output in the arena would add their sizes to the arena figure.

## 2.7 The TFLite exporter and the ONNX exporter

### D24. A hand-written TFLite flatbuffer writer, no TensorFlow

- **What.** `bench/export_tflite.py` runs the same pipeline as the code generator (load `.mcg`, trace, optimise, calibrate on 512 images, quantize per channel) and serialises the int8 graph with `bench/tflite_export/` (the pip package `flatbuffers` 25.12.19, schema only) into `<model>.tflite` plus a C array and the exact TFLM op-resolver list. `mnist_cnn` is 13,296 bytes (10 ops, 22 tensors); `cifar_mobilenet` 68,000 bytes (23 ops, 60 tensors). The structure is verified by reflection (`tests/test_tflite_export.py`) because no TFLite interpreter need be installed; output is deterministic (byte-identical on re-export).
- **Why.** TensorFlow is forbidden by the project rules, and, more importantly, writing the file ourselves keeps the same weights, scales and zero points on both sides, so any difference can only be arithmetic.
- **Rejected.** The official TFLite converter (needs TensorFlow; its own calibration would produce different scales, so bit-identity could not be tested at all).
- **If different.** With the official converter the test would also cover the converter, but not isolate arithmetic. **What this costs:** the identity test does not check our quantizer against TFLite's; the abstract says "the TFLite converter is not in the loop". Whether models from the official converter reproduce the mismatch was asked by a reviewer; the answer is not measured (section 5).
- **Two real exporter bugs the TFLM comparison caught.** Fully-connected weights must be transposed `[K,N]` to `[N,K]` (per-channel axis 0); depthwise weights `[C,KH,KW,1]` must be transposed to `[1,KH,KW,C]`, not reshaped. The reshape bug made TFLM predict class 8 for all 1,000 images (106 of 1,000 correct, against 829 for mcugrad's first 1,000) (`results/MILESTONE_8.md`; regression tests `test_fc_weights_are_transposed_not_reshaped`, `test_depthwise_weights_are_transposed_not_reshaped`).

### D25. onnx2c through an ONNX quantize-dequantize (QDQ) export, with hand-encoded protobuf

- **What.** `bench/export_onnx.py` writes ONNX without the `onnx` package. onnx2c (commit `a037acc`, ONNX v1.19.0) cannot express this graph with integer operators: its `QLinearConv` rejects per-channel scales and its `ConvInteger` rejects grouped (depthwise) convolution. So the identical int8 weights, biases, scales and zero points are exported in QDQ form (`DequantizeLinear -> Conv(float32) -> Relu -> QuantizeLinear`), which onnx2c compiles to float32 convolutions over weights dequantized at run time.
- **Why.** onnx2c is the only other code generator that could be run on both boards.
- **Rejected.** Re-quantizing to per-tensor weights for `QLinearConv` (a different model, and depthwise would still be missing).
- **If different.** The row is a float32 reference point, not an int8 competitor, and is labelled `quant=int8_qdq`; its CIFAR-10 output hash differs between boards (it requantizes in float, so soft float on the RP2040 and fused multiply-add on the ESP32-S3 give different bytes).

## 2.8 The differential fuzzer

### D26. 1,000 seeded random CNNs, emitted C against the simulator

- **What.** `bench/fuzz_codegen.py` (`make fuzz`): each seed deterministically builds a random valid network from the supported operators (convolutions with kernel 1, 2, 3, 5 per axis, strides, paddings, groups, depthwise, optional BatchNorm and ReLU; pools; residual blocks with identity or projection skips; pads with value zero or non-zero; standalone ReLU; transposes; reshapes; flatten and one or two linear layers; optional softmax) and runs the shipped pipeline end to end, then 8 inputs (random bytes plus the quantized calibration inputs). A case fails if any stage raises, `model.c` contains forbidden constructs, the optimized fp32 graph differs from eager by more than 1e-3 relative, or any output byte differs from the simulator. `tests/test_fuzz_codegen.py` runs seeds 0 to 29 plus regression tests inside `make test`.
- **Result.** Re-run on the current kernels on 2026-10-21: <!-- macro:FuzzOk -->989 of <!-- macro:FuzzModels -->1,000 cases ok and compiled under `-Werror` (<!-- macro:FuzzCompileOk -->989), <!-- macro:FuzzBytesDiff -->0 differing bytes of <!-- macro:FuzzBytes -->199,808 over <!-- macro:FuzzInputs -->7,912 inputs; <!-- macro:FuzzRejected -->11 cases rejected before emission with `PadValueOutOfRange`, the quantizer's refusal of a constant pad value that its input's int8 range cannot represent. That is a documented refusal, not a compile failure (`results/notes/fuzz_codegen.md`: "ok 989, rejected 11"). The report-only check of fp32 against int8 shows argmax agreement on <!-- macro:FuzzFpArgmaxAgree -->3,118 of <!-- macro:FuzzFpArgmaxN -->3,155 comparisons.
- **What it found.** During development, four real bugs, all upstream of the kernels and all fixed: the tracer inferred a bias axis from tensor sizes; the layout pass transposed user transposes a second time; unused helpers broke clang `-Werror`; the quantizer replaced non-zero pad values with the zero point (`docs/QA.md` V38; paper). It found none in the kernels or the planner.
- **What it cannot find.** Anything the simulator and the C share: the quantizer and the multiplier derivation. It uses random weights and data, so it tests the compiler, never accuracy. It is narrower than NNSmith: it draws only supported operators, runs no sanitizer, and its oracle is the authors' own simulator. Its sensitivity has not been measured by a mutation test (injecting a one-step rounding change in the C only).
- **Why.** Differential testing is standard (Csmith for C compilers, NNSmith for deep-learning compilers); two implementations of one specification are each other's oracle.
- **Rejected.** Hand-built models only (what the project had before). Fuzzing against TFLM: not done; TFLM is checked on the two shipped models only.

## 2.9 The firmware harness and measurement protocol

### D27. One benchmark loop shared by every runtime and board

- **What.** `firmware/common/bench_main.c::mcugrad_bench_run()` prints `MCUGRAD_BEGIN` and run metadata, does one untimed warm-up inference (to warm the XIP cache), then `BENCH_RUNS` = 5 passes over all embedded test images, each `model_run` call timed individually; pass 0 counts correct predictions. The reported latency is the **median over the 5 passes of each pass's median per-image time** (the MLPerf Tiny style of five runs, report the median). It also prints, per pass, an **FNV-1a hash over every output byte** (computed outside the timed region) with a flag that every pass produced the same hash, the arena size, the stack high-water mark, static RAM and the measured clock. `firmware/tflm/common/tflm_main.cc` is the TFLM drop-in with the same output keys, and copies its input inside the timed region (so both runtimes time "flash input to logits"). `firmware/parse_uart.py` turns a log into a row; `bench/collect_static.py` merges it with `size -A`; `bench/make_tables.py` renders tables and macros. No value is typed.
- **Timers.** RP2040: the 1 MHz 64-bit hardware timer (the Cortex-M0+ has no cycle counter, so cycles are derived from microseconds). ESP32-S3: `esp_timer` and the cycle counter.
- **Why.** The same board hook files, test set, warm-up and median code for every runtime means a difference comes from the runtime.
- **Rejected.** Mean instead of median (outliers); timing a whole batch (hides per-image spread); comparing top-1 accuracy only (see D31).
- **If different.** Not using a median-of-passes protocol would lose the "inconclusive" rule (disjoint run-medians). In practice the five run-medians agree: the run spread rounds to <!-- macro:DevRpMcugradMnistCnnRunSpreadPct -->0.0% in every cell, because these in-order cores at a fixed clock are nearly cycle-deterministic; so the rule guards only against timer jitter, and five passes on one unit do not sample unit-to-unit variation.

### D28. Build flags, cores, and peak-RAM accounting

- **What.** RP2040 images are `-O3 -DNDEBUG`. On the Espressif parts the code under test compiles at `-O3` (ESP-IDF's and ESP-NN's own sources keep `-O2`); the benchmark task is pinned to core 0 and ESP-NN's dual-core mode is off. Peak RAM is static `.data` + `.bss` plus the stack high-water mark (a painted-stack scan on the RP2040, a FreeRTOS task mark on the Espressif boards); it excludes heap reservations, interrupt stacks and the second RP2040 core's stack, so it is a lower bound on what an image needs. Flash is attributed by the **linker map** to four groups (model constants, runtime code, platform, embedded test set) that sum to the ELF total; runtimes are compared on model plus runtime ("M+R").
- **Why.** Charging the pico-sdk, the C library and <!-- macro:LinkmapRpMcugradMnistCnnTestset -->785,000 bytes of test images to nobody isolates what a runtime actually costs; earlier drafts compared whole-image sizes and were dominated by the test set (a reviewer's "must fix").
- **Rejected.** Whole-image flash; flash by subtracting the test set (exact, but it hides the platform share: about a third of the early "model-only" gap was platform, `docs/QA.md` C4).
- **If different.** Whole-image size would make the runtimes look similar (the images are dominated by the shared test set).
- **Limit.** The linker merges string sections across objects, so TFLM's runtime flash is a lower bound.

### D29. FNV-1a over every output byte decides the correctness leg

- **What.** The hash of every output byte of a pass is printed by the board and compared with the host build's hash and across runtimes.
- **Why.** Accuracy and argmax hide single-image disagreements, which is exactly the finding of this work; a hash does not.
- **Rejected.** Top-1 accuracy equality alone (the test that the float32 finding shows is blind).
- **If different.** The float32 mismatch would have gone unnoticed on device, because accuracy is identical.

## 2.10 Evaluation design

### D30. Baselines: TFLM with vendor and reference kernels, and onnx2c

- **What.** Same int8 graph, same images, same hooks. TFLM is built four ways: reference kernels on the host; CMSIS-NN kernels on the RP2040 (pico-tflmicro `dfea53b`); ESP-NN kernels on the Espressif parts (esp-tflite-micro 1.3.8, ESP-NN 1.4.1); and reference kernels on the boards. onnx2c is the second baseline.
- **Why.** TFLM is what everyone compares to. Reference kernels isolate interpreter plus portable-kernel overhead; vendor kernels show what hand-tuned code buys. Both are needed because comparing scalar C only with CMSIS-NN would mix kernel quality with interpreter overhead.
- **Rejected / missing.** No int8 code-generator control (tflmc, microTVM AOT, TinyEngine): three review rounds asked for it; it is the first control for the full paper (gap G6a).
- **If different.** With tflmc (TFLM kernels without the interpreter) the 1.43x on the RP2040 could be split into interpreter cost and kernel quality.

### D31. The registered claim's latency bar is reference kernels; the CMSIS-NN comparison is reported, not registered

- **Why.** The claim was written before data, from prior work that made a win over ESP-NN on the ESP32-S3 unlikely, and a loss over vendor kernels would have refuted the claim on a board where it was always likely to fail. `docs/DECISIONS.md` (2026-10-10 "Scope of the falsifiable claim") records three options: (a) a latency claim against TFLM with vendor kernels, (b) against reference kernels with vendor reported but not claimed, (c) no latency claim; (b) was chosen because (a) is likely false on the ESP32-S3 and (c) would leave the question untested.
- **If different.** Choice (a) would have been refuted on the ESP32-S3 (TFLM with ESP-NN is faster there).

### D32. Why only 400 CIFAR-10 images on the device but 1,000 on the host

- **What.** The device test set holds <!-- macro:DevRpMcugradMnistCnnN -->1,000 MNIST and <!-- macro:DevRpMcugradCifarMobilenetN -->400 CIFAR-10 images (the host checks use 1,000 of each). Each CIFAR-10 image is 3,072 bytes of data plus one label byte; 1,000 would need 3,073,000 bytes of constant data, which fits neither board; 400 (<!-- macro:LinkmapRpMcugradCifarMobilenetTestset -->1,229,200 bytes) is the largest round figure that fits the tighter of the two (the ESP32-S3's default 1,536,000-byte application partition) (`docs/EXPLAINER.md` Q24).
- **If different.** More images would tighten the accuracy comparison, but the output hash already covers every embedded image.

### D33. QEMU emulation as a pre-board cross-check, never as latency

- **What.** Before the boards arrived, the cross-compiled images ran under QEMU: Cortex-M0 machine with the Pico's memory sizes (QEMU 11.1.1) and Espressif's `esp32s3` machine (9.2.2). All <!-- macro:EmuRuns -->12 runs produced int8 logits bit-identical to the host build on both instruction sets, so the 64-bit requantization path and the libgcc helpers are exact on both. ARM instructions are counted exactly by a 100-line TCG plugin; Xtensa uses the cycle counter under `-icount shift=0`, calibrated at <!-- macro:EmuXtInstrPerTick -->25 instructions per tick, quantised and not bit-reproducible run to run.
- **Result.** mcugrad retires <!-- macro:EmuArmRatioMnistCnn -->3.64 and <!-- macro:EmuArmRatioCifarMobilenet -->3.05 times fewer instructions than TFLM with reference kernels on ARMv6-M (QEMU counts, not latency); Xtensa <!-- macro:EmuXtRatioMnistCnn -->8.41 and <!-- macro:EmuXtRatioCifarMobilenet -->7.49 compare an `-O2` ESP-IDF image with an `-O3` one and are unexplained (the overall range is <!-- macro:EmuRatioMin -->3.1 to <!-- macro:EmuRatioMax -->8.4). The emulated ARM ratio later turned out to be within <!-- macro:EmuDevRatioMaxAbsDiffPctArm -->7.5% of the measured RP2040 latency ratio ( <!-- macro:EmuDevRatioDiffPctArmMnistCnn -->-7.5% and <!-- macro:EmuDevRatioDiffPctArmCifarMobilenet -->-6.9%, emulated relative to measured); on Xtensa it differs by up to <!-- macro:EmuDevRatioMaxAbsDiffPctXt -->16.5%, with both sides confounded by assertions.
- **Why not latency.** QEMU has no flash wait states, no XIP cache (which dominates real RP2040 latency for flash-resident weights), no pipeline model and no bus contention, so instructions per cycle differ between runtimes. QEMU counts never enter `results/device.csv`.
- **Rejected.** Reading speed from counts; waiting for the boards before testing correctness on the target instruction sets.

---

# 3. Setup: hardware, software, data, baselines

## 3.1 Hardware

| Board | Core and clock | Memory | Notes (source) |
|---|---|---|---|
| Raspberry Pi Pico (RP2040) | Arm Cortex-M0+, <!-- macro:DevRpMcugradMnistCnnClockMhz -->125 MHz (measured <!-- macro:DevRpMcugradMnistCnnClockMeasuredMhz -->125.0 MHz by the board's own frequency counter) | 264 KB SRAM, 2 MB flash read through an XIP cache | No SIMD, no hardware cycle counter (the DWT unit is absent); a hardware divider exists outside the core. The paper says "Raspberry Pi Pico WH"; the firmware CMake sets `PICO_BOARD pico` and `HARDWARE_TODO.md` says the plain Pico is what the images are built for. Which physical variant was used is therefore **not consistently recorded**; the chip is the same. |
| ESP32-S3 | Xtensa LX7, <!-- macro:DevEspMcugradMnistCnnClockMhz -->240 MHz (measured <!-- macro:DevEspMcugradMnistCnnClockMeasuredMhz -->240.0 MHz) | 512 KB SRAM, silicon revision v0.2, PSRAM unused; custom 3 MB application partition on a 4 MB flash configuration | Has SIMD extensions (used by ESP-NN) and a single-precision FPU. The console is UART0. |
| ESP32 (WROVER, LX6) | Xtensa LX6, 240 MHz | | A **third board, measured after the claim was registered and outside it**. ESP-NN has no SIMD path on it. onnx2c's `cifar_mobilenet` does not link there (its static RAM exceeds the chip's DRAM), hence the single missing cell. |

**One physical unit of each board type.** Unit-to-unit variation is not sampled. A published second RP2040 unit agreed within 0.075% on another workload, which suggests build configuration dominates variance (paper reference key `chhetri2026rp2040`; not read for this dossier), but that is not our measurement.

The host is an Apple-silicon Mac (arm64, macOS 27.0.1 per `docs/ENVIRONMENT.md`).

## 3.2 Software versions (all recorded; sources named)

| Item | Version | Source |
|---|---|---|
| Python | 3.14.5 (`docs/ENVIRONMENT.md`); the project requires 3.12 or later and CI runs 3.12, 3.13 and 3.14 | ENVIRONMENT.md, `CLAUDE.md` |
| NumPy (tests and dataset loading only) | 2.4.6 | ENVIRONMENT.md |
| pytest | 9.1.1 | ENVIRONMENT.md |
| ruff (lint) | 0.16.8 via `uvx` | MILESTONE_8 / Makefile |
| Host C compiler | Apple clang 21.0.0 | MILESTONE_8.md |
| RP2040 toolchain | Arm GNU Toolchain 15.3.Rel1, `arm-none-eabi-gcc` 15.3.1 (`-mcpu=cortex-m0plus -mthumb`) | ENVIRONMENT.md |
| pico-sdk | 2.1.1 | ENVIRONMENT.md |
| picotool | 2.3.1 | ENVIRONMENT.md |
| ESP-IDF | v5.5.5 (commit `b774170`) | `results/notes/esp32s3_build.md` |
| ESP32-S3 toolchain | IDF-pinned `xtensa-esp-elf-gcc` 14.2.0 (crosstool-NG esp-14.2.0_20260121); a bare 16.1.0 toolchain is also installed and used for compile checks | ENVIRONMENT.md |
| esptool / esp-idf-size | 4.12.0 / 1.7.1 | esp32s3_build.md |
| CMake | 4.4.3 | ENVIRONMENT.md |
| TFLM, host build (reference kernels) | `tensorflow/tflite-micro` at `9f638f1` (MILESTONE_8). The QEMU build of the TFLM reference kernels fetched kernel sources at tflite-micro `87d5152` (SHA-256 pinned). Which of the two the final host comparison used is stated in different files; both are recorded. | MILESTONE_8.md, `docs/EXPLAINER.md` 4.7 and 7.4 |
| TFLM on RP2040 | `raspberrypi/pico-tflmicro` at `dfea53b` | ENVIRONMENT.md, SPEC |
| TFLM on ESP32-S3 | `espressif/esp-tflite-micro` 1.3.8 with `esp-nn` 1.4.1 (the lock file `firmware/tflm/esp32s3/dependencies.lock` records esp-nn 1.4.1; `esp32s3_build.md` records the constraint `~1.3.0`) | paper, lock file |
| `flatbuffers` (pip, schema only) | 25.12.19 | MILESTONE_8.md |
| onnx2c | commit `a037acc` (2026-08-09), ONNX v1.19.0, protobuf 21.12 (build dependency only) | `results/notes/onnx2c_baseline.md` |
| QEMU | 11.1.1 (ARM, `-M microbit` with raised memory); Espressif build 9.2.2 for the ESP32-S3 | emulation.md |
| LaTeX | Tectonic 0.17.0 | ENVIRONMENT.md |

Test suite: 1,083 passed, 2 skipped at commit `e9f6283` (`PLAN.md`; the full suite takes on the order of 30 to 45 minutes). It was **not re-run for this dossier**.

## 3.3 Datasets and models

- **MNIST** (handwritten digits) and **CIFAR-10** (32 by 32 colour images, 10 classes), loaded with md5 verification under `mcugrad/data/`; dataset hashes in the training-log headers (MNIST `d18cfd466eb143ac...`, CIFAR-10 `67e12c2a5906880a...`). Test sets: <!-- macro:QuantTestN -->10,000 images each. Calibration: the first <!-- macro:QuantCalibN -->512 training images.
- **`mnist_cnn`**: <!-- macro:ParamsMnistCnn -->9,122 parameters; two 3-by-3 conv-BatchNorm-ReLU-maxpool stages and a linear head; trained in NCHW layout.
- **`cifar_mobilenet`**: <!-- macro:ParamsCifarMobilenet -->38,602 parameters; a MobileNet-v1-shaped network of six depthwise-separable blocks (depthwise 3-by-3 followed by pointwise 1-by-1), NHWC layout, chosen to exercise depthwise and pointwise int8 kernels, not to be a competitive classifier.
- **`resnet8`** (`cifar_resnet_tiny`): <!-- macro:ParamsCifarResnetTiny -->78,042 parameters; the topology of MLPerf Tiny's image-classification reference with BatchNorm in place of convolution biases. It enters only the scale study and the planner ablation (it has the only residual `add`).
- **Training results** (best accuracy on the test split; `results/logs/*.jsonl`): `mnist_cnn` seed 0 <!-- macro:TrainMnistSgdSZeroBestVal -->98.70% after <!-- macro:TrainMnistSgdSZeroEpochs -->5 epochs; across 3 seeds <!-- macro:SeedsMnistSgdBestValMean -->98.21% plus or minus <!-- macro:SeedsMnistSgdBestValCi -->2.26 (95% t-interval) because seed 1 reached only <!-- macro:TrainMnistSgdSOneBestVal -->97.16% (under-converged: its epoch-1 loss was three times the others'); with 10 epochs across 5 seeds <!-- macro:SeedsMnistSgdEOneZeroBestValMean -->98.64% plus or minus <!-- macro:SeedsMnistSgdEOneZeroBestValCi -->0.45. `cifar_mobilenet` <!-- macro:TrainCifarOneZeroSgdSZeroBestVal -->83.34% (deployed, seed 0, the lowest of 3 seeds: <!-- macro:TrainCifarOneZeroSgdSOneBestVal -->84.41% and <!-- macro:TrainCifarOneZeroSgdSTwoBestVal -->83.90%; mean <!-- macro:SeedsCifarOneZeroSgdBestValMean -->83.88 plus or minus <!-- macro:SeedsCifarOneZeroSgdBestValCi -->1.33, standard deviation <!-- macro:SeedsCifarOneZeroSgdBestValStd -->0.54). `resnet8` <!-- macro:TrainCifarOneZeroResnetSgdSZeroBestVal -->86.11% in fp32 at epoch <!-- macro:TrainCifarOneZeroResnetSgdSZeroBestEpoch -->38 (one seed, selected on the test split, never quantized, deployed or run on a board; no MLPerf Tiny claim). Wall times on a shared machine (indicative): <!-- macro:TrainMnistSgdSZeroWallHours -->1.1 h, <!-- macro:TrainCifarOneZeroSgdSZeroWallHours -->42.3 h, <!-- macro:TrainCifarOneZeroResnetSgdSZeroWallHours -->101.7 h. The 95% interval with only three seeds is wide because the t-multiplier for 2 degrees of freedom is 4.303.

## 3.4 Baselines: why they are fair, and where they are not

| Baseline | Why it is a fair comparison | Where it is not |
|---|---|---|
| **TFLM, reference kernels** (`tflm_ref`) | Same int8 graph, weights, scales, zero points, test images, board hook files, warm-up, median code; RP2040 images `-O3 -DNDEBUG`; single core. Isolates interpreter plus portable-kernel overhead. | It is the *low* bar: portable C written for correctness. On the ESP32-S3 the captured images kept ESP-IDF assertions on, so TFLM's reference kernels bounds-checked every tensor offset: those ratios (<!-- macro:DevLatRatioEspTflmRefMnistCnn -->10.07, <!-- macro:DevLatRatioEspTflmRefCifarMobilenet -->8.61) are upper bounds. |
| **TFLM with CMSIS-NN** (RP2040) | The kernels most RP2040 TFLM users get (via pico-tflmicro). | CMSIS-NN's fast paths use DSP/SIMD instructions that a Cortex-M0+ does not have, so it falls back to scalar code; and pico-tflmicro's matrix-multiply kernel runs part of the work on the **second core** (the flag `TF_LITE_PICO_MULTICORE` is defined unconditionally; the flashed CMSIS-NN images link that worker, the reference images do not). The comparison is single-core mcugrad against a partly dual-core TFLM, which understates mcugrad's per-core advantage; a single-core CMSIS-NN number does not exist. |
| **TFLM with ESP-NN** (ESP32-S3) | The vendor-optimised kernels for the part. | None needed to be fair, and mcugrad's scalar C loses to it (section 4.1). ESP-NN's dual-core mode is off. |
| **onnx2c** (float32 QDQ graph) | The only other code generator we could run on both boards; same images and hooks. | Not an int8 competitor: it runs float32 convolutions over dequantized weights, in soft float on the M0+. It is a float32 reference point. Its output is not bit-identical to the integer program, and its CIFAR-10 output differs between boards. |
| **Shipped TFLM arena** | TFLM's arena is a compile-time capacity whose requirement is known only at run time, so it ships at four times mcugrad's planned arena plus 16 KB (<!-- macro:DevTflmArenaCapacityMnistCnn -->47,744 and <!-- macro:DevTflmArenaCapacityCifarMobilenet -->98,304 bytes). | It is generous to mcugrad. The tables therefore also print the arena tightened to what TFLM reports using (<!-- macro:DevTflmArenaUsedRpTflmMnistCnn -->9,588 and <!-- macro:DevTflmArenaUsedRpTflmCifarMobilenet -->44,948 bytes on the RP2040); that figure is arithmetic on the logs, not a re-measurement, and the board-measured tightening has not been run (gap G5). |

TFLM is fed by **our own flatbuffer writer** (section D24). That keeps weights and scales identical on both sides, and it means the test checks TFLM's arithmetic against ours, not our quantizer against the TFLite converter.

---

# 4. Every result: the number, its source, what it means

All device numbers below were **measured on boards** (UART logs under `results/logs/device/`, merged by `bench/collect_static.py` into `results/device.csv`, rendered by `bench/make_tables.py`). All captures are dated 2026-10-13 (ESP32-S3) and 2026-10-14 (RP2040, ESP32). Each pass count is 5 and each median is the median of five run-medians. QEMU numbers are labelled QEMU.

## 4.1 On-device results

### RP2040 (Cortex-M0+, 125 MHz), median per-inference latency in milliseconds

| Runtime | `mnist_cnn` (n=<!-- macro:DevRpMcugradMnistCnnN -->1,000) | `cifar_mobilenet` (n=<!-- macro:DevRpMcugradCifarMobilenetN -->400) | Ratio to mcugrad (MNIST, CIFAR-10) |
|---|---|---|---|
| mcugrad (this work) | <!-- macro:DevRpMcugradMnistCnnMsMedian -->30.0 | <!-- macro:DevRpMcugradCifarMobilenetMsMedian -->179.5 | 1 |
| TFLM, CMSIS-NN | <!-- macro:DevRpTflmMnistCnnMsMedian -->42.8 | <!-- macro:DevRpTflmCifarMobilenetMsMedian -->215.6 | <!-- macro:DevLatRatioRpTflmMnistCnn -->1.43, <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20 |
| TFLM, reference kernels | <!-- macro:DevRpTflmRefMnistCnnMsMedian -->118.3 | <!-- macro:DevRpTflmRefCifarMobilenetMsMedian -->588.7 | <!-- macro:DevLatRatioRpTflmRefMnistCnn -->3.94, <!-- macro:DevLatRatioRpTflmRefCifarMobilenet -->3.28 |
| onnx2c (float32 QDQ, soft float) | <!-- macro:DevRpOnnxTwocMnistCnnMsMedian -->383.4 | <!-- macro:DevRpOnnxTwocCifarMobilenetMsMedian -->2480.1 | <!-- macro:DevLatRatioRpOnnxTwocMnistCnn -->12.76, <!-- macro:DevLatRatioRpOnnxTwocCifarMobilenet -->13.81 |

Source: `results/device.csv` (column `us_median`), macros `DevRp*MsMedian`, `DevLatRatioRp*`. Ratios are computed from unrounded medians, so they may not reproduce exactly from the rounded cells (a reviewer's note). **Meaning.** On this core, straight-line scalar C with compile-time shapes beats TFLM even with CMSIS-NN kernels that use both cores. The registered comparison is the reference-kernel row (<!-- macro:DevLatRatioRpTflmRefMnistCnn -->3.94 and <!-- macro:DevLatRatioRpTflmRefCifarMobilenet -->3.28 times), where the five run-medians are disjoint so the verdict is "holds", not "inconclusive". Run-to-run spread is <!-- macro:DevRpMcugradMnistCnnRunSpreadPct -->0.0% of the median in every cell (these cores are nearly cycle-deterministic). onnx2c is two orders of magnitude slower because it executes float32 arithmetic in software on a core with no floating-point unit.

### ESP32-S3 (Xtensa LX7, 240 MHz), median latency in milliseconds

| Runtime | `mnist_cnn` | `cifar_mobilenet` | TFLM-or-onnx2c time divided by mcugrad's |
|---|---|---|---|
| mcugrad | <!-- macro:DevEspMcugradMnistCnnMsMedian -->14.4 | <!-- macro:DevEspMcugradCifarMobilenetMsMedian -->99.7 | 1 |
| TFLM, ESP-NN (SIMD) | <!-- macro:DevEspTflmMnistCnnMsMedian -->6.7 | <!-- macro:DevEspTflmCifarMobilenetMsMedian -->25.9 | <!-- macro:DevLatRatioEspTflmMnistCnn -->0.47, <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26 |
| TFLM, reference kernels (assertions on: **upper bound**) | <!-- macro:DevEspTflmRefMnistCnnMsMedian -->144.9 | <!-- macro:DevEspTflmRefCifarMobilenetMsMedian -->858.7 | <!-- macro:DevLatRatioEspTflmRefMnistCnn -->10.07, <!-- macro:DevLatRatioEspTflmRefCifarMobilenet -->8.61 |
| onnx2c (float32 QDQ, hardware FPU) | <!-- macro:DevEspOnnxTwocMnistCnnMsMedian -->16.3 | <!-- macro:DevEspOnnxTwocCifarMobilenetMsMedian -->85.2 | <!-- macro:DevLatRatioEspOnnxTwocMnistCnn -->1.13, <!-- macro:DevLatRatioEspOnnxTwocCifarMobilenet -->0.85 |

A ratio below 1 means the other runtime is **faster** than mcugrad. **These are the losses.** TFLM with Espressif's SIMD kernels is faster by roughly 2 times (MNIST) and 4 times (CIFAR-10) (derived: the reciprocals of <!-- macro:DevLatRatioEspTflmMnistCnn -->0.47 and <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26). onnx2c's float32 build is also faster than mcugrad on `cifar_mobilenet` (<!-- macro:DevLatRatioEspOnnxTwocCifarMobilenet -->0.85, i.e. onnx2c takes 85% of mcugrad's time). The paper's explanation, which is an inference, not a profile: the LX7 has a single-precision FPU, mcugrad's 64-bit requantization product compiles to two inline multiplies, so the gap lies in the multiply-accumulate loop, where onnx2c uses fused multiply-add and mcugrad must sign-extend every loaded byte. A per-layer profile on the board has not been done.

### ESP32 (LX6, outside the claim), TFLM time divided by mcugrad's

| | MNIST | CIFAR-10 |
|---|---|---|
| TFLM with ESP-NN (no SIMD path on this chip) | <!-- macro:DevLatRatioLxSixTflmMnistCnn -->1.83 | <!-- macro:DevLatRatioLxSixTflmCifarMobilenet -->1.21 |
| TFLM reference kernels (built with `NDEBUG`) | <!-- macro:DevLatRatioLxSixTflmRefMnistCnn -->4.03 | <!-- macro:DevLatRatioLxSixTflmRefCifarMobilenet -->3.38 |
| onnx2c | <!-- macro:DevLatRatioLxSixOnnxTwocMnistCnn -->1.03 | does not link (MEASURE) |

**Meaning.** Among scalar int8 kernel sets measured (reference kernels, CMSIS-NN on the M0+, ESP-NN on the LX6), mcugrad's scalar C is faster than all of them; it loses only to ESP-NN's SIMD path on the LX7. The LX6 reference ratios (<!-- macro:DevLatRatioLxSixTflmRefMnistCnn -->4.03, <!-- macro:DevLatRatioLxSixTflmRefCifarMobilenet -->3.38) and the RP2040's (<!-- macro:DevLatRatioRpTflmRefMnistCnn -->3.94, <!-- macro:DevLatRatioRpTflmRefCifarMobilenet -->3.28) are the like-for-like reference-kernel numbers because those builds use `NDEBUG`.

### Flash: model plus runtime (KB, from the GNU linker map)

| Runtime | RP2040 MNIST | RP2040 CIFAR-10 | ESP32-S3 MNIST | ESP32-S3 CIFAR-10 |
|---|---|---|---|---|
| mcugrad | <!-- macro:LinkmapRpMcugradMnistCnnModelRuntimeKb -->15 | <!-- macro:LinkmapRpMcugradCifarMobilenetModelRuntimeKb -->61 | <!-- macro:LinkmapEspMcugradMnistCnnModelRuntimeKb -->14 | <!-- macro:LinkmapEspMcugradCifarMobilenetModelRuntimeKb -->62 |
| TFLM, vendor kernels | <!-- macro:LinkmapRpTflmMnistCnnModelRuntimeKb -->93 | <!-- macro:LinkmapRpTflmCifarMobilenetModelRuntimeKb -->143 | <!-- macro:LinkmapEspTflmMnistCnnModelRuntimeKb -->84 | <!-- macro:LinkmapEspTflmCifarMobilenetModelRuntimeKb -->156 |
| TFLM, reference kernels | <!-- macro:LinkmapRpTflmRefMnistCnnModelRuntimeKb -->72 | <!-- macro:LinkmapRpTflmRefCifarMobilenetModelRuntimeKb -->110 | <!-- macro:LinkmapEspTflmRefMnistCnnModelRuntimeKb -->69 | <!-- macro:LinkmapEspTflmRefCifarMobilenetModelRuntimeKb -->122 |
| onnx2c | <!-- macro:LinkmapRpOnnxTwocMnistCnnModelRuntimeKb -->18 | <!-- macro:LinkmapRpOnnxTwocCifarMobilenetModelRuntimeKb -->65 | <!-- macro:LinkmapEspOnnxTwocMnistCnnModelRuntimeKb -->14 | <!-- macro:LinkmapEspOnnxTwocCifarMobilenetModelRuntimeKb -->62 |

Source: `results/sizes/linkmap.csv` (22 links; every group sums to the ELF total from `size -A`). **Meaning.** The gap to TFLM is runtime code. On the RP2040 `mnist_cnn`: model constants <!-- macro:LinkmapRpMcugradMnistCnnModel -->9,472 bytes (mcugrad) against <!-- macro:LinkmapRpTflmMnistCnnModel -->13,304 (TFLM, which also carries the flatbuffer structure); runtime code <!-- macro:LinkmapRpMcugradMnistCnnRuntime -->5,492 against <!-- macro:LinkmapRpTflmMnistCnnRuntime -->81,816 bytes; platform (SDK, C library, harness) <!-- macro:LinkmapRpMcugradMnistCnnPlatform -->40,004 against <!-- macro:LinkmapRpTflmMnistCnnPlatform -->82,512 bytes; the shared test set <!-- macro:LinkmapRpMcugradMnistCnnTestset -->785,000 bytes. The platform outweighs both, which is why model-plus-runtime is the comparison. Against onnx2c, flash is **not** a win: a few KB on the RP2040 and a tie on the ESP32-S3, because onnx2c's QDQ graph keeps int8 weights in flash and dequantizes at run time. The linker merges string sections, so TFLM's runtime figure is a lower bound.

### Peak RAM (KB: static RAM plus stack high-water mark)

| Runtime | RP2040 MNIST | RP2040 CIFAR-10 | ESP32-S3 MNIST | ESP32-S3 CIFAR-10 |
|---|---|---|---|---|
| mcugrad | <!-- macro:DevPeakRamRpMcugradMnistCnn -->24 | <!-- macro:DevPeakRamRpMcugradCifarMobilenet -->32 | <!-- macro:DevPeakRamEspMcugradMnistCnn -->31 | <!-- macro:DevPeakRamEspMcugradCifarMobilenet -->38 |
| TFLM vendor, shipped arena | <!-- macro:DevPeakRamRpTflmMnistCnn -->67 | <!-- macro:DevPeakRamRpTflmCifarMobilenet -->111 | <!-- macro:DevPeakRamEspTflmMnistCnn -->71 | <!-- macro:DevPeakRamEspTflmCifarMobilenet -->116 |
| TFLM vendor, arena tightened (arithmetic) | <!-- macro:DevPeakRamTightRpTflmMnistCnn -->29.4 | <!-- macro:DevPeakRamTightRpTflmCifarMobilenet -->59.2 | <!-- macro:DevPeakRamTightEspTflmMnistCnn -->33.4 | <!-- macro:DevPeakRamTightEspTflmCifarMobilenet -->63.6 |
| TFLM reference, shipped | <!-- macro:DevPeakRamRpTflmRefMnistCnn -->66 | <!-- macro:DevPeakRamRpTflmRefCifarMobilenet -->111 | <!-- macro:DevPeakRamEspTflmRefMnistCnn -->70 | <!-- macro:DevPeakRamEspTflmRefCifarMobilenet -->115 |
| TFLM reference, tightened (arithmetic) | <!-- macro:DevPeakRamTightRpTflmRefMnistCnn -->28.9 | <!-- macro:DevPeakRamTightRpTflmRefCifarMobilenet -->58.7 | <!-- macro:DevPeakRamTightEspTflmRefMnistCnn -->33.0 | <!-- macro:DevPeakRamTightEspTflmRefCifarMobilenet -->62.9 |
| onnx2c | <!-- macro:DevPeakRamRpOnnxTwocMnistCnn -->96 | <!-- macro:DevPeakRamRpOnnxTwocCifarMobilenet -->204 | <!-- macro:DevPeakRamEspOnnxTwocMnistCnn -->103 | <!-- macro:DevPeakRamEspOnnxTwocCifarMobilenet -->211 |

Tightened = static RAM minus unused arena capacity plus stack; it is **arithmetic on the logs, not a measurement**. Margins of the RAM leg with the tightened arena: RP2040 MNIST <!-- macro:DevClaimRTightMarginPctRpMnistCnn -->16.8%, RP2040 CIFAR-10 <!-- macro:DevClaimRTightMarginPctRpCifarMobilenet -->45.8%, ESP32-S3 MNIST <!-- macro:DevClaimRTightMarginPctEspMnistCnn -->6.8% (the closest), ESP32-S3 CIFAR-10 <!-- macro:DevClaimRTightMarginPctEspCifarMobilenet -->38.9%. **Meaning.** The "fraction of TFLM's RAM" statement is only fully true against the shipped arena; against a tightened arena the margin is as small as <!-- macro:DevClaimRTightMinMarginPct -->6.8%, which is why the abstract says "less" and not "a fraction". Stack high-water marks are not comparable across boards and include harness and `printf` frames.

### Output identity and accuracy

- Every fused mcugrad capture and every TFLM capture (vendor and reference kernels, on all three boards) of a model reports the same output hash: `600e5883` for `mnist_cnn` and `5c4dc2f0` for `cifar_mobilenet` (macros `Dev*OutHash`). So the dual-core CMSIS-NN and the SIMD ESP-NN paths are bit-identical to the reference kernels on these models, and `DevTflmOptOutputDiffers*` reads `no` in all four cells. On the ESP32-S3, per-image logit dumps also match the host build image for image.
- The unfused mcugrad captures have different hashes (`81654f18`, `b4e89f46`) on every board, by construction: the unfused graph has extra requantization steps, so it is a different integer program. TFLM runs the fused graph.
- Accuracy on the embedded test sets: <!-- macro:DevRpMcugradMnistCnnAcc -->98.20% (<!-- macro:DevRpMcugradMnistCnnCorrect -->982 of <!-- macro:DevRpMcugradMnistCnnN -->1,000) and <!-- macro:DevRpMcugradCifarMobilenetAcc -->83.25% (<!-- macro:DevRpMcugradCifarMobilenetCorrect -->333 of <!-- macro:DevRpMcugradCifarMobilenetN -->400), the same for every runtime on the RP2040. The ESP32-S3 onnx2c `cifar_mobilenet` build scores <!-- macro:DevEspOnnxTwocCifarMobilenetAcc -->83.50%, and its CIFAR-10 hash differs between boards (`705d9171` RP2040, `5cb4b334` ESP32-S3); its MNIST hash `e552e08d` is the same on both boards but differs from the int8 hash `600e5883`. A float-requantizing build is not a reproducible integer program across hardware. Why onnx2c's RP2040 accuracy equals the int8 models': it runs the same int8 weights and activation ranges in float arithmetic, which on soft float happens to give the same predictions.
- Host side: on <!-- macro:HostTflmNMnistCnn -->1,000 MNIST and <!-- macro:HostTflmNCifarMobilenet -->400 CIFAR-10 images, TFLM's reference kernels agree with the generated C on every logit (accuracy <!-- macro:HostTflmAccMnistCnn -->98.20% and <!-- macro:HostTflmAccCifarMobilenet -->83.25%).

### Fusion ablation on the RP2040

| | Fused | Unfused |
|---|---|---|
| `mnist_cnn` latency (ms) | <!-- macro:DevRpMcugradMnistCnnMsMedian -->30.0 | <!-- macro:DevRpMcugradMnistCnnNofuseMsMedian -->41.5 |
| `cifar_mobilenet` latency (ms) | <!-- macro:DevRpMcugradCifarMobilenetMsMedian -->179.5 | <!-- macro:DevRpMcugradCifarMobilenetNofuseMsMedian -->255.2 |
| Arena (bytes) MNIST, CIFAR-10 | <!-- macro:CodegenMnistCnnArena -->7,840, <!-- macro:CodegenCifarMobilenetArena -->20,480 | <!-- macro:CodegenMnistCnnNofuseArena -->12,544, <!-- macro:CodegenCifarMobilenetNofuseArena -->32,768 (<!-- macro:CodegenMnistCnnNofuseArenaPct -->60.0% more on both) |
| Host int8 accuracy on 1,000 images (MNIST, CIFAR-10) | <!-- macro:CodegenMnistCnnIntAcc -->98.20%, <!-- macro:CodegenCifarMobilenetIntAcc -->82.90% | <!-- macro:CodegenMnistCnnNofuseIntAcc -->98.10%, <!-- macro:CodegenCifarMobilenetNofuseIntAcc -->82.70% |

Fusion is justified by latency and memory, **not by accuracy**. Paired over the embedded sets, fusion changes <!-- macro:PairedCifarMobilenetFusedNofuseChanged -->19 of <!-- macro:PairedCifarMobilenetFusedNofuseN -->400 CIFAR-10 predictions (<!-- macro:PairedCifarMobilenetFusedNofuseAOnlyCorrect -->7 correct only when fused, <!-- macro:PairedCifarMobilenetFusedNofuseBOnlyCorrect -->6 only when unfused; exact McNemar p = <!-- macro:PairedCifarMobilenetFusedNofuseMcnemarP -->1.00) and <!-- macro:PairedMnistCnnFusedNofuseChanged -->1 of <!-- macro:PairedMnistCnnFusedNofuseN -->1,000 MNIST predictions (p = <!-- macro:PairedMnistCnnFusedNofuseMcnemarP -->1.00). An earlier draft said unfused "drops" accuracy by <!-- macro:CodegenMnistCnnNofuseAccDrop -->0.10 and <!-- macro:CodegenCifarMobilenetNofuseAccDrop -->0.20 points; that is one and two images and was reworded to "differs by". The unfused graphs remain bit-exact against the simulator (<!-- macro:BitexactMnistCnnNofuseMismatch -->0 mismatches in <!-- macro:BitexactMnistCnnNofuseN -->1,000 MNIST and <!-- macro:BitexactCifarMobilenetNofuseMismatch -->0 in <!-- macro:BitexactCifarMobilenetNofuseN -->1,000 CIFAR-10 images).

## 4.2 The float32-scale study (the finding)

**The story.** After the C matched the simulator perfectly, the same int8 graph was exported to TFLite and run in TFLM on 1,000 images. All 1,000 predicted classes agreed, yet 13 of 10,000 raw output values differed by one (`cifar_mobilenet`; `mnist_cnn` had 0 of 10,000) (`results/MILESTONE_8.md`). Diagnosis (`results/notes/tflm_mismatch.md`): the first differing node on image 300 was a 1-by-1 convolution with one differing element out of 4,096. The accumulator, the shift and the zero points were identical; the multipliers differed: mcugrad's was 1092331821, TFLM's 1092331835, a relative difference of 1.282e-8. The product divided by 2^31 was 6463.499949 on one side and 6463.500032 on the other, so the first rounding (SRDHM) gave 6463 against 6464, and the second rounding (RDBPOT) turned that into an output of -78 against -77. The element straddled a rounding boundary twice. TFLM computes `(double)input_scale * filter_scale / (double)output_scale` from the **float32** scales stored in the flatbuffer; mcugrad had computed the same expression from **float64** scales. Rewriting only the multiplier arrays of `model.c` with TFLM's values gave 1,000 of 1,000 identical images and all 15 intermediate tensors identical, so the multiplier explains 100% of the discrepancy. At the same time it was found that 803 of 810 multipliers in `cifar_mobilenet` and all 34 in `mnist_cnn` differed from TFLM's: the earlier `mnist_cnn` agreement was **luck**.

**The design.** `bench/bench_scale_rounding.py` quantizes every checkpoint twice from the same calibration ranges (float64 scales and float32-rounded scales), diffs the two int8 graphs (multipliers, weights, biases, zero points), then runs both through the simulator on the full test set and counts images with any differing int8 logit, differing logits, the largest difference in least-significant bits, class flips and accuracy. Trained checkpoints are each tested fused and unfused; untrained (random-initialisation) controls show the mechanism is not a property of one checkpoint.

**Aggregate result.**

| Quantity | Value |
|---|---|
| Graphs tested | <!-- macro:ScaleRndAllModels -->42: <!-- macro:ScaleRndTrainedModels -->24 trained (<!-- macro:ScaleRndTrainedCheckpoints -->12 checkpoints of <!-- macro:ScaleRndTrainedArchs -->3 architectures, each fused and unfused) and <!-- macro:ScaleRndRandinitModels -->18 untrained controls (<!-- macro:ScaleRndRandinitCheckpoints -->9 checkpoints) |
| Image evaluations | <!-- macro:ScaleRndAllNImages -->258,000 (trained: <!-- macro:ScaleRndTrainedNImages -->240,000) |
| Multipliers that differ, trained graphs | <!-- macro:ScaleRndTrainedMultsDiff -->11,880 of <!-- macro:ScaleRndTrainedNMults -->11,994 (<!-- macro:ScaleRndTrainedMultsDiffPct -->99.0%), each by at most 1.3e-7 relative (macro `ScaleRndTrainedMaxRelMult`) |
| Zero points that differ | <!-- macro:ScaleRndAllZpDiff -->0 |
| Biases that differ | <!-- macro:ScaleRndAllBiasDiff -->2 (all in trained graphs: `ScaleRndTrainedBiasDiff` is <!-- macro:ScaleRndTrainedBiasDiff -->2) |
| int8 weights that differ | <!-- macro:ScaleRndAllWeightsDiff -->2 (none in trained graphs; one weight of one untrained checkpoint, counted fused and unfused) |
| Trained graphs with at least one differing int8 logit | <!-- macro:ScaleRndTrainedGraphsWithDiff -->17 of <!-- macro:ScaleRndTrainedModels -->24; controls <!-- macro:ScaleRndRandinitGraphsWithDiff -->13 of <!-- macro:ScaleRndRandinitModels -->18; all <!-- macro:ScaleRndAllGraphsWithDiff -->30 of <!-- macro:ScaleRndAllModels -->42 |
| Trained: images with a differing logit | <!-- macro:ScaleRndTrainedImagesLogitDiff -->1,048 (<!-- macro:ScaleRndTrainedImagesDiffPct -->0.44%); controls <!-- macro:ScaleRndRandinitImagesLogitDiff -->63 (<!-- macro:ScaleRndRandinitImagesDiffPct -->0.35%) |
| Class flips (predicted class changes) | trained <!-- macro:ScaleRndTrainedArgmaxFlips -->6 of <!-- macro:ScaleRndTrainedNImages -->240,000; controls <!-- macro:ScaleRndRandinitArgmaxFlips -->1; all <!-- macro:ScaleRndAllArgmaxFlips -->7 |
| Largest logit difference | <!-- macro:ScaleRndAllMaxAbsLogitDiff -->2 least-significant bits |

The <!-- macro:ScaleRndTrainedMultsDiffPct -->99.0% is expected, not surprising: rounding three numbers to a 24-bit significand moves almost every 31-bit multiplier. The informative numbers are downstream: <!-- macro:ScaleRndTrainedGraphsWithDiff -->17 of <!-- macro:ScaleRndTrainedModels -->24 graphs, <!-- macro:ScaleRndTrainedImagesDiffPct -->0.44% of images, <!-- macro:ScaleRndTrainedArgmaxFlips -->6 flips in <!-- macro:ScaleRndTrainedNImages -->240,000.

**Per-graph rows (trained checkpoints, full 10,000-image test sets; source `results/scale_rounding.csv`, macros `ScaleRnd<label>*`).**

| Graph | Multipliers differing | Images with a differing logit | Logits differing | Max (LSB) | Class flips |
|---|---|---|---|---|---|
| CIFAR-10 MobileNet seed 0, fused (**deployed**) | <!-- macro:ScaleRndCifarOneZeroSgdSZeroMultsDiff -->803 of <!-- macro:ScaleRndCifarOneZeroSgdSZeroNMults -->810 | <!-- macro:ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff -->32 | <!-- macro:ScaleRndCifarOneZeroSgdSZeroLogitsDiff -->52 | <!-- macro:ScaleRndCifarOneZeroSgdSZeroMaxAbsLogitDiff -->1 | <!-- macro:ScaleRndCifarOneZeroSgdSZeroArgmaxFlips -->2 |
| same, unfused | <!-- macro:ScaleRndCifarOneZeroSgdSZeroNofuseMultsDiff -->2,403 of <!-- macro:ScaleRndCifarOneZeroSgdSZeroNofuseNMults -->2,420 | <!-- macro:ScaleRndCifarOneZeroSgdSZeroNofuseImagesLogitDiff -->133 | <!-- macro:ScaleRndCifarOneZeroSgdSZeroNofuseLogitsDiff -->352 | <!-- macro:ScaleRndCifarOneZeroSgdSZeroNofuseMaxAbsLogitDiff -->2 | <!-- macro:ScaleRndCifarOneZeroSgdSZeroNofuseArgmaxFlips -->1 |
| CIFAR-10 MobileNet seed 1, fused | <!-- macro:ScaleRndCifarOneZeroSgdSOneMultsDiff -->803 of <!-- macro:ScaleRndCifarOneZeroSgdSOneNMults -->810 | <!-- macro:ScaleRndCifarOneZeroSgdSOneImagesLogitDiff -->587 | <!-- macro:ScaleRndCifarOneZeroSgdSOneLogitsDiff -->1,441 | <!-- macro:ScaleRndCifarOneZeroSgdSOneMaxAbsLogitDiff -->2 | <!-- macro:ScaleRndCifarOneZeroSgdSOneArgmaxFlips -->1 |
| CIFAR-10 MobileNet seed 2, fused | <!-- macro:ScaleRndCifarOneZeroSgdSTwoMultsDiff -->808 of <!-- macro:ScaleRndCifarOneZeroSgdSTwoNMults -->810 | <!-- macro:ScaleRndCifarOneZeroSgdSTwoImagesLogitDiff -->73 | <!-- macro:ScaleRndCifarOneZeroSgdSTwoLogitsDiff -->174 | <!-- macro:ScaleRndCifarOneZeroSgdSTwoMaxAbsLogitDiff -->1 | <!-- macro:ScaleRndCifarOneZeroSgdSTwoArgmaxFlips -->1 |
| ResNet-8 seed 0, fused (**residual add**) | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroMultsDiff -->351 of <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroNMults -->355 | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroImagesLogitDiff -->128 | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroLogitsDiff -->391 | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroMaxAbsLogitDiff -->2 | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroArgmaxFlips -->1 |
| ResNet-8, unfused | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroNofuseMultsDiff -->935 of <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroNofuseNMults -->941 | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroNofuseImagesLogitDiff -->18 | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroNofuseLogitsDiff -->57 | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroNofuseMaxAbsLogitDiff -->2 | <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroNofuseArgmaxFlips -->0 |
| MNIST seed 0 (**deployed**), fused | <!-- macro:ScaleRndMnistSgdSZeroMultsDiff -->34 of <!-- macro:ScaleRndMnistSgdSZeroNMults -->34 | <!-- macro:ScaleRndMnistSgdSZeroImagesLogitDiff -->0 | <!-- macro:ScaleRndMnistSgdSZeroLogitsDiff -->0 | <!-- macro:ScaleRndMnistSgdSZeroMaxAbsLogitDiff -->0 | <!-- macro:ScaleRndMnistSgdSZeroArgmaxFlips -->0 |
| MNIST seed 1, fused | <!-- macro:ScaleRndMnistSgdSOneMultsDiff -->34 of <!-- macro:ScaleRndMnistSgdSOneNMults -->34 | <!-- macro:ScaleRndMnistSgdSOneImagesLogitDiff -->3 | <!-- macro:ScaleRndMnistSgdSOneLogitsDiff -->5 | <!-- macro:ScaleRndMnistSgdSOneMaxAbsLogitDiff -->1 | <!-- macro:ScaleRndMnistSgdSOneArgmaxFlips -->0 |
| MNIST seed 2, fused | <!-- macro:ScaleRndMnistSgdSTwoMultsDiff -->34 of <!-- macro:ScaleRndMnistSgdSTwoNMults -->34 | <!-- macro:ScaleRndMnistSgdSTwoImagesLogitDiff -->1 | <!-- macro:ScaleRndMnistSgdSTwoLogitsDiff -->1 | <!-- macro:ScaleRndMnistSgdSTwoMaxAbsLogitDiff -->1 | <!-- macro:ScaleRndMnistSgdSTwoArgmaxFlips -->0 |

Reading it:

- **Typical or worst?** The deployed CIFAR-10 network (32 images) is mid-range: seed 1 of the same recipe has <!-- macro:ScaleRndCifarOneZeroSgdSOneImagesLogitDiff -->587 images with a differing logit (about 6% of the test set). The per-image rate varies by orders of magnitude between checkpoints, so a pooled rate is not very meaningful; report per-graph counts.
- **Accuracy does not move.** On the deployed network the float64 and float32 accuracies are equal (<!-- macro:QuantCifarMobilenetIntPerChannelAcc -->83.08% both). Over the trained graphs the two accuracies differ by at most 0.0001 (one image in 10,000) in the rows where they differ (`results/scale_rounding.csv`, columns `acc_f64` and `acc_f32`). The two class flips of the deployed network cancel in accuracy, but the bench does not record **whether the two flips were one right-to-wrong plus one wrong-to-right or both wrong-to-wrong**: that is a gap.
- **The deployed MNIST network had zero differing images**, even though all <!-- macro:ScaleRndMnistSgdSZeroNMults -->34 multipliers differ; seeds 1 and 2 of the same recipe differ on <!-- macro:ScaleRndMnistSgdSOneImagesLogitDiff -->3 and <!-- macro:ScaleRndMnistSgdSTwoImagesLogitDiff -->1 images. The earlier agreement with TFLM was a property of one checkpoint, not of the construction.
- **Residual add is covered.** The trained ResNet-8, the only trained graph with an `add`, differs on <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroImagesLogitDiff -->128 of <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroNImages -->10,000 images and flips <!-- macro:ScaleRndCifarOneZeroResnetSgdSZeroArgmaxFlips -->1, so the hazard reaches the `add` requantization path. But the generated C for ResNet-8 has **no TFLM comparison**, so bit-identity there is not demonstrated.
- **More requantization steps are not a clean law.** Unfused graphs have three times as many multipliers; they diverge on more images for CIFAR-10 seed 0 (133 against 32) but on fewer for ResNet-8 (18 against 128). Do not claim a trend in depth.
- **Why a tiny change flips a logit.** The multiplier moves by at most about 1e-7 relative, so an output changes only when the exact product lies within that distance of a rounding boundary; per activation that is rare (<!-- macro:ScaleRndCifarOneZeroSgdSZeroActsDiffPpm -->23.2 differing activations per million on the deployed network, over the first 100 images), but a network computes tens of thousands of activations per image (about 66,826 for `cifar_mobilenet`), so some image will land on a boundary, and a one-step change early propagates (on image 300, 1 differing element at one node became 131 across the graph, `tflm_mismatch.md`).

**The rule.** Round every scale to float32, then derive the multiplier in double, as TFLM does. After it: host TFLM agrees with the generated C on every logit of every embedded image, and on the boards the hashes match.

**What the rule does not cover.** TFLite's double-rounding path only. Not single-rounding (`TFLITE_SINGLE_ROUNDING`, which also has a `shift > 30` clamp that mcugrad omits, unexercised because every shift in both models is at most 0); not float requantization (onnx2c); not vendor kernels with different accumulation order beyond what was tested (the CMSIS-NN and ESP-NN paths on these two models do match by hash); not `softmax` or `add` float32 behaviour on a board (argued from TFLite source for softmax; `add` has no TFLM check).

## 4.3 Host bit-exactness, fuzzing, graph passes, planner, quantization

- **Generated C against the simulator, host.** <!-- macro:BitexactMnistCnnMismatch -->0 mismatches in <!-- macro:BitexactMnistCnnN -->1,000 MNIST images and <!-- macro:BitexactCifarMobilenetMismatch -->0 in <!-- macro:BitexactCifarMobilenetN -->1,000 CIFAR-10 images; <!-- macro:BitexactCifarMobilenetRandinitMismatch -->0 in <!-- macro:BitexactCifarMobilenetRandinitN -->200 for an untrained CIFAR-10 network (kernel coverage only; its accuracy is chance). `results/host_bitexact.csv`. A mismatch means any differing argmax or int8 logit.
- **Fuzzer.** Section D26: <!-- macro:FuzzCompileOk -->989 compiled, <!-- macro:FuzzBytesDiff -->0 of <!-- macro:FuzzBytes -->199,808 bytes differ over <!-- macro:FuzzInputs -->7,912 inputs; <!-- macro:FuzzRejected -->11 documented rejections.
- **Graph passes.** Section D9; arena and node numbers there.
- **Planner.** Section D11; the planner is a correctness check, not a result.
- **Quantization accuracy.** fp32 to int8 per-channel: MNIST <!-- macro:QuantFpAcc -->98.70% to <!-- macro:QuantIntPerChannelAcc -->98.69% (per-tensor <!-- macro:QuantIntPerTensorAcc -->98.71%); CIFAR-10 <!-- macro:QuantCifarMobilenetFpAcc -->83.34% to <!-- macro:QuantCifarMobilenetIntPerChannelAcc -->83.08% (per-tensor <!-- macro:QuantCifarMobilenetIntPerTensorAcc -->83.21%), 10,000 images, seed 0, through the simulator (`results/quant.csv`, `paper/tables/quant.tex`). Every difference is inside the 95% binomial half-width (<!-- macro:QuantFpAccCi -->0.22 and <!-- macro:QuantCifarMobilenetFpAccCi -->0.73 points) and smaller than seed spread. The paired test needs per-image predictions, which the bench did not record, so the claim is only "no loss that this test set can detect". Per-layer weight-only sensitivity: the largest drop is <!-- macro:QuantCifarMobilenetLayerPerChannelReluOneZeroDrop -->0.15 points (`QuantCifarMobilenetLayerPerChannelReluOneZeroDrop`), signs mixed, no depthwise layer stands out.
- **QEMU.** Section D33 (all labelled QEMU).
- **Training.** Section 3.3.

## 4.4 Negative, unexpected and failed results (collected)

1. **ESP32-S3: TFLM with ESP-NN is faster** (<!-- macro:DevLatRatioEspTflmMnistCnn -->0.47 and <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26 of mcugrad's time).
2. **ESP32-S3 CIFAR-10: onnx2c float32 is faster than mcugrad** (<!-- macro:DevLatRatioEspOnnxTwocCifarMobilenet -->0.85), and on MNIST it is slower (<!-- macro:DevLatRatioEspOnnxTwocMnistCnn -->1.13).
3. **Flash against onnx2c is a tie** on the ESP32-S3 (<!-- macro:LinkmapEspMcugradMnistCnnModelRuntimeKb -->14 and <!-- macro:LinkmapEspOnnxTwocMnistCnnModelRuntimeKb -->14 KB) and nearly so on the RP2040; the footprint advantage over a generator is in RAM, not flash.
4. **The ESP32-S3 reference-kernel ratios are inflated** (assertions on in the captured images); they are quoted only as upper bounds, and the abstract quotes none.
5. **TFLM's RAM leg decided against the shipped arena**; the tightened margin is as small as <!-- macro:DevClaimRTightMinMarginPct -->6.8%.
6. **No int8 code-generator control**, no TFLM comparison for ResNet-8, no energy.
7. **The deployed `mnist_cnn` showed no mismatch at all**: luck.
8. **Planner: no gain over plain greedy;** the hill climb never iterates.
9. **Per-tensor weights were not worse than per-channel** (the published collapse does not appear at this size); fusion does not change accuracy detectably.
10. **MNIST seed 1 under-converged at 5 epochs** (<!-- macro:TrainMnistSgdSOneBestVal -->97.16%).
11. **Early exporter bugs** (two) made TFLM predict one class for every image until fixed.
12. **The Xtensa QEMU re-run under corrected flags failed twice** under host load (`no MCUGRAD_DONE in log`); committed Xtensa counts keep their 2026-10-03 provenance and are not interpreted.
13. **A stale-size episode:** the flash and static-RAM numbers for mcugrad were captured on 2026-09-24 while `model.c` had been regenerated on 2026-10-03; they were rebuilt on 2026-10-10 (`docs/DECISIONS.md`). Then six RP2040 size files and the linker-map attribution turned out to predate the flashed images and were repaired on 2026-10-21 (audit items 1 and 2).
14. **Early drafts overclaimed** a "first" and described a speed-up from QEMU counts; all were corrected (section 6, `docs/QA.md` "things not to claim").

---

# 5. Threats to validity and limitations

## 5.1 Measurement and evidence problems found in the device runs (the 2026-10-21 audit, `results/notes/evidence_audit_2026-10-21.md`)

1. **ESP32-S3 images were built with ESP-IDF assertions on.** `firmware/esp32s3/sdkconfig.defaults` has set `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y` since commit `84b7d24` (2026-10-10), and `docs/SPEC.md` rule 4 requires `-O3` and `NDEBUG` on every ESP32-S3 image. But the build directories the device runner reused were created on 2026-09-22/23, and ESP-IDF does not re-apply `sdkconfig.defaults` to an existing `sdkconfig`. So four ESP32-S3 build trees had assertions enabled (level 2) and no `-DNDEBUG`. `-O3` itself did apply to every translation unit of the code under test, so the optimisation level is like-for-like; the assertion setting is not. **Effect:** TFLM's reference kernels compile `TFLITE_DCHECK` into real checks unless `NDEBUG` is defined, and the reference convolutions index every element through `Offset()`, which carries four such checks. mcugrad's and onnx2c's generated C contains no assertions, so the asymmetry costs only TFLM. Evidence: TFLM reference kernels take <!-- macro:DevEspTflmRefCifarMobilenetUsMedian -->858,693 microseconds (`cifar_mobilenet`) and <!-- macro:DevEspTflmRefMnistCnnUsMedian -->144,858 (`mnist_cnn`) on the ESP32-S3, against <!-- macro:DevLxSixTflmRefCifarMobilenetUsMedian -->381,941 and <!-- macro:DevLxSixTflmRefMnistCnnUsMedian -->68,791 on the original ESP32 built with `NDEBUG` at the same 240 MHz, i.e. 2.25 and 2.11 times longer on the newer core, while mcugrad runs 1.13 and 1.19 times faster on the ESP32-S3 (audit item 4). The ESP32-S3 reference ratios (<!-- macro:DevLatRatioEspTflmRefMnistCnn -->10.07 and <!-- macro:DevLatRatioEspTflmRefCifarMobilenet -->8.61) are therefore **upper bounds**; the like-for-like ones are the RP2040's and the ESP32's. Leg L still holds under either reading. **Status: not repaired; needs the board.** The recapture script `bench/fullpaper_esp32s3_recapture.sh` exists and **has not been run** (gap G5).
2. **TFLM's arena was not right-sized on the boards.** The two-pass right-sizing (`make measure --tight-arena`) was not run; every TFLM capture ran with the shipped capacity (<!-- macro:DevTflmArenaCapacityMnistCnn -->47,744 and <!-- macro:DevTflmArenaCapacityCifarMobilenet -->98,304 bytes), reporting the arena it actually used (<!-- macro:DevTflmArenaUsedRpTflmMnistCnn -->9,588 and <!-- macro:DevTflmArenaUsedRpTflmCifarMobilenet -->44,948 bytes on the RP2040 for the vendor build). Leg R was decided against the shipped figure; the tightened figure is arithmetic on the logs (4 of 4 cells hold). The capture path was the per-board runners (`bench/device_run_rp2040.py`, `bench/device_run_esp32s3.py`), **not** `make measure`: no `.meta.json` provenance sidecar exists for these logs.
3. **TFLM with CMSIS-NN on the RP2040 is partly dual-core** (audit item 6), so the <!-- macro:DevLatRatioRpTflmMnistCnn -->1.43 and <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20 are single-core mcugrad against a partly two-core baseline, and the cause of the win is not separated into interpreter cost and kernel quality. No single-core CMSIS-NN number exists, because the flag is compiled in unconditionally in pico-tflmicro.
4. **No tag `fin-m2` exists** (the harness freeze). Harness version 2 is commit `c97ca91` with the stack-paint fix `38b9d35` (2026-10-10), before any capture and after the claim; every log prints `harness_version=2`. One later harness edit (`9075222`, 2026-10-13) adds an ESP8266-only path compiled out for the other boards. The ESP-IDF images were built from working trees that `idf.py` reported as dirty; **what the uncommitted changes were is not recorded.** The RP2040 logs carry no commit.
5. **Stale static-size files** were found and repaired (six RP2040 `.size` files and the linker-map attribution predated the flashed images); only static cells changed, no latency cell (audit items 1 and 2).
6. **One physical unit of each board type.** The five run-medians agree to 0.0% (<!-- macro:DevRpMcugradMnistCnnRunSpreadPct -->0.0%), so the "inconclusive" rule guards only against timer jitter; five passes on one unit do not sample unit-to-unit or build-to-build variation, and the 16 verdicts are not independent confirmations. Every latency verdict has a margin of at least <!-- macro:DevLatRatioRpTflmRefCifarMobilenet -->3.28 (reference kernels, RP2040 CIFAR-10) and the tightened RAM verdicts at least <!-- macro:DevClaimRTightMinMarginPct -->6.8%.
7. **Stack figures are not comparable across boards** and include the harness and `printf` frames. Interrupts during timing hit every runtime alike, so ratios are unaffected to first order. Peak RAM excludes heap reservations, interrupt stacks and the second RP2040 core's stack, so it is a lower bound.
8. **Energy is not measured.**
9. **The ESP32 (LX6)** third board was measured after the claim and is outside it.
10. **The `esp-tflite-micro` version is recorded two ways** (1.3.8 in the paper, the constraint `~1.3.0` in an older build note) and the host TFLM commit as `9f638f1` (milestone 8) and `87d5152` (the reference-kernel source fetch used for the QEMU build). The device runs use the versions in the table in section 3.2.

## 5.2 Methodological limitations

- **Bit-identity is arithmetic given our own quantized graph.** The `.tflite` file was written by our exporter; the official TFLite converter is not in the loop. If the exporter and the simulator shared a misreading of the specification, TFLM would agree with a program the converter never produces. No converter-made `.tflite` was ever imported (`docs/QA.md` V30). The exporter's two real bugs were caught by the comparison, which is evidence the comparison bites.
- **The simulator, the emitter and the fuzzer share the quantizer.** A quantizer error would be invisible to them; TFLM re-derives the multipliers from the stored scales, so it checks the multiplier derivation and the integer program, but not calibration or the choice of scale.
- **Two models, two boards (three with the ESP32), one dataset family.** A third model family and a RISC-V target are future work. Gap G6.
- **Residual add and ResNet-8 have no TFLM comparison** (gap G4; the script `bench/fullpaper_resnet8_tflm.sh` exists, was added on 2026-11-07, and **has not been run end to end**; only its `--help` was checked).
- **No int8 code-generator control** (tflmc, microTVM AOT, TinyEngine); three review rounds asked for it (gap G6a).
- **The finding is a characterization, not a discovery.** A CMSIS-NN test generator (helia-core-tester issue 215, September 2026) traced LSB errors to the precision of the same derivation. Our contribution is the measurement across <!-- macro:ScaleRndAllModels -->42 graphs and the observation that argmax and accuracy tests miss it.
- **The finding covers TFLite's double-rounding requantization only.**
- **Calibration is global min/max over 512 images**; training uses the test split as validation; seeds 1 and 2 and ResNet-8 were resumed with momentum reset; the deployed checkpoints were trained at commits `b777998` (`mnist_cnn`) and `7ffe60f` (`cifar_mobilenet`) and **retraining at HEAD reproduces them only statistically** because later changes to the fp32 kernels (the `fmaf` fix `cd436c6` and bit-identical fast paths) post-date them; everything downstream of the committed weights is bit-reproducible.
- **Scope of the generator.** Small static-shape CNNs, one input and output; convolution (including depthwise), pooling, add, fully-connected, pad, reshape, transpose, softmax. No RNNs, attention, dynamic shapes or int16 activations. A model outside the op set raises at the stage that cannot handle it; there is no run-time fallback. The generated function is not re-entrant (one static arena): two concurrent callers corrupt each other.
- **Not exercised:** a Cortex-M4 or other core with hardware 64-bit multiply (the 16-bit-split path is off there, untested); CMSIS-NN output identity on any core other than the two tested hashes.
- **Statistics.** The 95% interval on three seeds is wide (t-multiplier 4.303); the binomial intervals assume independent test items. The direction of the two deployed-network class flips is not recorded.

## 5.3 Open gaps, with the exact command that closes each

| # | Gap | State | Closes with |
|---|---|---|---|
| G1 | Anonymity and archival status not stated in the CODAI call | open (author action) | send `paper/codai/EMAIL_TO_ORGANISERS.md`; if no answer by 13 Nov submit the named PDF |
| G2 | `[FACULTY CO-AUTHOR NAME]` placeholder in `paper/codai/main.tex` | open (author action) | edit the two `\author{}` blocks, `make pdf`, check one body page |
| G3 | Re-read the live call page on submission day | open | compare with `paper/codai/CALL_TEXT.md` |
| G4 | Residual add and ResNet-8 not compared with TFLM | **script exists, not yet run** | `bash bench/fullpaper_resnet8_tflm.sh host`, then `BOARD=rp2040 PORT=... bash bench/fullpaper_resnet8_tflm.sh device` and the same for `BOARD=esp32s3`; then `make -C paper tables` |
| G5 | ESP32-S3 TFLM reference latency captured with assertions on; TFLM arena not right-sized on a board | **script exists, not yet run** | `PORT=/dev/cu.<port> bash bench/fullpaper_esp32s3_recapture.sh` (deletes the stale build trees, forces assertions off, runs every image, `--tight-arena` for TFLM; keeps the 2026-10-13 logs; add dated rows to the ledger) |
| G6a | No int8 generator control | open | build tflmc (TFLM kernels without the interpreter) and, if feasible, microTVM AOT on our own `.tflite`; `make measure BOARD=rp2040 RUNTIME=<new> MODEL=mnist_cnn` |
| G6 | Two models, two boards | open; design decision | third model (ResNet-8 emits and runs; it needs G4) and a RISC-V board |
| G7 | TinyGen (CC 2026) and Liu et al. (arXiv 2610.36907) not read in full | **half closed** 2026-11-07: Liu et al. read in full (no change to the abstract); TinyGen full text is behind a paywall (ACM returned 403), to be read through a university proxy | author action |
| G8 | nanoglia claims bit-exactness with TFLite | closed for the abstract (no "first" claim); cite and distinguish in the full paper | writing |
| G9 | Cosmetic: the named PDF has no Author in the PDF info dictionary (the name is in the XMP metadata) | cosmetic | `exiftool -Author="Anirudh Sahu" build/main.pdf` if a form checks it |

**G4 and G5 scripts are written but have not been run.** Do not describe either gap as closed.

## 5.4 Claims you must not make

- That mcugrad is faster than TFLM in general: it is faster on the RP2040 and slower on the ESP32-S3.
- A speed-up from QEMU instruction counts, or an Xtensa ratio as a headline (unexplained, `-O2` against `-O3`).
- That the flash gap is all interpreter: platform and harness account for a large share of whole-image size, and a registered flash comparison uses model plus runtime.
- That mcugrad's RAM is a "fraction" of TFLM's without the tightened-arena caveat (<!-- macro:DevClaimRTightMinMarginPct -->6.8% at the closest cell), or that it beats onnx2c in flash.
- That the planner is novel or beats TFLM's; it is TFLM's strategy plus a refinement that never iterates.
- "First bit-exact MCU runtime" (nanoglia claims bit-exactness with TFLite), "first code generator", or discovery of the float32-scale rule.
- Bit-exactness with TFLM on `add`, `softmax`, ResNet-8, or on any core other than the two tested.
- That int8 loses zero accuracy (only: nothing detectable here at this n and seed).
- That per-tensor weights are as good as per-channel in general.
- That fusion costs accuracy (paired p = <!-- macro:PairedCifarMobilenetFusedNofuseMcnemarP -->1.00).
- Any MLPerf Tiny result, including "ResNet-8 beats the 85% target" (<!-- macro:TrainCifarOneZeroResnetSgdSZeroBestVal -->86.11% is fp32, one seed, test-selected, resumed twice, never quantized).
- That the scale effect changes accuracy, or that it is a TFLM bug (TFLM behaves consistently; it reads float32).
- That the finding generalises beyond TFLite's double-rounding requantization and the checkpoints studied.
- That mcugrad is a usable training framework.
- "Formally verified" or "proved": everything is tested, nothing is proved.
- That the CODAI abstract's registered claim was a blind prediction: three legs were partly known at registration.

---

# 6. What reviewers attacked, and our answers

## 6.1 The process

Four rounds of **simulated** program-committee review of the CODAI 2027 one-page abstract were run on 2026-11-05 and 2026-11-07 (`paper/codai/REVIEW_LOG.md`). These are AI reviewers (a model called "fable" and two "opus" reviewers per round), not human peers: they were given only the anonymised PDF and the call text, asked for a skeptical review, and their texts are kept verbatim in `paper/codai/reviews/`. Before round 1, a consistency pass and a compliance pass fixed the draft. Stopping rule: stop when no reviewer raises a reject-level issue or after three rounds; a fourth was run on the revised page with a single fresh reviewer. Scores moved 3/3/3 (round 1), 3/3/4 (round 2), 3/4/4 (round 3); round 4 was **accept, confidence 4 of 5**, with no reject-level issue. The title was changed after round 3, on the author's decision, from "Faster on a Cortex-M0+" to lead with bit-identity and the float32-scale finding; the retitled page was not re-reviewed in round 3 (it was seen in round 4).

Earlier reviews of the long conference paper also shaped it: an adversarial external review of an earlier draft (`paper/notes/REVIEW.md`, tree `ea719dc`) and two simulated reviewers on tree `543bc18` (`paper/notes/review_internal.md`). Their factual corrections (a "uint8 arena", "best-fit by lifetime", "expected int8 logits in the test set", "conv-BN-ReLU fusion", "layout selection per tensor", stale claims about pending cells) were fixed in the paper. The big ones: flash numbers were dominated by the shared test set (fixed by linker-map attribution); the abstract picked the weaker baseline per metric; QEMU counts were close to read as latency; the Xtensa ratio was unexplained and flag-sensitive.

## 6.2 Round by round: issue, change, status

### Round 1 (scores 3, 3, 3)

| # | Issue | Our answer / change | Status |
|---|---|---|---|
| 1 | Bit-identity unquantified: how many images, what is hashed, who wrote the `.tflite`? | Added: our own flatbuffer writer, the same FNV-1a hash over every output byte, image counts and accuracy (<!-- macro:DevRpMcugradMnistCnnN -->1,000 MNIST, <!-- macro:DevRpMcugradCifarMobilenetN -->400 CIFAR-10; <!-- macro:DevRpMcugradMnistCnnAcc -->98.20% and <!-- macro:DevRpMcugradCifarMobilenetAcc -->83.25%) | fixed |
| 2 | "The differential oracle at every stage is new" overclaims | Reworded: "None of its components is new; what one codebase buys is a check between adjacent stages" | fixed |
| 3 | CMSIS-NN has no SIMD on an M0+; headline is a SIMD-free artefact; ESP32-S3 loss shown only as ratios | Abstract says "(Cortex-M0+, no SIMD)" and "on an ESP32-S3, TFLM's SIMD kernels stay faster"; body says CMSIS-NN has no SIMD path and uses the second core | fixed |
| 4 | Registered claim differs from the headline; registry not checkable | "committed three days before the first board capture"; hash `34bd0a7` in the ledger; the headline CMSIS-NN win is explicitly outside the registered legs | fixed as far as a blind one-page paper allows |
| 5 | The fuzz oracle is the authors' own simulator; inputs per model unstated; 11 compile failures unexplained | Added "(<!-- macro:FuzzCompileOk -->989 compiled, <!-- macro:FuzzInputs -->7,912 inputs)"; "the simulator shares the quantizer with the emitter, so TFLM is the independent check"; the 11 are quantizer-side rejections (`PadValueOutOfRange`), not compile failures | partly fixed (explanation not on the page) |
| 6 | The rule is not reproducible: what precision is the derivation in? | "round every scale to float32, then derive the multiplier in double, as TFLM does" | fixed |
| 7 | `tflmc` mis-cited as MLonMCU | Cites both the repository and the study | fixed |
| 8 | onnx2c in soft float is a strawman | Labelled "a float32 reference point in soft float" | fixed |
| 9 | No clock, optimisation level, run count, spread | Caption: 125 MHz, `-O3`, median over five passes; spread <!-- macro:DevRpMcugradMnistCnnRunSpreadPct -->0.0% in the ledger | mostly fixed |
| 10 | "LOAD lower bound" undefined | "the peak-liveness lower bound" | fixed |
| 11 | "2 change class at unchanged accuracy" ambiguous and small; "silently disagrees on the class" oversells | Reworded to "small, but invisible to argmax-based acceptance tests"; direction of flips not recorded (data gap) | fixed in wording |
| 12 | No artifact link | Cannot be added to the anonymous version; author's decision | open |
| 13 | ResNet-8 appears without a TFLM comparison | Kept and stated as a limit | by design |

Also raised: why onnx2c's CIFAR-10 flash (65 KB) is close to mcugrad's (61 KB) despite float32. Answer: the linker map charges <!-- macro:LinkmapRpOnnxTwocCifarMobilenetModel -->46,336 bytes of model constants to onnx2c against <!-- macro:LinkmapRpMcugradCifarMobilenetModel -->46,712 to mcugrad, because the QDQ graph keeps int8 weight initializers and dequantizes at run time; its runtime code is larger and its RAM is far larger (<!-- macro:DevPeakRamRpOnnxTwocCifarMobilenet -->204 against <!-- macro:DevPeakRamRpMcugradCifarMobilenet -->32 KB).

### Round 2 (scores 3, 3 leaning accept, 4)

| # | Issue | Our answer / change | Status |
|---|---|---|---|
| 1 | Table RAM is against the shipped arena; the fair figure is only in prose | Table now prints the tightened-arena figure in parentheses beside the shipped one, captioned as arithmetic on the logs | fixed |
| 2 | Title's "Faster on a Cortex-M0+" rests on the unregistered CMSIS-NN comparison | Title changed after round 3 | fixed |
| 3 | "TFLM is the independent oracle" overstates: it consumes our scales | Reworded; then again after round 4 (see below) | fixed |
| 4 | "We measure what that omission costs" treats float64 as wrong | "we measure how far the two choices diverge" | fixed |
| 5 | 1,000 CIFAR-10 images in Section 2 against 400 in the table | "On the host it agrees with the simulator on ..."; table caption says "embedded test images" | fixed |
| 6 | "a check between every pair of stages" means adjacent pairs | "between adjacent stages" | fixed |
| 7 | Single-core CMSIS-NN number; tflmc; why onnx2c's accuracy equals int8's; do unfused captures match? | Answered in the defense brief; no room on the page (answers repeated in section 9) | brief |
| 8 | No ESP32-S3 table or absolute latencies | Ratios stated in prose; table is a full-paper item | unchanged |
| 9 | Thin novelty | Unchanged: the abstract claims a measurement, not a mechanism, and says so | by design |

### Round 3 (scores 3, 4, 4)

| # | Issue | Our answer / change | Status |
|---|---|---|---|
| 1 | "A fraction of the flash and RAM" overstates RAM once the arena is tightened | Abstract says "in less flash and RAM" | fixed |
| 2 | No int8 code-generator baseline (tflmc, microTVM AOT, TinyEngine) | Not possible without new measurements; first control for the full paper (G6a) | open, full paper |
| 3 | Models never described; no parameter counts or MACs | Caption names the models; parameter counts (<!-- macro:ParamsMnistCnn -->9,122 and <!-- macro:ParamsCifarMobilenet -->38,602) did not fit; section 3.3 above | partly |
| 4 | The pre-registered latency bar (reference kernels) is low | Unchanged; the body says the CMSIS-NN comparison was not registered | by design |
| 5 | Title covers kernels only, since TFLM consumes our quantized graph | Body states "the TFLite converter is not in the loop" | scoped in body |
| 6 | The rule leaves out operation order, tie handling, bias scales | Exact derivation in section D16; specification is `mcugrad/quant/quantize.py` | brief |
| 7 | Reference formatting: a URL repeated and broken across the page | Cosmetic; fix `heliacoretester215` in `refs.bib` before camera-ready | cosmetic, open |

### Round 4 (reviewer J, one fresh opus reviewer, `reviews/r4_J.md`): accept, confidence 4 of 5

Reject-level issues: none. Major issues and fixes (made in `paper/codai/body.tex` on 2026-11-07):

| # | Issue | Fix | Status |
|---|---|---|---|
| M1 | Placeholder "[FACULTY CO-AUTHOR NAME]" in the author block and header | Author's action (G2) | **open** |
| M2 | "MobileNet" appears without being introduced | Named the CIFAR-10 MobileNet and its full test set | fixed |
| M3 | "TFLM checks the integer program, not the quantizer" contradicts Section 3, where the TFLM comparison exposed the multiplier derivation | "TFLM, which re-derives every multiplier from the stored scales, is the independent check" | fixed |
| M4 | "Reported, not registered" is jargon | "was not among the pre-committed legs" | fixed |
| M5 | "faster on one core than TFLM with CMSIS-NN" reads as if both used one core | "faster ... on one core than TFLM with CMSIS-NN kernels on two" | fixed |
| minor | fuzzer units; "(arithmetic on the logs)" cryptic; accuracy line includes float32 onnx2c; ratios from unrounded medians; ESP32-S3 numbers only in prose; "re-run" vague; "shipped arena" ambiguous | Left as is (ratios come from unrounded medians; ESP32-S3 stays in prose for space) | left |

Reviewer J's six poster questions and our answers: (1) With the official converter, the stored scales are already float32; does the mismatch bite only toolchains that hold float64 scales internally? Answer: that is the expectation, since a consumer that derives from float32 and a producer that stores float32 agree; it was not tested, because no converter-made file was ever run. (2) Is the 2-in-10,000 flip stable across seeds and calibration sets? Answer: across seeds, trained graphs flip 0 to 2 images per 10,000 (6 flips over <!-- macro:ScaleRndTrainedNImages -->240,000 image evaluations); each graph uses one calibration set (the first 512 training images), so calibration sets were not varied. (3) Which other generators derive from float64 scales? Not measured. (4) Where can a reader check the pre-committed claim? Commit `34bd0a7` in the named repository. (5) Is the ESP32-S3 loss kernel quality or emitted structure, and would `#ifdef` SIMD keep bit-identity? Unknown until a SIMD path is written and hashed. (6) Why 11 of 1,000 fuzzed CNNs failed to compile? They were rejected by the quantizer before emission.

## 6.3 The five attacks that recur, and the short answers

1. **"The CMSIS-NN win is a no-SIMD artefact."** Agreed and said on the page. On an in-order core without SIMD, removing the interpreter and dispatching straight-line code beats Arm's generic kernels even when that build uses two cores; this says nothing about SIMD cores, and the ESP32-S3 shows the opposite.
2. **"The finding is not new."** The abstract does not claim the mechanism. It claims the measurement: how often, how large, and that accuracy hides it.
3. **"You wrote both sides."** TFLM is Google's code, run unmodified on a file our exporter wrote; the two real exporter bugs were caught by that comparison. The cost: the converter is not in the loop.
4. **"The fuzzer shares the quantizer with the thing it tests."** True; TFLM is the second oracle for the shipped models.
5. **"No int8 generator control."** True; first item for the full paper.

---

# 7. Related-work map

**The delta in one sentence** (`paper/codai/RELATED_WORK_MAP.md`): unlike TFLM (an interpreter) and the code generators tflmc, TinyEngine, onnx2c and microTVM AOT, each of which consumes a model that another framework trained and converted, a from-scratch train-to-C99 chain can be made bit-identical to TFLM on two boards and faster than TFLM with CMSIS-NN on a Cortex-M0+, and bit-identity depends on deriving requantization multipliers from float32 scales, an omission that changes the predicted class of test images at unchanged accuracy and that argmax-based acceptance tests do not catch.

That sentence is honest on the evidence of a literature search covering roughly May 2025 to November 2026; it does **not** say "first bit-exact MCU runtime" (nanoglia claims bit-exactness with TFLite from an interpreter) and does **not** say "first to notice the float32-scale rule" (the mechanism is in a CMSIS-NN test-generator issue and a Google forum thread). Positioning sentence to memorise: **"None of its components is new. What the single codebase buys is a differential oracle for every stage, and one of those oracles produced the main result."**

## 7.1 Close prior work: what it did, and how we differ

| # | Work | What it did | How we differ |
|---|---|---|---|
| 1 | **TFLite Micro**, David et al., MLSys 2021 | Interpreter for `.tflite` models on MCUs: parses a flatbuffer at start-up, dispatches through an op resolver, plans its arena once with size-descending first-fit; reference and vendor (CMSIS-NN, ESP-NN) kernels. The de-facto baseline. | It is our oracle and our baseline, not our competitor: we match its output bit for bit on device and compare latency, flash and RAM against both kernel sets. We have no interpreter and no model file on the device. |
| 2 | **CMSIS-NN**, Lai et al., 2018 | Arm's int8 kernels using DSP/SIMD extensions on Cortex-M4/M7/M33/M55; used by TFLM on the RP2040. | On an M0+ it has no SIMD path and runs scalar. We beat that build with scalar C, with the caveat that it uses the second core for part of the work. |
| 3 | **MCUNet / TinyEngine**, Lin et al., NeurIPS 2020 | Neural-architecture search plus a code-generating runtime; reports interpreter overhead of up to 65% of peak memory and 22% of latency; in-place depthwise convolution. | TinyEngine takes a converted model; it does not own training and cannot check each stage against the previous one. We quote the overhead numbers as motivation only. |
| 4 | **MCUNetV2**, Lin et al., NeurIPS 2021 | Patch-based inference to cut peak activation memory. | Orthogonal (scheduling inside a layer); our planner works at graph level and cannot go below the peak-liveness bound. |
| 5 | **TVM** (Chen et al., OSDI 2018) and **microTVM AOT** (Liu et al., CODAI 2022) | Compiler stack; the ahead-of-time executor emits C for bare metal. TVM's USMP ships a hill-climb planner. | microTVM AOT is the closest generator in spirit and appeared at this workshop; its paper reports a 1,525-parameter gesture model and no TFLM comparison or bit-exactness analysis. Our hill-climb follows USMP's idea. We have no TVM or LLVM dependency. |
| 6 | **MLonMCU / tflmc**, van Kempen et al., CODAI 2023 | A benchmarking framework; `tflmc` removes the TFLM interpreter and keeps the kernels (15 to 30 kB of ROM saved, at least 12% RAM, on an instruction-set simulator). | The nearest "remove only the interpreter" number. We remove the interpreter and the converter and measure on hardware, not a simulator. tflmc is the missing control (gap G6a). |
| 7 | **onnx2c**, Raiskila (kraiskil), GitHub | ONNX-to-C generator; no allocator. | The only other generator we could run on both boards. Its integer operators cannot express per-channel or depthwise convolution, so it runs a float32 QDQ graph; its CIFAR-10 output differs between boards. It is faster than our scalar C on the ESP32-S3 CIFAR-10 model, which we report. |
| 8 | **Glow**, Rotem et al., 2018 | Ahead-of-time graph compiler with a quantized backend. | Server and accelerator target; lineage only. |
| 9 | **Integer-only quantization**, Jacob et al., CVPR 2018; **gemmlowp** | The int8 scheme and the rounding-doubling-high-multiply requantization. | We follow it exactly; the finding is about the precision of the scales fed into it, which the paper does not discuss. |
| 10 | **LiteRT / TFLite 8-bit quantization specification** | Defines the scheme; explicitly disclaims cross-implementation bit-exactness. | We quantify the disclaimed gap for one cause. |
| 11 | **AmbiqAI helia-core-tester issue 215** (September 2026; fixed by PR 219) | A CMSIS-NN test generator traced LSB errors to the precision of the effective-scale derivation. | Same mechanism, found independently; no measurement of how often it changes logits or classes. **We do not claim the mechanism.** |
| 12 | **Csmith** (Yang et al., PLDI 2011) and **NNSmith** (Liu et al., ASPLOS 2023) | Differential fuzzing of C compilers and of deep-learning compilers. | Method precedent for our 1,000-model fuzz; ours is much narrower. |
| 13 | **DORY** (Burrello et al., IEEE TC 2021) and **Deeploy** (Scherer et al., TCAD 2024) | Generators for PULP/RISC-V multi-core clusters with explicit memory tiling and DMA. | Different target class; not run here. Full paper only. |
| 14 | **MicroFlow**, Carnelos et al., 2025 | Rust inference engine for MCUs, model compiled at build time. | Interpreter-class in another language; no bit-exactness claim found. |
| 15 | **Liu, Vogginger, Mayr**, arXiv 2610.36907 (CODAI 2025), read in full on 2026-11-07 | TFLite-to-C generator with template backends; "weight tuning" and "bias fusion" fold rescaling into the weights (truncating, not bit-exact); one RISC-V radar DSP; microTVM baselines only; reports 13.8% of microTVM time and 63.6% of its binary size. | Starts from a TFLite model; no TFLM, CMSIS-NN or onnx2c comparison; no bit-exactness; no scale-precision discussion. No change to our abstract; cite in the full paper. |
| 16 | **TinyGen**, Ko and Heo, CC 2026, pp. 131-142 (DOI 10.1145/3771775.3786278) | Runtime-free portable code generation by static analysis; 38.4% smaller binary than an unnamed TinyML framework. | **Abstract only read**; hardware, baselines, bit-exactness and scale handling are *unknown, not absent*. Nothing in the abstract pre-empts our claims. Full text still to be read (G7). |

## 7.2 Found in the last-18-months search (decide before the full paper)

| Work | Why it matters | Action |
|---|---|---|
| **nanoglia** (GitHub, AlixANNERAUD, 2026) | Rust `.tflite` runtime for RP2040 and ESP32-S3 claiming bit-exact output with TFLite on 219 of 222 golden cases; an interpreter; no scale-precision analysis; SIMD paths not run on hardware. | Never claim "first bit-exact". Cite and distinguish in the full paper. |
| **Shin**, "Is INT8 portable?", arXiv 2609.16085; **Chen**, "Deterministic LLM inference across GPU kernels", arXiv 2609.00363 | Locate int8 disagreement in the requantization epilogue on other hardware; Chen shows scale representation decides cross-kernel bit-exactness on GPUs. | Already cited in the full paper. Neither measures the float64/float32 scale choice on MCU runtimes. |
| **Chen**, "The Integer Alibi", arXiv 2608.13756; **Cruz Romero and Maldonado Guerra**, arXiv 2607.23227 | GPU epilogue divergence; ARM int8 dispatch invariance. | Supporting evidence for the full paper. |
| **TF issue 104605** | Shows the same last-bit symptom on a CONV_2D re-implementation without naming the cause. | Cited in the full paper. |

## 7.3 Other systems in the full paper's lineage (from `docs/EXPLAINER.md` section 5)

- **ESP-NN** (Espressif): Xtensa assembly for the S3's SIMD extension; vendor README reports 2300 ms to 54 ms on person detection.
- **EON** (Edge Impulse, Hymel et al. 2022): commercial compiler that removes the TFLM interpreter; reports 25 to 55% SRAM and about 35% flash savings (vendor-reported).
- **uTensor** (2017): the earliest TensorFlow-to-C++ generator for Mbed; model-to-source generation on MCUs predates TFLM; we claim no novelty for AOT codegen.
- **NNoM, TinyMaix**: lightweight C inference libraries that still read a model at run time.
- **TinyIREE** (Liu et al., IEEE Micro 2022): MLIR-based IREE scaled down.
- **micrograd, tinygrad, llm.c, llama2.c**: the small-codebase tradition; none has an MCU backend.
- **Memory planning**: Buchsbaum et al. (STOC 2003) for the LOAD bound; Pisarchyk and Lee (2020) for greedy-by-size and the operator-breadth bound; Kierstead, Smith and Trotter (2016) for first-fit's ratio of at least 5; SERENITY (Ahn et al., MLSys 2020) and Liberis and Lane (2019) for reordering.
- **Quantization**: Krishnamoorthi 2018 (per-channel weights; BatchNorm-spread ranges); Nagel et al. (DFQ, AdaRound), Migacz (KL), Wu et al., Banner et al. (ACIQ) for calibration remedies not used here.
- **Benchmarking**: MLPerf Tiny (Banbury et al. 2021) for the five-run median and the ResNet-8 topology; MicroNets for reporting model flash separately; Hoefler and Belli (SC 2015) for medians and stating repetitions.

## 7.4 Honest gaps the map exposes

- TinyGen has not been read in full; Liu et al. has.
- No LCTES 2026 or CODAI 2026 proceedings list was retrievable; a manual pass over the venue sites is owed before the spring submission. Venue facts for LCTES 2027 and ESWEEK 2027 are **not collected**; dates typically fall in March and early April (to be collected in January, after the CODAI decision on 8 December 2026).

---

# 8. Reproduce: commands and expected outputs

Run from the repository root. Commands marked **(writes results/)** rewrite committed files: run them in a scratch worktree or `git checkout results/` afterwards. **None of these commands was run for this dossier** except the last one in the list (the number checker); every "expected" value is the committed value from the file named, so a rerun that disagrees is news.

## 8.1 Without any board (a laptop with Python, a C compiler and the cross toolchains where noted)

| Purpose | Command | Expected |
|---|---|---|
| Build the fp32 C kernels | `make kernels` | writes `mcugrad/_kernels/libmcugrad.{so,dylib}` |
| Whole test suite | `make test` (= `python3 -m pytest -q`) | at commit `e9f6283`, 1,083 passed, 2 skipped, on the order of 30 to 45 minutes (`PLAN.md`); not re-run at HEAD |
| Gradient checks only | `python3 -m pytest -q tests/test_grad_*.py` | all pass (125 at milestone 1) |
| Pin the float32-scale rule | `python3 -m pytest -q tests/test_quant_scales.py` | passes; fails if a stored scale is not float32-exact |
| Planner strategies differ | `python3 -m pytest -q tests/test_planner.py` | passes (includes `test_strategies_can_differ`) |
| Exporter structure and layout bugs | `python3 -m pytest -q tests/test_tflite_export.py` | passes (2 tests skip when no TFLite interpreter is installed) |
| Int8 kernels against bigint reference | `python3 -m pytest -q tests/test_int8_kernels.py tests/test_quant_large_shift.py` | passes |
| Fuzzer smoke test | `python3 -m pytest -q tests/test_fuzz_codegen.py` | seeds 0 to 29 plus regressions, about 10 seconds |
| Train MNIST (deployed recipe) | `make m2-mnist` (= `python3 bench/train.py --dataset mnist --epochs 5`) | best validation accuracy <!-- macro:TrainMnistSgdSZeroBestVal -->98.70%, about <!-- macro:TrainMnistSgdSZeroWallHours -->1.1 hours on one core; reproduces only statistically at HEAD |
| Train CIFAR-10 | `python3 bench/train.py --dataset cifar10 --epochs 40 --augment` | <!-- macro:TrainCifarOneZeroSgdSZeroBestVal -->83.34% as logged, <!-- macro:TrainCifarOneZeroSgdSZeroWallHours -->42.3 hours logged (check out the logged commit `7ffe60f` to reproduce bit for bit) |
| Graph passes vs eager | `python3 bench/bench_ir.py` **(writes results/)** | `results/ir.csv`: traced mismatch <!-- macro:IrMnistCnnTracedMismatch -->0; after all passes <!-- macro:IrMnistCnnDceMismatch -->7,310 differing MNIST values with every argmax kept |
| Planner | `python3 bench/bench_planner.py` **(writes results/)** | arena <!-- macro:ArenaMnistCnn -->7,840 / <!-- macro:ArenaCifarMobilenet -->20,480 / <!-- macro:ArenaCifarResnetTiny -->49,152 bytes, each equal to its bound; writes memory-map SVGs |
| Quantization accuracy | `make m5-quant` and `make m5-quant-cifar` **(writes results/)** | MNIST <!-- macro:QuantFpAcc -->98.70% to <!-- macro:QuantIntPerChannelAcc -->98.69%; CIFAR-10 <!-- macro:QuantCifarMobilenetFpAcc -->83.34% to <!-- macro:QuantCifarMobilenetIntPerChannelAcc -->83.08%. The committed numbers are on <!-- macro:QuantTestN -->10,000 images; the Makefile's CIFAR-10 target is written with `--n 1000` and a comment about run time, so pass `--n 10000` to match the table |
| Emit C, check against the simulator | `make m6-codegen` **(writes results/ and firmware/generated/)**, about 45 minutes | `results/host_bitexact.csv`: <!-- macro:BitexactMnistCnnMismatch -->0 mismatches of <!-- macro:BitexactMnistCnnN -->1,000 and <!-- macro:BitexactCifarMobilenetMismatch -->0 of <!-- macro:BitexactCifarMobilenetN -->1,000; the unfused rows likewise |
| Check generated C is clean and library-free | `bash bench/check_generated_c.sh` | ends with `check_generated_c: all generated model.c files clean`; per model it prints the undefined symbols (none for MNIST; only `__aeabi_idiv` for `cifar_mobilenet` on the Cortex-M0+) |
| Differential fuzz | `make fuzz FUZZ_N=20` **(writes results/)**; full run `make fuzz` (1000 seeds) | the summary block in `results/notes/fuzz_codegen.md`; full run: ok <!-- macro:FuzzOk -->989, rejected <!-- macro:FuzzRejected -->11, <!-- macro:FuzzBytesDiff -->0 differing of <!-- macro:FuzzBytes -->199,808 bytes over <!-- macro:FuzzInputs -->7,912 inputs |
| Scale study for one checkpoint | `python3 bench/bench_scale_rounding.py --weights results/weights/mnist-sgd-s1.mcg --n 10000` **(writes results/)** | <!-- macro:ScaleRndMnistSgdSOneImagesLogitDiff -->3 images with a differing logit |
| Scale study, all trained checkpoints | `python3 bench/bench_scale_rounding.py --weights results/weights/<ckpt>.mcg ... --fusion both` **(writes results/)**; long | `results/scale_rounding.csv` with <!-- macro:ScaleRndAllModels -->42 rows |
| Exporters and host TFLM comparison | `python3 bench/export_tflite.py`, `python3 bench/export_onnx.py`, then `TFLM_ROOT=~/tflite-micro python3 bench/compare_tflm_host.py cifar_mobilenet` (needs a tflite-micro checkout with `libtensorflow-microlite.a` built) | `results/logs/host/tflm_vs_mcugrad_<model>.log`: every logit agrees on <!-- macro:HostTflmNMnistCnn -->1,000 MNIST and <!-- macro:HostTflmNCifarMobilenet -->400 CIFAR-10 images |
| QEMU correctness and instruction counts | `make emu` (needs pico-tflmicro, QEMU for ARM and Espressif's Xtensa QEMU) **(writes results/)** | 12 runs, logits identical to host in all; ARMv6-M counts as in section D33 (the Xtensa re-run under corrected flags failed twice under load) |
| Static footprint refresh | `make sizes BOARDS=rp2040` (add `esp32s3` with ESP-IDF; in a sandbox set `IDF_COMPONENT_CACHE_PATH`), then `python3 bench/collect_static.py && python3 bench/collect_linkmap.py` | collect_linkmap reports `22 links, all totals equal to results/sizes/**.size` |
| Measurement path self-test (fake board) | `make measure-selftest` | passes with no hardware (120 passed in `PLAN.md`) |
| Regenerate every table, macro and figure | `make -C paper tables`; `make -C paper figures` (needs matplotlib); or `make reproduce` | then `git diff --stat paper/tables` should be empty; `make reproduce` fails if figures cannot be generated |
| Build the conference paper | `make -C paper tables pdf` | `paper/build/main.pdf` (Tectonic) |
| Build the CODAI abstract | `cd paper/codai && make pdf` | `build/main.pdf`, one body page plus references |
| Check every annotated number in this folder's documents | `python3 bench/check_doc_numbers.py` | prints `check_doc_numbers: N annotated numbers match numbers.tex` (the result at the end of this dossier's construction is given in the report to the author) |

## 8.2 With a board attached (one board on the USB bus at a time)

Follow `HARDWARE_TODO.md` and `docs/DEVICE_RUNBOOK.md` (the rest of their "nothing has been run on hardware" wording is stale).

| Purpose | Command | Expected |
|---|---|---|
| One measurement | `make measure BOARD=rp2040 RUNTIME=mcugrad MODEL=mnist_cnn PORT=/dev/cu.usbmodemXXXX` (runtimes `mcugrad`, `tflm`, `tflm_ref`, `onnx2c`; `BOARD=esp32s3` uses a UART bridge port) | builds, flashes, captures the UART log until `MCUGRAD_DONE`; RP2040 `mnist_cnn` mcugrad: median latency about <!-- macro:DevRpMcugradMnistCnnMsMedian -->30.0 ms, accuracy <!-- macro:DevRpMcugradMnistCnnAcc -->98.20%, output hash `600e5883` |
| Everything for a board | `make measure-all BOARD=rp2040 PORT=...` | measures every runtime and model; prints a summary of OK and FAILED |
| Add `--tight-arena` for TFLM | `make measure BOARD=rp2040 RUNTIME=tflm MODEL=mnist_cnn MEASURE_ARGS="--tight-arena"` | two passes: capture, read `arena_bytes`, rebuild with the aligned value, recapture; only the second log is evidence |
| ESP32-S3 recapture with assertions off (**gap G5, not yet run**) | `PORT=/dev/cu.<port> bash bench/fullpaper_esp32s3_recapture.sh` | about 15 images at 3 to 5 minutes each; afterwards the ESP32-S3 reference-kernel ratio should fall toward the ESP32's (<!-- macro:DevLatRatioLxSixTflmRefMnistCnn -->4.03 and <!-- macro:DevLatRatioLxSixTflmRefCifarMobilenet -->3.38) if the assertion explanation is right; this is a prediction, not a result |
| ResNet-8 against TFLM (**gap G4, not yet run**) | `bash bench/fullpaper_resnet8_tflm.sh host` (no board; 10 to 20 minutes), then `BOARD=... PORT=... bash bench/fullpaper_resnet8_tflm.sh device` | host step: `results/logs/host/tflm_vs_mcugrad_cifar_resnet_tiny.log` must show every logit agreeing before the device step; if the residual `add` disagrees that is a finding, not a failure |

**Procedure notes.** Hold BOOTSEL to flash a Pico (the `.uf2` goes to `/Volumes/RPI-RP2/` or `picotool load -f`). The ESP32-S3 console is UART0, not the native USB port: use the connector labelled UART. The reviewer bar recorded in the research notes for latency is at least 5 power cycles per configuration, median and spread, and stating clock and flags for both runtimes. A log from a different git SHA than the harness freeze is not evidence (`docs/SPEC.md` rule 5). Never edit a CSV by hand; a cell that cannot be measured stays `PENDING DEVICE` or `\todo{MEASURE}`.

---

# 9. Audience questions, from basic to expert

Each question has a **Technical answer** (for an expert; numbers and sources) and a **Simple answer** (for the Head of Department or a general audience). Questions are ordered from basic to expert.

## A. Basic

**Q1. What is mcugrad, in one sentence?**
*Technical answer:* A deep-learning framework and ahead-of-time compiler, written from scratch with a standard-library-only Python core and small C kernels, that trains a CNN, quantizes it to int8 and emits one freestanding C99 file that runs on an RP2040 or ESP32-S3, with a differential check between adjacent stages.
*Simple answer:* It is a program that teaches a small neural network and then turns it into a single plain C file a tiny chip can run, checking its own work at every step.

**Q2. Why build this when TensorFlow Lite Micro already exists?**
*Technical answer:* Not for speed or size, though we get both on the Cortex-M0+. The reason is testability: because one codebase owns the chain from gradient to C, each stage can be checked against the previous one, and one of those checks found a disagreement with TFLM that the usual "same accuracy" test misses. TFLM and generators such as TinyEngine start from a model that another framework trained and converted, so the converter sits outside any differential test.
*Simple answer:* The usual route uses three programs from three teams and nobody checks the handoffs. Building the whole chain myself let me check every handoff, and that found something real.

**Q3. What is a microcontroller and why is running a neural network on one hard?**
*Technical answer:* A single chip with a small processor, kilobytes of RAM and flash and no operating system. The RP2040 has a 125 MHz Cortex-M0+ (no SIMD, no divide instruction), 264 KB of SRAM and 2 MB of flash; the ESP32-S3 a 240 MHz Xtensa LX7 with 512 KB of SRAM. A float32 network and an interpreter's bookkeeping may not fit, and without a floating-point unit float arithmetic is done in software (onnx2c's float build is <!-- macro:DevLatRatioRpOnnxTwocMnistCnn -->12.76 and <!-- macro:DevLatRatioRpOnnxTwocCifarMobilenet -->13.81 times slower than ours on the RP2040).
*Simple answer:* It is a computer the size of a fingernail with the memory of an old calculator, so every byte and every instruction counts.

**Q4. What is int8 quantization, and what are a scale and a zero point?**
*Technical answer:* Storing each value as an 8-bit integer q so that the real value is scale times (q minus zero point). Activations get one scale and zero point per tensor, weights one scale per output channel, biases are 32-bit integers at scale `s_x * s_w,c`. Between layers a 32-bit accumulator is rescaled to 8 bits by multiplying by `M = s_x * s_w / s_y`, represented as a Q31 fixed-point multiplier and a shift (requantization).
*Simple answer:* It means using whole numbers from -128 to 127 instead of long decimals, plus two small numbers per layer that say how to turn them back into real values. It makes the network four times smaller and the maths much cheaper.

**Q5. What is TFLM and how is your approach different?**
*Technical answer:* TFLM is Google's interpreter for MCUs: at start-up it parses a flatbuffer model file, resolves operators, plans an arena, and at run time dispatches each layer to a kernel. We have no interpreter and no model file on the device: the emitted `model_run()` calls the layer kernels in a fixed order with compile-time shapes. TFLM is also our oracle: we run it on the same int8 graph and compare every output byte.
*Simple answer:* TFLM reads a recipe at run time and follows it step by step. Mine bakes the recipe into the program in advance, so there is less to read, store and decide.

**Q6. What does "bit-identical to TFLM" mean, and why does it matter?**
*Technical answer:* Every output byte equal, not only the predicted class. On the boards a 32-bit FNV-1a hash over every output byte of every pass is the same for all fused mcugrad and TFLM captures on all three boards: `600e5883` for `mnist_cnn` and `5c4dc2f0` for `cifar_mobilenet` (over <!-- macro:DevRpMcugradMnistCnnN -->1,000 and <!-- macro:DevRpMcugradCifarMobilenetN -->400 embedded images). It matters because a deployed program that is not the program you tested cannot be certified against it, and accuracy cannot tell the difference.
*Simple answer:* It means the two programs give exactly the same answer down to the last digit, on every test picture, not just roughly the same answer.

**Q7. What is the main finding?**
*Technical answer:* A `.tflite` file stores every scale as float32 and TFLM derives each requantization multiplier from those stored values. A quantizer that derives it from float64 scales gets a multiplier that differs in the last bits. Over <!-- macro:ScaleRndTrainedModels -->24 trained graphs, <!-- macro:ScaleRndTrainedMultsDiffPct -->99.0% of multipliers change, each by at most 1.3e-7 relative (macro `ScaleRndTrainedMaxRelMult`), <!-- macro:ScaleRndTrainedGraphsWithDiff -->17 graphs produce a differing int8 logit on some image, and on the deployed CIFAR-10 network <!-- macro:ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff -->32 of <!-- macro:ScaleRndCifarOneZeroSgdSZeroNImages -->10,000 images differ and <!-- macro:ScaleRndCifarOneZeroSgdSZeroArgmaxFlips -->2 change class, at unchanged accuracy. The fix is one line: round every scale to float32 first.
*Simple answer:* Two programs doing the same sum with a constant that differs in the eighth decimal place gave different answers on a few pictures, and the usual check, "is the accuracy the same?", could not see it.

**Q8. How can such a tiny difference change an output at all?**
*Technical answer:* Requantization rounds twice (once in the doubling high multiply, once in the right shift). The multiplier moves by about 1e-7 relative, so the exact product moves by a tiny amount, and the output changes only if the product was already within that distance of a half-integer boundary. The worked example: 6463.499949 against 6463.500032 straddles 6463.5 twice, giving -78 against -77 (`results/notes/tflm_mismatch.md`). Per activation this is rare (<!-- macro:ScaleRndCifarOneZeroSgdSZeroActsDiffPpm -->23.2 per million over the first 100 images of the deployed network), but a network computes tens of thousands of activations per image, so occasionally one lands on a boundary and the one-step change propagates.
*Simple answer:* Rounding is like deciding whether 6.4999 becomes 6 or 7. A very tiny nudge only matters when you are almost exactly on the line, which is rare per number but happens to a few pictures out of thousands.

**Q9. Why is "same predicted class" or "same accuracy" a bad acceptance test for a port?**
*Technical answer:* Almost all divergent images keep their class and flips cancel in accuracy: on the deployed network 32 images differ but only 2 flip, and accuracy is identical. The first host comparison passed argmax on every image while 13 of 10,000 output values differed. With 2 flips per 10,000 images, a 1,000-image spot check expects 0.2 flips (derived), so "1000 of 1000 predicted classes agree" carries almost no evidence about integer equivalence.
*Simple answer:* It is like checking two exam papers have the same total mark, without noticing some individual answers differ.

**Q10. What did you do, and what did the AI tool do?**
*Technical answer:* Claude (Anthropic) was used for code, experiment orchestration and drafting under the author's direction, and the paper and abstract say so. The design decisions in section 2, the measurements on the boards, and every claim here are the author's to defend; if the author cannot explain a line of generated C or a number in a table, that is the author's gap, not the tool's. Nothing in `results/` was typed: every value is produced by a script from a log or CSV.
*Simple answer:* I directed the work and own every decision and measurement; an AI tool helped write code and drafts, and I disclosed that. Every number comes from a script, not from anyone's memory.

**Q11. Is the float32-scale rule your discovery?**
*Technical answer:* No. A CMSIS-NN test generator (helia-core-tester issue 215, September 2026) traced LSB errors to the precision of the same derivation, and TFLite's specification disclaims cross-implementation bit-exactness. We found it independently and measured it: how often it changes multipliers (<!-- macro:ScaleRndTrainedMultsDiffPct -->99.0%), logits (<!-- macro:ScaleRndTrainedGraphsWithDiff -->17 of <!-- macro:ScaleRndTrainedModels -->24 graphs) and classes (<!-- macro:ScaleRndTrainedArgmaxFlips -->6 in <!-- macro:ScaleRndTrainedNImages -->240,000 image evaluations), and that accuracy hides it.
*Simple answer:* Others noticed the same trap before me. My contribution is measuring how often it bites and showing that the normal checks miss it.

**Q12. What was the registered claim, and did it hold?**
*Technical answer:* Section 1.3. Committed in `34bd0a7` on 2026-10-10, three days before the first capture: on both boards and both models, mcugrad's C has lower median latency than TFLM's reference kernels, lower peak RAM and less model-plus-runtime flash than TFLM with either kernel set, and identical output. All <!-- macro:DevClaimLegsHolds -->16 leg verdicts hold. Caveats: the latency bar is low by design; F, the static part of R and host-side A were known at registration; two departures from the protocol inflate TFLM's figures but change no verdict; one unit of each board.
*Simple answer:* I wrote down what I expected to be true, and what would prove me wrong, before measuring. All sixteen checks came out as I predicted. The bar for speed was deliberately modest, and I say so.

## B. Method

**Q13. Why write your own autograd instead of using PyTorch?**
*Technical answer:* Project rule (core is standard library plus our own C kernels) and the paper's thesis: one codebase lets each stage be tested against the previous one. The cost is real: the deployed CIFAR-10 network took <!-- macro:TrainCifarOneZeroSgdSZeroWallHours -->42.3 hours and ResNet-8 <!-- macro:TrainCifarOneZeroResnetSgdSZeroWallHours -->101.7 hours on one core of a shared machine (later bit-identical fast paths make a rerun faster; no committed figure records by how much). The paper calls it adequate as a verification vehicle and inadequate as a training framework.
*Simple answer:* Using a big framework would mean trusting something I cannot see inside. Writing it myself is slower, but I can test every piece.

**Q14. How do you know your gradients are correct?**
*Technical answer:* Every operator has a finite-difference test in float64: nudge each input by 1e-6, compare the measured slope with the autograd gradient at relative tolerance 1e-3 and absolute 1e-4, including both layouts, grouped and depthwise convolution, strides, padding, pooling, BatchNorm train and eval, cross-entropy and a whole small CNN (125 tests at milestone 1). Caveat: the float64 check exercises the pure-Python path; the fp32 C kernels are tested against that path (maximum logit difference about 7.6e-6 on MNIST).
*Simple answer:* I check each formula by wiggling the input a tiny bit and seeing whether the output moves by the amount the formula predicts.

**Q15. What does the graph IR do and why five passes?**
*Technical answer:* Tracing records the model as a graph; the passes fold constants, fold BatchNorm into convolutions, fuse conv-bias-ReLU, force NHWC layout, and delete dead constants. Each pass is re-run against eager fp32. The trace is bit-identical; BatchNorm folding and fusion change only last bits (relative logit error up to 7.2e-4 on MNIST, 1.4e-4 on CIFAR-10), and every image keeps its eager class. Nodes: <!-- macro:IrMnistCnnNodesTraced -->11 to <!-- macro:IrMnistCnnNodesDce -->8 and <!-- macro:IrCifarMobilenetNodesTraced -->43 to <!-- macro:IrCifarMobilenetNodesDce -->16.
*Simple answer:* The compiler first draws a map of the network, then tidies it: merging steps that always happen together and throwing away anything unused. After every tidy-up it checks the answers did not change.

**Q16. What is BatchNorm folding?**
*Technical answer:* At inference BatchNorm is a per-channel multiply and add, so it can be absorbed into the preceding convolution: `w' = w*gamma/sqrt(var+eps)` and `b' = beta + (b - mean)*gamma/sqrt(var+eps)`. It is exact in real arithmetic and changes floating-point last bits because the product is re-associated.
*Simple answer:* A normalisation step that just multiplies and shifts can be pre-multiplied into the weights, so the chip never does it.

**Q17. What does the memory planner do and why can it not go below a bound?**
*Technical answer:* It packs all intermediate tensors into one arena using their lifetimes (section D11). At the moment of peak liveness all live tensors must be in disjoint bytes, so the arena cannot be smaller than their total. Result: arena <!-- macro:ArenaMnistCnn -->7,840, <!-- macro:ArenaCifarMobilenet -->20,480 and <!-- macro:ArenaCifarResnetTiny -->49,152 bytes, equal to the bound; without reuse <!-- macro:ArenaNoPlannerMnistCnn -->13,328, <!-- macro:ArenaNoPlannerCifarMobilenet -->66,688 and <!-- macro:ArenaNoPlannerCifarResnetTiny -->114,752. Going lower needs operator reordering or changing operator semantics.
*Simple answer:* It is like packing boxes into a truck when you know exactly when each box can be unloaded. You cannot do better than the most boxes on board at once.

**Q18. Why post-training quantization and not quantization-aware training?**
*Technical answer:* PTQ is the TFLM default, keeps the trained weights fixed so the exactness study has one variable, and costs nothing detectable here (<!-- macro:QuantFpAcc -->98.70% to <!-- macro:QuantIntPerChannelAcc -->98.69% on MNIST, <!-- macro:QuantCifarMobilenetFpAcc -->83.34% to <!-- macro:QuantCifarMobilenetIntPerChannelAcc -->83.08% on CIFAR-10; both inside the 95% binomial half-widths <!-- macro:QuantFpAccCi -->0.22 and <!-- macro:QuantCifarMobilenetFpAccCi -->0.73). QAT would change the scales, not the float32-versus-float64 mechanism.
*Simple answer:* Converting a finished network is simpler and lost almost no accuracy, so there was no need to retrain with the rounding built in.

**Q19. Why per-channel weight scales and per-tensor activation scales?**
*Technical answer:* It is TFLite's scheme; a scale per output channel tracks each filter's range (important when BatchNorm spreads ranges across channels), while one scale per activation tensor keeps the kernel's inner loop cheap. Per-tensor weights were not worse here (MNIST <!-- macro:QuantIntPerTensorAcc -->98.71%, CIFAR-10 <!-- macro:QuantCifarMobilenetIntPerTensorAcc -->83.21%), but the published collapse is on large ImageNet MobileNets with 1,024 channels, and we do not claim per-tensor is free.
*Simple answer:* Each filter gets its own ruler because they can have very different sizes; each layer's output shares one ruler to keep the arithmetic fast.

**Q20. What is "double rounding" in requantization?**
*Technical answer:* TFLite's default path computes `SRDHM(acc, mult)`, the rounded high 32 bits of a 64-bit product, then a rounding right shift. Each step rounds, so a value can straddle a boundary twice. The rule is claimed only for this path, not for `TFLITE_SINGLE_ROUNDING` or float requantization.
*Simple answer:* It rounds a number twice in a row, so there are two chances for a tiny change to flip the answer.

**Q21. What exactly is the rule: order of operations, ties, bias scales, edge cases?**
*Technical answer:* Section D16. Each activation scale and each per-channel weight scale is rounded to float32. `M_c = s_x*s_w,c/s_y` is then computed in double (that association). A frexp-style decomposition gives a mantissa in [0.5,1) scaled by 2^31 and rounded half-up; if it rounds to 2^31 it is halved and the shift incremented; a shift below -31 flushes to (0, 0). The bias scale is the float64 product of two float32-exact scales and is deliberately not rounded: zero points and biases did not differ in the study (<!-- macro:ScaleRndAllZpDiff -->0 zero points, <!-- macro:ScaleRndAllBiasDiff -->2 biases). The specification is `mcugrad/quant/quantize.py`; `tests/test_quant_scales.py` pins it.
*Simple answer:* Round the three scale numbers to the precision the file format stores, and only then compute the constant, the same way TFLM does.

**Q22. What is in the generated C file and why no malloc or libm?**
*Technical answer:* Section D21. Static const tables in flash, one static aligned arena, one static function per layer with compile-time shapes, and `model_run()`. No dynamic allocation gives deterministic memory and no fragmentation; no libm (the int8 path needs only integer arithmetic) means it links on any bare-metal target; one exported symbol keeps it auditable. Cross-compiled it references no libc or libm symbol; only libgcc integer helpers appear (`__aeabi_idiv` on the M0+ for `cifar_mobilenet`).
*Simple answer:* It is one plain file with the numbers and the steps written out. It asks the chip for nothing it does not already have.

**Q23. Why scalar C and no SIMD or vendor kernels?**
*Technical answer:* Portability across Arm and Xtensa and auditability; the cost is real: on the ESP32-S3, TFLM with ESP-NN's SIMD kernels takes <!-- macro:DevLatRatioEspTflmMnistCnn -->0.47 and <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26 of our time. Calling CMSIS-NN or ESP-NN from the generated C would make the output depend on vendor code and lose the single-file property; it is a legitimate future option, and whether a SIMD path could stay bit-identical is open.
*Simple answer:* I chose plain code that works the same everywhere. A chip with special instructions beats it, and I report that openly.

**Q24. Why did you write the TFLite file format writer yourself?**
*Technical answer:* TensorFlow is forbidden by the project rules, and writing the flatbuffer ourselves keeps weights, scales and zero points identical on both sides, so any difference is arithmetic. The cost: the official converter is not in the loop, so the test does not compare our quantizer with TFLite's. Two real exporter bugs (transposed fully-connected and depthwise weights) were caught by the TFLM comparison.
*Simple answer:* I wrote the file by hand so both programs got exactly the same ingredients. It means I tested the arithmetic, not Google's converter.

**Q25. What can the fuzzer find, and what can it not?**
*Technical answer:* It generates 1,000 seeded random CNNs, runs the shipped pipeline and compares the emitted C with the simulator on 8 inputs each: <!-- macro:FuzzBytesDiff -->0 differing bytes of <!-- macro:FuzzBytes -->199,808 over <!-- macro:FuzzInputs -->7,912 inputs in <!-- macro:FuzzCompileOk -->989 compiled graphs; <!-- macro:FuzzRejected -->11 were rejected by the quantizer's pad-value range check. In development it found four real bugs (tracer, layout pass, quantizer, emitter), none in the kernels or planner. It cannot find anything the simulator and C share, such as the quantizer; its sensitivity was not measured by mutation.
*Simple answer:* It builds a thousand random little networks and checks the compiled program matches my Python version on each. It catches compiler mistakes, not a misunderstanding I put into both.

**Q26. What is the bit-exact simulator for?**
*Technical answer:* It implements exactly the integer arithmetic the C executes, so the host can predict the C's output (and accuracy) on thousands of images, drive the fuzzer, and run the scale study without a board. It agrees with the C on every image compared (<!-- macro:BitexactMnistCnnMismatch -->0 of <!-- macro:BitexactMnistCnnN -->1,000 MNIST and <!-- macro:BitexactCifarMobilenetMismatch -->0 of <!-- macro:BitexactCifarMobilenetN -->1,000 CIFAR-10).
*Simple answer:* It is a Python twin of the chip's arithmetic. If twin and chip agree, I can test on my laptop and trust it.

**Q27. How is latency measured?**
*Technical answer:* One untimed warm-up inference, then 5 passes over every embedded test image; each inference is timed individually (RP2040: 1 MHz 64-bit timer; ESP32-S3: `esp_timer`); the reported number is the median over the 5 passes of each pass's median per-image time (MLPerf Tiny style). The timed region runs from the flash-resident input to the logits, so TFLM's input copy is inside it. Run-to-run spread rounds to <!-- macro:DevRpMcugradMnistCnnRunSpreadPct -->0.0% in every cell.
*Simple answer:* Each picture is timed on the chip's own clock, the middle value is taken, and the whole thing is repeated five times.

**Q28. Why a hash over all the output bytes?**
*Technical answer:* It is the leg-A test. A hash changes if any one output byte of any image changes; accuracy would not. It is computed outside the timer and compared with the host build and across runtimes.
*Simple answer:* It is a fingerprint of every answer. If even one digit differs, the fingerprint changes.

## C. Results

**Q29. How much faster is it on the Raspberry Pi Pico, and against what?**
*Technical answer:* Against TFLM with CMSIS-NN kernels: <!-- macro:DevLatRatioRpTflmMnistCnn -->1.43 times (MNIST, <!-- macro:DevRpMcugradMnistCnnMsMedian -->30.0 against <!-- macro:DevRpTflmMnistCnnMsMedian -->42.8 ms) and <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20 times (CIFAR-10, <!-- macro:DevRpMcugradCifarMobilenetMsMedian -->179.5 against <!-- macro:DevRpTflmCifarMobilenetMsMedian -->215.6 ms). Against TFLM's reference kernels (the registered comparison): <!-- macro:DevLatRatioRpTflmRefMnistCnn -->3.94 and <!-- macro:DevLatRatioRpTflmRefCifarMobilenet -->3.28 times. Medians of five run-medians; 125 MHz; `-O3 -DNDEBUG` for every runtime.
*Simple answer:* On the Pico my program finishes the same job in about 70 to 83 percent of the time Google's best Pico setup takes, and about a quarter to a third of the time of its plain version.

**Q30. CMSIS-NN has no SIMD on a Cortex-M0+, so is beating it meaningless?**
*Technical answer:* It is a weaker baseline than CMSIS-NN on an M4 or M55, and the abstract says "no SIMD" for that reason. What the comparison shows is that on an in-order core without SIMD, removing the interpreter and using straight-line code with compile-time shapes beats Arm's generic kernels inside TFLM, even though that build uses the second core for part of the work. It shows nothing about SIMD cores, and the ESP32-S3 shows the opposite.
*Simple answer:* It is a fair win on this particular chip, which has none of the special instructions the library was built for. It does not mean I beat the library on better chips; I do not.

**Q31. If TFLM with CMSIS-NN uses two cores, why does it still lose?**
*Technical answer:* pico-tflmicro's matrix-multiply kernel offloads to the second core (`TF_LITE_PICO_MULTICORE` defined unconditionally), which helps the 1-by-1 and some general convolutions. The interpreter's per-operator dispatch, generic non-SIMD kernels and run-time shape handling cost more than the second core recovers on these small models. We did not separate the effects; tflmc (TFLM kernels without the interpreter) would be the right control and has not been run. There is no single-core CMSIS-NN number because the flag cannot be turned off without editing the library.
*Simple answer:* The extra helper core does not make up for the overhead of reading the recipe each time. I have not yet measured exactly how much each part contributes.

**Q32. Why do you lose on the ESP32-S3?**
*Technical answer:* TFLM with ESP-NN uses the LX7's SIMD instructions; our C is scalar. TFLM takes <!-- macro:DevLatRatioEspTflmMnistCnn -->0.47 and <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26 of our time (<!-- macro:DevEspTflmMnistCnnMsMedian -->6.7 against <!-- macro:DevEspMcugradMnistCnnMsMedian -->14.4 ms; <!-- macro:DevEspTflmCifarMobilenetMsMedian -->25.9 against <!-- macro:DevEspMcugradCifarMobilenetMsMedian -->99.7 ms). On the original ESP32 (LX6), where ESP-NN has no SIMD path, TFLM with ESP-NN takes <!-- macro:DevLatRatioLxSixTflmMnistCnn -->1.83 and <!-- macro:DevLatRatioLxSixTflmCifarMobilenet -->1.21 times ours, consistent with SIMD being the cause. The SPEC predicted this before measuring.
*Simple answer:* The ESP32-S3 has special instructions that do several multiplications at once, and Espressif's library uses them. My plain code does not. I said in advance this would happen.

**Q33. Why is onnx2c's float32 build faster than yours on the ESP32-S3 CIFAR-10 model?**
*Technical answer:* It takes <!-- macro:DevLatRatioEspOnnxTwocCifarMobilenet -->0.85 of our time on CIFAR-10 (<!-- macro:DevEspOnnxTwocCifarMobilenetMsMedian -->85.2 against <!-- macro:DevEspMcugradCifarMobilenetMsMedian -->99.7 ms) but <!-- macro:DevLatRatioEspOnnxTwocMnistCnn -->1.13 on MNIST. The paper's explanation, an inference not a profile: the LX7 has a single-precision FPU, and onnx2c's multiply-accumulate loop uses fused multiply-add, whereas ours must sign-extend every loaded int8 and the 64-bit requantization product compiles to two inline multiplies. It needs <!-- macro:DevPeakRamEspOnnxTwocCifarMobilenet -->211 against <!-- macro:DevPeakRamEspMcugradCifarMobilenet -->38 KB of peak RAM, and its output is not bit-identical (accuracy <!-- macro:DevEspOnnxTwocCifarMobilenetAcc -->83.50% against <!-- macro:DevRpMcugradCifarMobilenetAcc -->83.25%).
*Simple answer:* That chip can do decimal arithmetic in hardware, so a decimal-number program runs well on it, at the price of five times the memory and answers that are not exactly identical.

**Q34. How much memory does it save, and is the RAM comparison fair?**
*Technical answer:* Peak RAM on the RP2040: <!-- macro:DevPeakRamRpMcugradMnistCnn -->24 and <!-- macro:DevPeakRamRpMcugradCifarMobilenet -->32 KB against <!-- macro:DevPeakRamRpTflmMnistCnn -->67 and <!-- macro:DevPeakRamRpTflmCifarMobilenet -->111 KB for TFLM with its shipped arena. The shipped arena is generous (four times our arena plus 16 KB). Tightened to what TFLM reports using (arithmetic on the logs, not a re-measurement) TFLM needs <!-- macro:DevPeakRamTightRpTflmMnistCnn -->29.4 and <!-- macro:DevPeakRamTightRpTflmCifarMobilenet -->59.2 KB on the RP2040 and <!-- macro:DevPeakRamTightEspTflmMnistCnn -->33.4 and <!-- macro:DevPeakRamTightEspTflmCifarMobilenet -->63.6 KB on the ESP32-S3; the leg still holds in <!-- macro:DevClaimRTightHolds -->4 of 4 cells, the closest by <!-- macro:DevClaimRTightMinMarginPct -->6.8%. That is why the abstract says "less", not "a fraction".
*Simple answer:* Against the setup TFLM ships with, it uses roughly a third or less of the memory. If you shrink TFLM's scratch space as far as it can go, we are still smaller, but only by 7% at the closest.

**Q35. Is the flash saving real, and against whom?**
*Technical answer:* Model plus runtime on the RP2040: <!-- macro:LinkmapRpMcugradMnistCnnModelRuntimeKb -->15 and <!-- macro:LinkmapRpMcugradCifarMobilenetModelRuntimeKb -->61 KB against <!-- macro:LinkmapRpTflmMnistCnnModelRuntimeKb -->93 and <!-- macro:LinkmapRpTflmCifarMobilenetModelRuntimeKb -->143 KB (TFLM with CMSIS-NN) and <!-- macro:LinkmapRpTflmRefMnistCnnModelRuntimeKb -->72 and <!-- macro:LinkmapRpTflmRefCifarMobilenetModelRuntimeKb -->110 KB (reference). The difference is runtime code. Against onnx2c it is close (<!-- macro:LinkmapRpOnnxTwocMnistCnnModelRuntimeKb -->18 and <!-- macro:LinkmapRpOnnxTwocCifarMobilenetModelRuntimeKb -->65 KB on the RP2040) and a tie on the ESP32-S3. Not every part of the 2 MB flash is binding: the test set alone is large, so flash matters more on smaller parts or when many models share an interpreter.
*Simple answer:* Against Google's interpreter yes, a big saving in program size. Against another code generator it is about the same.

**Q36. What did fusion buy?**
*Technical answer:* On the RP2040 the unfused builds are slower (<!-- macro:DevRpMcugradMnistCnnNofuseMsMedian -->41.5 against <!-- macro:DevRpMcugradMnistCnnMsMedian -->30.0 ms; <!-- macro:DevRpMcugradCifarMobilenetNofuseMsMedian -->255.2 against <!-- macro:DevRpMcugradCifarMobilenetMsMedian -->179.5 ms) and need <!-- macro:CodegenMnistCnnNofuseArenaPct -->60.0% more arena. Accuracy is not a benefit: paired over the embedded sets fusion changes <!-- macro:PairedCifarMobilenetFusedNofuseChanged -->19 of <!-- macro:PairedCifarMobilenetFusedNofuseN -->400 CIFAR-10 predictions with exact McNemar p = <!-- macro:PairedCifarMobilenetFusedNofuseMcnemarP -->1.00.
*Simple answer:* Merging steps makes it faster and uses less memory. It does not make it more accurate.

**Q37. Why 400 CIFAR-10 images on the device and 1,000 on the host?**
*Technical answer:* Flash. 1,000 CIFAR-10 images are 3,073,000 bytes of constant data, which fits neither board; 400 (<!-- macro:LinkmapRpMcugradCifarMobilenetTestset -->1,229,200 bytes) is the largest round figure that fits the tighter of the two. The host checks use 1,000, and the device hash covers every embedded image.
*Simple answer:* The test pictures have to live in the chip's memory too, and 1,000 colour pictures do not fit.

**Q38. Why does onnx2c score exactly the same accuracy as your int8 models?**
*Technical answer:* onnx2c compiles the QDQ form of the same quantized graph, so it runs the same int8 weights and activation ranges in float arithmetic; on the RP2040 that reproduces the same predictions (<!-- macro:DevRpMcugradMnistCnnAcc -->98.20% and <!-- macro:DevRpMcugradCifarMobilenetAcc -->83.25%). It is not the same program: on the ESP32-S3 its CIFAR-10 accuracy is <!-- macro:DevEspOnnxTwocCifarMobilenetAcc -->83.50% and its hash differs from the RP2040's.
*Simple answer:* It is running the same numbers, just stored as decimals, so mostly the same answers, but not always.

**Q39. What did QEMU add?**
*Technical answer:* Correctness on both instruction sets before the boards arrived (all <!-- macro:EmuRuns -->12 runs bit-identical to the host, including the 64-bit requantization helpers) and a deterministic instruction count: <!-- macro:EmuArmRatioMnistCnn -->3.64 and <!-- macro:EmuArmRatioCifarMobilenet -->3.05 times fewer ARMv6-M instructions than TFLM reference kernels (QEMU counts, not latency). The emulated ratio turned out to be within <!-- macro:EmuDevRatioMaxAbsDiffPctArm -->7.5% of the measured RP2040 latency ratio; the Xtensa counts are confounded by flag and assertion differences and are not interpreted.
*Simple answer:* It let me test on pretend chips before I had real ones. It correctly predicted the Pico's relative speed, but only roughly, and I never present it as real speed.

**Q40. What about energy?**
*Technical answer:* Not measured; every energy macro is `\todo{MEASURE}`. A schema (`results/energy.csv`), a marker-pin protocol (RP2040 GP15, ESP32-S3 GPIO4) and a procedure (`docs/ENERGY_PROCEDURE.md`) exist, but they need a source meter and jumper wires. No energy claim is made.
*Simple answer:* I did not measure battery use, so I do not claim anything about it.

## D. Validity and honesty

**Q41. What is wrong with the ESP32-S3 numbers?**
*Technical answer:* The captured images were built in directories whose cached configuration predated the repository's assertions-off default, so ESP-IDF assertions were on. TFLM's reference kernels then bounds-check every tensor offset, while our C and onnx2c's contain no assertions. The ESP32-S3 reference-kernel ratios (<!-- macro:DevLatRatioEspTflmRefMnistCnn -->10.07 and <!-- macro:DevLatRatioEspTflmRefCifarMobilenet -->8.61) are upper bounds and appear nowhere in the abstract; the like-for-like figures are the ESP32's (<!-- macro:DevLatRatioLxSixTflmRefMnistCnn -->4.03, <!-- macro:DevLatRatioLxSixTflmRefCifarMobilenet -->3.38) and the RP2040's. The vendor-kernel ratios and our own latencies are unaffected to first order, since neither contains assertions. The recapture script exists and has not been run.
*Simple answer:* A safety-check switch was left on for Google's code on one board, making it look slower than it is. I found it myself, disclosed it, and did not use those numbers in the headline.

**Q42. You measured one board of each type. Is that enough?**
*Technical answer:* It is a limitation. Run-to-run spread is <!-- macro:DevRpMcugradMnistCnnRunSpreadPct -->0.0% on these near-deterministic cores, so the repeats only guard against timer jitter; unit-to-unit and build-to-build variation are not sampled, and the 16 verdicts share one compiler, harness and pair of graphs. The smallest latency margin in the registered legs is <!-- macro:DevLatRatioRpTflmRefCifarMobilenet -->3.28 times, far above plausible unit variation (a published second RP2040 unit agreed within 0.075% on another workload).
*Simple answer:* Yes, one of each. The gaps I report are large compared with the differences you would expect between two chips of the same kind, but I have not proved that with a second chip.

**Q43. The claim is in your own repository. Why should anyone believe it was registered in advance?**
*Technical answer:* Git commit time stamps can be forged by the committer, so the registration is only as strong as the repository's history. What can be checked: commit `34bd0a7` (2026-10-10 14:52) against first-capture logs committed on 2026-10-13/14; the SPEC states the refutation rule; and several parts (F, static R, host A) were knowable at registration, which the paper says. A stronger registration (a public timestamped service) was not used.
*Simple answer:* It is as trustworthy as my commit history, which a reader can inspect but not independently verify. That is why I describe it as a written-down expectation, not an outside-certified one.

**Q44. You select the best checkpoint on the test set. Are your accuracies inflated?**
*Technical answer:* Yes, the test split is also the validation split, and the paper says so. The epoch-selection effect is bounded: best minus final epoch is at most <!-- macro:TrainBestFinalMaxGap -->0.11 points on any completed run, smaller than the binomial half-widths (<!-- macro:QuantFpAccCi -->0.22 and <!-- macro:QuantCifarMobilenetFpAccCi -->0.73 points) and the seed spread. It does not bound choosing the recipe while looking at the test set. None of the main claims depends on accuracy.
*Simple answer:* Slightly, yes. I measured how much picking the best moment could matter, and it is tiny compared with the other uncertainty. My main results are about whether outputs match, not about getting a high score.

**Q45. Only two models are on the boards. Is that a general result?**
*Technical answer:* No. The scale study covers <!-- macro:ScaleRndTrainedArchs -->3 architectures (including a ResNet-8 with residual adds) and <!-- macro:ScaleRndAllModels -->42 graphs, which shows the mechanism is general to TFLite's double-rounding path; but bit-identity to TFLM is demonstrated on device for two models only, and the residual `add` has no TFLM check. The script for ResNet-8 against TFLM exists and has not been run.
*Simple answer:* The effect shows up in three kinds of network. The "identical to Google's program" proof is for two of them so far.

**Q46. You wrote the TFLite file yourself. What does identity prove?**
*Technical answer:* That TFLM's kernels and requantization produce the same integers as ours from the same quantized graph. It does not test our quantizer against the TFLite converter. If the exporter and the simulator shared a misreading of the format, TFLM would agree with a program the converter never produces; the two real exporter bugs caught by this comparison show it is sensitive to such errors, but it is not proof. The abstract says "the TFLite converter is not in the loop".
*Simple answer:* It proves my program does the same sums as Google's when given the same ingredients. It does not prove I chose the ingredients the way Google's converter would.

**Q47. Did the two class flips make the network better or worse?**
*Technical answer:* Not recorded. `results/scale_rounding.csv` has accuracy under both derivations (equal at 83.08% on the deployed network) and the flip count, not the direction of each flip. It is a one-line addition to the bench for the full paper.
*Simple answer:* I do not know yet whether one got fixed and one got broken, or both just changed between wrong answers. I will record it.

**Q48. Can I reproduce this? Is there an artifact?**
*Technical answer:* Every number regenerates from committed `results/*.csv` and logs by `bench/make_tables.py` (section 8). The device logs are committed; the retrained weights reproduce only statistically at HEAD (check out the logged commit for bit-identity); the device images were built from working trees whose uncommitted changes are not recorded. No public artifact link exists yet; whether to publish the repository is the author's decision before submission.
*Simple answer:* Yes, one command rebuilds every table from the saved measurements. Re-training the networks gives nearly, not exactly, the same ones.

**Q49. Seeds 1 and 2 and ResNet-8 were resumed with the optimizer reset. Does that taint them?**
*Technical answer:* It changes their trajectories (momentum restarted at zero; schedule and data order replayed), so the CIFAR-10 seed spread mixes seed and procedure, since seed 0 was not resumed. The deployed network is seed 0. The scale study does not depend on training accuracy. The spread is used for one purpose only: it is larger than every quantization difference.
*Simple answer:* Two of the practice runs were restarted after a computer reboot, which slightly changes how they trained. The network I deployed was not restarted.

**Q50. Why was the deployed CIFAR-10 seed the worst of three?**
*Technical answer:* Seed 0 was trained and deployed first; seeds 1 and 2 finished later. It is the minimum (<!-- macro:TrainCifarOneZeroSgdSZeroBestVal -->83.34%, against <!-- macro:TrainCifarOneZeroSgdSOneBestVal -->84.41% and <!-- macro:TrainCifarOneZeroSgdSTwoBestVal -->83.90%), so the downstream results are not measured on a lucky draw, though it is also the weakest checkpoint.
*Simple answer:* I used the first network I trained, which happened to be the weakest, so I did not cherry-pick a good one.

## E. Expert

**Q51. Does the rule matter if I only use TFLM?**
*Technical answer:* No: TFLM derives multipliers from its own float32 scales consistently. It matters when something else (a Python simulator, a code generator, an accelerator compiler) must reproduce TFLM's outputs bit for bit, for golden-vector tests or certification. To apply it in your own converter: round every scale (activations and per-channel weights) to float32 at creation, before computing any multiplier (`mcugrad/quant/quantize.py::_f32`), then verify by diffing per-logit outputs against TFLM on a few thousand images, not by accuracy.
*Simple answer:* If you only ever use Google's program you will never see it. It matters when you build something else that has to match it exactly.

**Q52. TFLM computes some multipliers in float32, not double. Does that affect the rule?**
*Technical answer:* The paper notes that TFLM's derivation is a double-precision product for per-channel layers and a float32 product on the per-tensor fully-connected path. Both deployed models matched on every logit, so whichever path their layers take is covered by that evidence; the generator of the CMSIS-NN issue broke the second condition (arithmetic) where our quantizer broke the first (input precision). Other layer types and other TFLM versions are not covered.
*Simple answer:* TFLM does the arithmetic slightly differently on one kind of layer; for the models I tested it all matched, but I make no promise beyond them.

**Q53. Do int32 accumulators suffice?**
*Technical answer:* Each int8 product is at most 2^14 in magnitude, so a K-tap dot product is bounded by K times 2^14 plus the bias, well inside int32 for K up to about 2^17. It is checked, not assumed: `int8ops.py::fold_bias` rejects any layer whose partial sums could leave int32.
*Simple answer:* The totals cannot get big enough to overflow, and the compiler checks that for every layer.

**Q54. What if a layer's requantization shift exceeds 31?**
*Technical answer:* It is rejected at quantization and emission, since a C shift of 32 or more on a 32-bit integer is undefined; below -31 the multiplier is flushed to zero as TFLite does. No `shift > 30` clamp is applied because TFLite applies one only under single rounding. Every shift in both deployed models is at most 0.
*Simple answer:* The compiler refuses to produce code that would be undefined in C.

**Q55. Why is your SRDHM written differently from gemmlowp's?**
*Technical answer:* `floor((a*b + 2^30) >> 31)` has fewer operations; `mg_int8.h` argues equivalence for both signs of the product, with `INT32_MIN * INT32_MIN` returning `INT32_MAX`. Commit `5f51cf3` reports identical logits on every image on both instruction sets, and `tests/test_int8_kernels.py` compares it with a big-integer reference including limb-boundary cases. On the Cortex-M0+ it is split into four 16-bit products because there is no 32-by-32-to-64 multiply.
*Simple answer:* I rewrote one calculation in a faster but mathematically equal form and proved on every test picture that the answers did not change.

**Q56. What would happen on a Cortex-M4 with an FPU?**
*Technical answer:* Nothing in the deployed path changes: the generated code is integer-only. ARMv7E-M has a 32-by-32-to-64 multiply and a hardware divide, so `MG_SRDHM_SPLIT16` (enabled only for ARMv6-M) is off and the int64 product compiles inline. The arithmetic should remain bit-exact (it assumes arithmetic right shift of negative `int32_t`, which GCC and clang define), but no Cortex-M4 image has been built or emulated here.
*Simple answer:* It should work and match, but I have not tried it, so I do not claim it.

**Q57. Can two tasks or both cores call `model_run` at once?**
*Technical answer:* No: the single static arena makes it non-reentrant; concurrent calls corrupt each other. Serialise with a mutex or give it one owning task; two concurrent models need two emitted files with distinct arenas. Not exercised here.
*Simple answer:* It uses one shared scratch area, so only one thing can run it at a time.

**Q58. Does the planner ever beat plain greedy? Why include a hill climb?**
*Technical answer:* On the three real graphs no: greedy already reaches the bound and the hill climb performs zero iterations. It is included because first-fit is not optimal in general (adversarial hand-built sets show greedy 2,096 and best fit 2,272 against a bound of 1,488 that the hill climb attains) and because TVM's USMP has the same refinement. The planner is a correctness check, not a result; the meaningful ablation is planner on versus off.
*Simple answer:* For these networks the simple method is already perfect. The fancier method is insurance for harder networks, and I do not claim it as an achievement.

**Q59. What would make you abandon the main claim?**
*Technical answer:* A converter-to-TFLM comparison in which float32-derived multipliers still disagree on convolution or fully-connected layers, or evidence that TFLM itself computes multipliers from float64 metadata somewhere. Neither has been observed; `add` on a board remains untested.
*Simple answer:* If I found a case where doing it the TFLM way still gave different answers, I would have to retract it. I have not found one.

**Q60. What does the title's "bit-identical" not cover?**
*Technical answer:* Unfused graphs (different integer program, different hash), models other than the two on a board, the residual `add`, `softmax` on a board, cores other than the Cortex-M0+ and the two Xtensa parts tested, and TFLM paths with single rounding.
*Simple answer:* It covers the two networks and three chips I tested, in the form I tested them, and nothing beyond that.

---

# 10. Future work

In priority order for the full paper (target LCTES or ESWEEK 2027; venue facts and dates are **not yet collected**, to be gathered in January after the CODAI notification on 8 December 2026; `paper/codai/NEXT_PAPER_NOTE.md`).

**Experiments that close known gaps (each already has a command; section 5.3).**

1. **G4: ResNet-8 and the residual `add` against TFLM**, on the host and on both boards (`bench/fullpaper_resnet8_tflm.sh`). Success: every logit agrees; a disagreement would be a finding about the `add` requantization path, which the scale study already shows is exposed.
2. **G5: recapture the ESP32-S3 with assertions off and a measured tight TFLM arena** (`bench/fullpaper_esp32s3_recapture.sh`). It would make the ESP32-S3 ratios like-for-like and turn the tightened-RAM figures from arithmetic into measurements. Prediction to test: the reference-kernel ratio falls toward the ESP32's <!-- macro:DevLatRatioLxSixTflmRefMnistCnn -->4.03 and <!-- macro:DevLatRatioLxSixTflmRefCifarMobilenet -->3.38.
3. **G6a: an int8 code-generator control** (tflmc, then microTVM AOT, if feasible) on the same `.tflite`, to separate "no interpreter" from "better kernels" in the RP2040 win.
4. **A single-core CMSIS-NN number** by building the library with the second-core worker disabled (requires editing pico-tflmicro; the flag is unconditional).
5. **G6: a third model family and a RISC-V board**, because reviewers will ask whether the M0+ result is a property of the generator or of one in-order core.

**Strengthening the finding.**

6. Record the **direction of every class flip** (one line in `bench/bench_scale_rounding.py`).
7. Extend the scale study: more checkpoints, a third architecture family, varied calibration sets, and a per-activation statistic, so the "argmax tests stay silent" claim does not rest on one deployed MobileNet.
8. Test the official TFLite converter: convert one model with TensorFlow's converter and either compare flatbuffer fields or import it into the simulator, to answer whether converter-made models reproduce the mismatch (reviewer J's question 1).
9. Measure which other generators (TinyEngine, microTVM AOT, tflmc, vendor tools) derive multipliers from float64 scales.

**Strengthening the tooling.**

10. A **mutation test for the fuzzer**: inject a one-step rounding change in the C only and see whether the fuzzer catches it; and fuzz against TFLM, not only the simulator.
11. An optional SIMD path behind `#ifdef` with a scalar fallback (the repository rule), and a test of whether it keeps bit-identity by hash; a per-layer latency profile on the ESP32-S3 to replace the inferred explanation of the onnx2c and ESP-NN results.
12. A Cortex-M4 target in QEMU, to test the path where the 16-bit split is off; re-run the Xtensa QEMU counts under the corrected flags.
13. **Energy per inference** with a source meter and the marker-pin procedure (`docs/ENERGY_PROCEDURE.md`).
14. Better calibration (percentile or MSE clipping) and QAT, as orthogonal accuracy work.

**Writing and housekeeping.**

15. Read TinyGen (CC 2026) in full through the university proxy; cite Liu et al., nanoglia, DORY, Deeploy, MicroFlow, Glow in the full paper; never write "first bit-exact".
16. Decide whether to publish the repository as an artifact; name the co-author in the author block (G2); send the organisers the anonymity/archival email (G1); re-read the live call (G3).
17. Refresh the stale documents (`README.md`, `results/README.md`, `PLAN.md`, `HARDWARE_TODO.md`, `docs/EXPLAINER.md`, `docs/QA.md`) that still say "no board attached": this dossier supersedes the last three.
18. If the workshop is non-archival, the abstract costs nothing against a spring venue's prior-publication rule; if it is archival the full paper must cite it and add clearly new material (items 1 to 5). Record the organisers' answer in `paper/codai/SUBMISSION_CHECKLIST.md`.
