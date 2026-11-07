# Review: "Train-to-C99 Int8 Inference for Microcontrollers, Bit-Identical to TFLM and Faster on a Cortex-M0+"

## 1. Score: 3 (borderline, leaning accept)
A careful, in-scope abstract with one modest, real finding, under a title that leads with its weakest claim.

## 2. Summary
One stdlib-only Python codebase trains, quantizes (TFLite scheme) and emits freestanding C99, with differential checks between every pair of stages. Evidence: the emitted C matches the simulator on 2,000 images and on a fuzzer over 989 CNNs; it matches TFLM's output bytes (FNV hash) on RP2040 and ESP32-S3; float32-derived multipliers change 17 of 24 graphs' logits. Table 1 compares RP2040 latency, flash and RAM against TFLM (CMSIS-NN and reference kernels) and fp32 onnx2c.

## 3. Reasons to reject
None is serious enough to reject a one-page workshop abstract. Main weaknesses:
1. **The title overclaims.** "Faster on a Cortex-M0+" rests on the CMSIS-NN comparison, which the text concedes "is reported, not registered". The pre-registered claim covered only the reference kernels. On the ESP32-S3 the work loses 2-4x ("0.47× and 0.26×"), and an fp32 onnx2c build beats it on CIFAR-10 ("0.85×").
2. **Nothing explains the speedup.** tflmc [9] (TFLM kernels without the interpreter) is the obvious control, and it is cited but not run.
3. **The oracle and the baselines are weaker than they look.** TFLM consumes a .tflite produced "by our own flatbuffer writer", so it checks kernel arithmetic, not quantization. The fuzzer compares two components that "share the quantizer". The onnx2c fp32 soft-float baseline is a strawman on an M0+.

## 4. Poster questions
1. Is TFLM CMSIS-NN slower even though it "runs part of the work on the second core" while you use one? How much of the 1.43× is interpreter or dispatch overhead? Measure it with tflmc.
2. Were all runtimes built with the same toolchain and -O3? Which op resolver did TFLM use?
3. How did you measure peak RAM (stack painting?), and what were the tightened-arena numbers, which you derived only by "arithmetic on the logs"?
4. Why does fp32 onnx2c score exactly 98.20% and 83.25%, the same as int8? And why do you use 400 CIFAR images on the device but 1,000 on the host?
5. What prevents a TFLM comparison for residual add and ResNet-8: your flatbuffer writer, or TFLM?

## 5. Fairness of the comparison
- **TFLM reference:** fair, and the claim was registered.
- **TFLM CMSIS-NN:** plausible but unexplained. CMSIS-NN has no SIMD path on the M0+, so this mostly measures interpreter overhead plus a scalar CMSIS-NN fallback.
- **onnx2c:** not comparable on the RP2040 (fp32 against int8, soft float). Report it as a reference point only and drop the "12.76×" from any headline.
- **Missing:** variance (you report the median of five passes with no spread), compiler flags per runtime, an ESP32-S3 table, and int8 code-generator baselines (tflmc, microTVM).
- **Novelty of Section 3:** the float32-scale rule is how TFLM already behaves, and [1] reported it first. The contribution is measuring it, and that should be stated more modestly.

## 6. Format compliance
Compliant. The body fits on page 1 and the references spill onto page 2, which the call allows ("1 page ... excluding references"). It uses the ACM template, as the call requires, and is anonymized. Table 1's font is very small.
