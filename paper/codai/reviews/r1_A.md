# Review r1_A — "Train-to-C99 Int8 Inference for Microcontrollers, Bit-Identical to TFLM and Faster on a Cortex-M0+"

## 1. Score: 3 (borderline)
Honest measurements and a real engineering lesson, but the headline rests on the one board where the baseline has no SIMD, and the page states no accuracy number.

## 2. Summary as I read it
A stdlib-only Python framework trains an int8 CNN, quantizes it TFLite-style, and emits one C99 file; every stage is differentially tested against the previous one. On RP2040 the output hash matches TFLM on all test images and latency is 1.43x/1.20x better than TFLM+CMSIS-NN with less flash/RAM; on ESP32-S3 TFLM's SIMD kernels win by 2-4x. Deriving multipliers from float64 instead of float32 scales flips 2/10,000 CIFAR classes versus TFLM at unchanged accuracy, so argmax tests miss it.

## 3. Top reasons to reject
1. **Speed claim is a SIMD-free artefact.** "our compiler's scalar C beats TFLM even with CMSIS-NN" — on Cortex-M0+ CMSIS-NN has no DSP/SIMD path, so it is near the reference kernel. The ESP32-S3 line ("0.47x and 0.26x our compiler's latency") shows what a real vendor kernel does. Title and abstract lead with the favourable board.
2. **Registered claim != headline claim.** The registered leg is "lower latency than TFLM's reference kernels"; the abstract sells "faster ... than TFLM with CMSIS-NN kernels", unregistered and true on one board of two. "registered before the first board capture" — where? Nothing is checkable.
3. **No accuracy, no model, no setup.** "at unchanged accuracy" is never quantified; no params/MACs, clock, -O level, toolchain, or run count behind "unrounded medians".

## 4. Poster questions
1. MNIST and CIFAR-10 test accuracy, fp32 and int8? Params/MACs per model?
2. Was TFLM+CMSIS-NN built with the same -O level, assertions off, same clock? Using "part of the work on the second core" and still losing smells like a misconfigured baseline.
3. Table 1: onnx2c float32 CIFAR flash 65 KB vs your int8 61 KB. Float32 weights should be ~4x int8; what fills your 61 KB?
4. The fuzzer compares your emitter to your own simulator. Was any random graph checked against TFLM? Why did 11 of 1,000 fail to compile?
5. Is "round every scale to float32" more than "do what the TFLite converter does"? [1] already names the same root cause.

## 5. Unclear / overclaimed / missing
- "Bit-identical ... on every embedded test image": how many fit on device? Unstated.
- "the differential oracle at every stage is [new]": unsupported; stage-vs-stage checks are standard compiler testing.
- "LOAD lower bound" undefined.
- RAM leg "with TFLM's arena tightened ... (arithmetic on the logs)" is computed, not measured, yet sits beside measured cells.
- ResNet-8 appears in Sec. 3 with no device or TFLM result.
- "17 of the graphs produce a differing int8 logit" — over how many inputs?
- 2/10,000 class flips is tiny; "silently disagrees ... on the class of some images" oversells it.
- Missing: artifact statement, accuracy, run-to-run variance, clock, one-line model descriptions.

## 6. Compliance
Call: "limited to 1 page (extended abstract format), excluding references." Body ends on page 1; page 2 is references only. ACM template used. Compliant.
