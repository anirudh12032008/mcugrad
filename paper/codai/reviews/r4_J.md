# CODAI 2027 review: "mcugrad: Train-to-C99 Int8 Inference Bit-Identical to TFLM, and the Float32 Scales It Depends On"

Reviewer J. Cold read of build/main.pdf (pages 1-2) and CALL_TEXT.md only.

## 1. Summary

The submission describes mcugrad. It trains an int8 CNN, quantizes it and emits a single self-contained C99 file, all from one stdlib-only Python codebase, and it checks each stage against the one before it (finite differences, an eager fp32 reference, a bit-exact simulator, a Csmith-style fuzzer, and TFLM on device). Its main finding is a "float32-scale contract": the output is bit-identical to TFLM only when requantization multipliers come from scales rounded to float32 and the multiplier is then computed in double. Skipping that step changes 99.0% of multipliers by at most 1.3e-7 relative, gives a different int8 logit in 17 of 24 graphs, and changes the class of 2 of 10,000 images on one model. On the RP2040 the emitted code is faster than TFLM with CMSIS-NN (1.43x and 1.20x) and uses less flash and RAM. On the ESP32-S3, TFLM's ESP-NN SIMD kernels win, and the paper says so plainly.

## 2. Score

**Accept.** Confidence: 4/5 (high on scope and internal consistency, medium on novelty against unpublished practice in TFLM-compatible toolchains).

The paper is in scope (code generation for uC, quantization, a deployment-tooling finding). It fits the 1-page limit with references on page 2 and uses the ACM template. The finding is concrete and practical, and the authors are unusually open about where they lose. The weaknesses are density and a few undefined terms, not missing evidence.

## 3. REJECT-LEVEL issues

None.

I checked these candidates and rejected each one:
- Page limit: the body ends on page 1 and page 2 holds only references, which the call explicitly allows ("1 page ... excluding references").
- Headline claim: "Bit-Identical to TFLM" is supported by "All fused captures of a model, by mcugrad and by TFLM, report the same FNV-1a hash on every output byte on every board". The second half of the title is supported by the 24-graph and MobileNet experiment in Section 3.
- Speed claim: the table supports the abstract's 1.43x and 1.20x (42.8/30.0 and 215.6/179.5). The opposite ESP32-S3 result is stated, not hidden.
- Missing baseline: TFLM, with both its reference and vendor kernels, is the right comparison for a bit-identity claim. onnx2c is a reasonable second code generator.

## 4. Major issues

**M1. Placeholder author block (must fix before submission).** The author line reads "[FACULTY CO-AUTHOR NAME]", and the page-2 running header reads "Anirudh Sahu and [FACULTY CO-AUTHOR NAME]". A placeholder in a submitted PDF looks unfinished. Fix: put in the real co-author, or remove the line and the header entry.

**M2. "MobileNet" appears without being introduced.** The quote is "On the deployed MobileNet, 32 of 10,000 images differ and 2 change class at unchanged accuracy". Nothing before this says which deployed model is a MobileNet or which dataset the 10,000 images come from. The device test sets are 1,000 MNIST and 400 CIFAR-10 images, and Section 4 says "two models". The reader cannot connect this to Table 1. Fix: "On the deployed CIFAR-10 model (a MobileNet-style CNN), 32 of the 10,000 CIFAR-10 test images differ in some logit and 2 change class, at unchanged accuracy." Use the actual architecture name if it is something else.

**M3. The sentence about the TFLM check contradicts Section 3.** The quote is "Simulator and emitter share the quantizer, so TFLM below checks the integer program, not the quantizer." But Section 3 says the TFLM comparison is what exposed the quantizer's multiplier derivation. TFLM recomputes multipliers from the stored scales, so it does check that step independently. It does not check calibration or scale choice. Fix: "Simulator and emitter share the quantizer, so this check cannot catch quantizer errors; TFLM, which re-derives multipliers from the stored scales, checks the integer program and the multiplier derivation, but not calibration."

**M4. "Reported, not registered" is unexplained jargon.** The quote is "Beating the CMSIS-NN build (Table 1) is reported, not registered". Most readers will not see the link to the "four-leg claim ... committed three days before the first board capture", and the result in the abstract is exactly the one that was not pre-registered. Fix: "The win over the CMSIS-NN build (Table 1) was not among the pre-committed claims; we report it as an observed result."

**M5. The abstract's single-core comparison is ambiguous.** The quote is "runs 1.43x ... faster on one core than TFLM with CMSIS-NN kernels". It reads as if both runtimes ran on one core. Section 4 says the CMSIS-NN build "runs part of the work on the second core", and it has no SIMD path on the M0+, which explains the result. Fix: "runs 1.43x (MNIST) and 1.20x (CIFAR-10) faster, using one core, than TFLM with CMSIS-NN kernels (which have no SIMD path on the M0+ and use both cores)".

## 4b. Minor issues

- **m1. Fuzzer units.** The quote is "found 0 differing bytes in 199,808". The unit is unclear (output bytes summed over 7,912 inputs?), and the paper does not say why 11 of the 1,000 CNNs failed to compile. Fix: "0 differing output bytes out of 199,808 compared (11 generated graphs were rejected by <reason>)".
- **m2. Table caption.** "(arithmetic on the logs)" is cryptic. Fix: "(computed from the logged arena high-water mark, not re-measured)".
- **m3. Accuracy line in the caption.** "every runtime scores 98.20% and 83.25%" includes the float32 onnx2c build. An fp32 model matching int8 accuracy exactly on 400 images is plausible but worth one word. Fix: "every runtime, including the float32 onnx2c build, scores ...".
- **m4. Ratios do not quite reproduce from the table.** "12.76x and 13.81x" give 12.78x and 13.82x when computed from the rounded table values. Fix: say once that ratios come from unrounded medians, or quote ratios to two significant figures.
- **m5. The ESP32-S3 numbers appear only in prose.** Even a one-line second row block (or "ESP32-S3: see artifact") would make the 0.47x, 0.26x and 0.85x figures easier to check. Optional within the page budget.
- **m6. "Constant folding, BatchNorm folding, conv-bias-ReLU fusion, NHWC layout normalization and dead-code elimination are each re-run against eager fp32."** "Re-run" is vague. Fix: "each pass's output is checked against eager fp32".
- **m7. "TFLM's shipped arena"** could read as the arena size TFLM ships with by default. If it means the example's default size, say "the arena size in TFLM's example".

## 5. Questions for the workshop

1. You export .tflite with your own flatbuffer writer. With the official TFLite converter, the stored scales are already float32. Do models from the converter reproduce the mismatch, or does it only bite toolchains that hold float64 scales internally, as yours did originally?
2. Is the 2-in-10,000 class flip stable across seeds and calibration sets, and is it ever larger on deeper models such as ResNet-8?
3. Which other code generators (TinyEngine, microTVM AOT, tflmc, vendor tools) derive multipliers from float64 scales, and so silently disagree with TFLM today?
4. Where can a reader check the pre-committed four-leg claim (public commit hash and timestamp)?
5. On the ESP32-S3 you lose to ESP-NN by 2-4x, and on CIFAR-10 you lose to onnx2c float32. Is that kernel quality (no SIMD) or something in the emitted structure, and would `#ifdef` SIMD kernels keep bit-identity?
6. Why did 11 of the 1,000 fuzzed CNNs fail to compile? Is that a generator constraint or an emitter limitation?
