# Review r2_D

## 1. Score: 3 (borderline)
Honest, well-measured engineering abstract whose headline comes from the one board/kernel pairing where it wins; acceptable as a poster if the title and Table 1 stop overselling.

## 2. Summary
One Python codebase trains an int8 CNN, quantizes it TFLite-style and emits one C99 file; each stage is differentially tested against the previous one. Evidence: on RP2040 the emitted code hashes identically to TFLM on all embedded test images and runs 1.43x/1.20x faster than TFLM+CMSIS-NN with far less flash/RAM (Table 1); a preregistered four-leg claim (latency vs TFLM *reference* kernels, RAM, flash, identical output) holds on 16 verdicts over two boards; deriving requantization multipliers from float64 instead of float32 scales changes logits on 17/24 graphs and 2 classes in 10,000 images.

## 3. Top reasons to reject
1. **"Faster" is cherry-picked.** The title says "Faster on a Cortex-M0+", yet Section 4 admits the CMSIS-NN build "has no SIMD path on the M0+", and the only registered latency leg is against reference kernels. On ESP32-S3 "TFLM with ESP-NN takes 0.47x and 0.26x our compiler's latency" and float32 onnx2c wins on CIFAR-10. Scalar straight-line code beating an interpreter with scalar kernels is the known TinyEngine/tflmc result; neither is measured.
2. **Table 1 RAM is against an unsized arena.** "TFLM's arena as shipped" (67/111 KB) is what is printed; the fair comparison exists only as "arithmetic on the logs" in prose.
3. **Thin novelty.** "None of its components is new", and the Section 3 root cause was already traced by [1]; what remains is a measurement whose effect is "2 change class at unchanged accuracy".

## 4. Questions for the poster
1. CMSIS-NN "runs part of the work on the second core": is 42.8 ms wall-clock with two cores busy? What is single-core TFLM+CMSIS-NN latency?
2. Why 400 CIFAR-10 images on device vs 1,000 on host, and is ESP32-S3 bit-identity over the same 400?
3. onnx2c is float32 yet "every runtime scores 98.20% and 83.25%": same trained weights, and literally the same argmax on every image as int8?
4. 11 of 1,000 fuzzed CNNs did not compile: why? The fuzz oracle "shares the quantizer with the emitter"; has any fuzz case been checked against TFLM?
5. TFLM commit, CMSIS-NN/ESP-NN and compiler versions, absolute ESP32-S3 latencies: where?

## 5. Unclear / overclaimed / missing
- Abstract: "1.43x ... faster on one core than TFLM with CMSIS-NN" hides that CMSIS-NN is scalar on M0+ and possibly dual-core.
- No ESP32-S3 table; the losing board gets only ratios.
- "0 differing bytes in 199,808" is self-consistency against a shared quantizer, not independent verification; say so where the number appears.
- No float32 accuracy of the trained model, so quantization loss is unknown; no training recipe or seed count.
- No TinyEngine/microTVM AOT numbers despite citing both; onnx2c in soft float is a strawman.
- "peak-liveness lower bound on every graph here" is unverifiable from the page.

## 6. Format compliance
Call: "Submissions are limited to 1 page (extended abstract format), excluding references." PDF is 2 pages on the ACM acmart template; body text and Table 1 fit on page 1, page 2 holds references only. Compliant as I read the rule. Anonymized (not required by the call as fetched).
