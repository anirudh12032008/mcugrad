# Review r3_G — "Train-to-C99 Int8 Inference for Microcontrollers, Bit-Identical to TFLM and Faster on a Cortex-M0+"

## 1. Score: 3 (borderline)
Verdict: competent engineering whose one real finding (the float32-scale contract) earns a poster, but the headline speed claim is against an interpreter on a core where the vendor library has no SIMD path, with no int8 code-generator baseline.

## 2. Summary
A stdlib-only Python framework trains, quantizes (TFLite-style per-channel Q31) and emits one C99 file with a static arena. Evidence: emitter-vs-simulator agreement on 2,000 images and 989 fuzzed CNNs; on RP2040, output bit-identical to TFLM fed the same graph via the authors' own flatbuffer writer, 1.43x/1.20x faster than TFLM+CMSIS-NN with far less flash/RAM; on ESP32-S3, TFLM+ESP-NN is 2-4x faster. Side finding: float64 vs float32 scales change logits on 17/24 graphs.

## 3. Reasons to reject
1. **No int8 codegen baseline.** Motivation names "TinyEngine [6], microTVM AOT [7] and tflmc [9, 11]", yet the only non-TFLM row is "onnx2c (float32) 383.4 / 2480.1", a soft-float strawman. Beating an interpreter on an M0+ is table stakes. Serious weakness; not reject-level for a one-pager.
2. **Headline is the unregistered leg.** "Beating the CMSIS-NN build (Table 1) is reported, not registered"; "its CMSIS-NN build has no SIMD path on the M0+". On the S3 it flips ("0.47x and 0.26x"). Weakness; the text is honest.
3. **On the S3 their int8 loses to float32 onnx2c on CIFAR-10 ("0.85x").** The kernels are unscheduled plain loops; the M0+ win measures TFLM overhead, not compiler quality. Weakness.
4. **RAM leg rests on an estimate.** "(29.4)" and "(59.2)" are "arithmetic on the logs", not measured; margin over 24/32 KB is ~20%. Weakness.
5. **Novelty self-disclaimed**: "None of its components is new"; the float32 issue was already reported in [1]. Weakness.

## 4. Poster questions
1. Which architecture is the CIFAR-10 row of Table 1, and why does "the deployed MobileNet" appear only in Section 3?
2. Were TFLM, CMSIS-NN and onnx2c built with -O3 and the same toolchain? "runs part of the work on the second core": what part, how much?
3. Why did 11 of 1,000 fuzzed CNNs fail to compile?
4. How does a 1.3e-7 multiplier change (float32 epsilon, i.e. expected) flip a logit: shift boundary, rounding tie, accumulation? Why were 7 graphs immune?
5. Would tflmc or microTVM AOT on your own .tflite beat you on the M0+?

## 5. Unclear / overclaimed / missing
- "bit-identical to TFLM" is partly circular: TFLM consumes the authors' scales; the quantizer is never checked against the TFLite converter (acknowledged, but the abstract hides it).
- 99.0% of multipliers changing is implied by float32 rounding; report logit-flip rate per graph, not one MobileNet number.
- No latency variance over "five passes"; no MACs/params, so flash and latency cannot be normalized.
- "lower latency than TFLM's reference kernels" is a low pre-registered bar; say so.

## 6. Format compliance
Call: "limited to 1 page (extended abstract format), excluding references." Body ends on page 1; page 2 is references only. Compliant as I read it (ACM template, anonymized).
