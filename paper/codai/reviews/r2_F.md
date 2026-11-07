# R2-F review: "Train-to-C99 Int8 Inference ... Bit-Identical to TFLM"

## 1. Score: 4/5 (weak accept)
A careful, honestly scoped engineering abstract. Its finding, the float32-scale contract, is a known convention measured rather than discovered, and "independent oracle" claims too much.

## 2. Summary
A stdlib-only Python stack trains, quantizes (TFLite-style, gemmlowp Q31) and emits one C99 file. Evidence:
- The emitted C matches the authors' own simulator, including in a 1,000-graph fuzzer.
- On an RP2040 its output hashes match TFLM's (on a .tflite from the authors' own writer), and it is 1.43x/1.20x faster than TFLM+CMSIS-NN with less flash and RAM.
- Building multipliers from float64 instead of float32 scales changes 99% of multipliers and the logits of 17 of 24 graphs.

## 3. Reasons to reject
None is serious enough to reject a one-page abstract. Weaknesses:
- **"TFLM is the independent oracle below"** holds only for kernel arithmetic. TFLM consumes the authors' own quantized weights, zero points and scales, so a quantizer bug would pass on both sides.
- **"We measure what that omission costs"**: float64 is not wrong, just a different integer program. Two class flips "at unchanged accuracy" are a divergence, not a cost.
- **Coverage is inconsistent and thin.** §2 says "1,000 CIFAR-10 images", Table 1 says "400". Board identity covers 1,400 images, two models and no residual. Float32 onnx2c matching int8's "98.20% and 83.25%" exactly needs explaining.

## 4. Poster questions
1. Are bias scale (s_x·s_w,c) and zero points also derived from float32-rounded scales?
2. In what order is M_c computed in double? How do you handle a mantissa that rounds to 2^31?
3. Why did 11 fuzzed graphs fail to compile? Which edge cases does the fuzzer target (saturation, extreme zero points), and why only ~8 inputs per graph?
4. TFLM+CMSIS-NN "runs part of the work on the second core". What is the single-core number?
5. "All fused captures" match. Do the unfused ones?

## 5. Precision and evidence
**The finding is nearly reproducible.** The rule ("round every scale to float32, then derive the multiplier in double") leaves out:
- whether bias and zero point also use the rounded scales
- the operation order
- the frexp/rounding mode
- the calibration method

99.0% is expected: a ~2^-23 relative change moves a 31-bit mantissa by ~2^8 LSB. 17/24 is the informative number, but "several seeds" is vague.

**The bit-exactness evidence is honestly scoped in the abstract** ("every embedded test image") but inflated elsewhere:
- "A differential check between every pair of stages" is adjacent stages only.
- The fuzzer compares two artifacts that share the quantizer, so it cannot catch Section 3's bug class.
- Only output logits are compared, via FNV-1a. Intermediate tensors are not.
- "Committed three days before the first board capture" cannot be verified anonymously.
- Table 1 uses "TFLM's arena as shipped". The tightened numbers belong in the table.

## 6. Format compliance
The rule is "limited to 1 page ... excluding references". The body ends on page 1 and only references spill onto page 2, so it complies. It uses the ACM template, is anonymized and discloses AI use.
