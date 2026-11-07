# Review (R3): Train-to-C99 Int8 Inference ... Bit-Identical to TFLM

**1. Score: 4 (weak accept).** An honestly scoped abstract whose one finding is narrow and close to folklore; nothing here is reject-level for a one-page workshop abstract.

**2. Summary.** One stdlib-only codebase trains, quantizes (per-channel Q31) and emits freestanding C99. On the device the output matches TFLM byte-for-byte (FNV-1a) on 1,000 MNIST and 400 CIFAR images. To match, multipliers had to come from float32-rounded scales; float64 changes 99.0% of multipliers and the logits of 17 of 24 graphs. The RP2040 runs 1.43x/1.20x faster than TFLM+CMSIS-NN. ESP-NN on the ESP32-S3 wins.

**3. Reasons to reject**
- (a) The paper itself says "None of its components is new", and [1] already traced these LSB errors. *Weakness.*
- (b) Narrow TFLM evidence: "two models, two boards", 1,400 images. TFLM consumes "our own flatbuffer writer", and the fuzzer compares the emitter against a simulator that shares its quantizer. Nothing is fuzzed against TFLM. *Weakness*, and the paper admits it.
- (c) The M0+ speedup over CMSIS-NN is unexplained. On the S3, even float32 onnx2c beats the int8 code ("0.85x"). *Weakness.*
- (d) "a fraction of the flash and RAM" overclaims RAM. With the arena tightened, MNIST is 24 vs "(29.4)" KB, and the tightened values are "arithmetic on the logs", not measurements. *Weakness; reword.*
- (e) "every runtime scores 98.20% and 83.25%", including float32 onnx2c. Identical float and int8 accuracy needs explaining. *Weakness.*

**4. Poster questions**
1. How many logits differ per graph? Is "32 of 10,000" typical or the worst case?
2. For "2 change class at unchanged accuracy": did one fix and one break?
3. Why did 11 of 1,000 fuzz graphs fail to compile? Will you fuzz against TFLM?
4. Can you show a per-layer latency breakdown against CMSIS-NN, with identical compiler flags?
5. What is TFLM CMSIS-NN's single-core latency?

**5. Float32-scale finding and bit-exactness scope.** The rule, "round every scale to float32, then derive the multiplier in double", is nearly reproducible. Still missing:
- the operation order of s_x*s_w/s_y
- the multiplier rounding and tie mode, and how q=2^31 and extreme shifts are handled
- whether bias scales also go through float32
- which "three architectures" were tested

The "1.3x10^-7" bound is consistent with float32 rounding. The bit-exactness claims are honestly scoped: "TFLM below checks the integer program, not the quantizer" is correct. "All fused captures" leaves unfused builds unaddressed. "committed three days before" cannot be verified under anonymity.

**6. Format.** The body and Table 1 fit on page 1, and page 2 holds only references, so it satisfies "1 page ... excluding references". It uses the ACM layout. Ref [1] repeats its URL, and ref [2]'s URL breaks across the page.
