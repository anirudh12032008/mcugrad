# Review r3_H

**1. Score: 4 (accept).** An honest abstract with real hardware results. The speedup is measured only against an interpreter, and the models are never described.

**2. Summary.** One stdlib-only Python codebase trains, quantizes and emits C99, with a differential test between adjacent stages. Evidence offered:
- A host fuzzer finds 0/199,808 differing bytes.
- On the RP2040, output is bit-identical to TFLM and runs 1.43x/1.20x faster than TFLM+CMSIS-NN, with less flash and RAM.
- On the ESP32-S3, ESP-NN wins.
- Deriving multipliers from float64 rather than float32 scales changes the int8 logits in 17 of 24 graphs.

**3. Reasons to reject**
- **No code-generator baseline.** The paper says tools such as "tflmc ... remove the overhead of interpreters", yet compares only against TFLM. The 1.2-1.4x may be exactly that removed overhead. This is a serious weakness, but not reject-level for a 1-page abstract.
- **Models never described.** The paper says "two models" and gives no architecture or MACs. "the deployed MobileNet" never appears in Table 1. Weakness.
- **"a fraction of the flash and RAM" overstates RAM.** With TFLM's arena tightened, MNIST RAM is 24 vs 29.4 KB, which is 0.82x. The TFLM op resolver behind the flash figure (15 vs 93 KB) is not stated. Weakness.
- **Thin novelty in Sec. 3.** The paper admits a CMSIS-NN generator "traced LSB errors to the precision of the same derivation". Matching TFLM's convention is not a correctness fix. Weakness.
- **Title overclaims.** TFLM consumes a .tflite from "our own flatbuffer writer" and the same quantizer, so "Bit-Identical to TFLM" covers the kernels only. Weakness.

**4. Poster questions**
1. Table 1 says "every runtime scores 98.20% and 83.25%", including float32 onnx2c. Is onnx2c running the dequantized graph? If so, why is its flash (18/65 KB) close to your int8 flash (15/61 KB)?
2. Why does CMSIS-NN "run part of the work on the second core"? What does single-core TFLM measure?
3. Which op resolver did TFLM use, and was latency timed around Invoke() only?
4. What are the ESP32-S3 absolute latencies and clock speed?
5. Why did 11 of the 1,000 fuzzed CNNs fail to compile?

**5. Fairness.** Mostly fair: the same graph, images and harness, hashed outputs, and the ESP32-S3 loss reported openly. Unclear:
- the dual-core TFLM;
- "median over five passes" with no spread;
- an unverifiable "committed three days before" pre-registration.

The onnx2c soft-float comparison is apples-to-oranges, though it is labelled. Missing: tflmc or microTVM AOT numbers, MACs, ESP32-S3 latencies, and a TFLM comparison for residual/ResNet-8 (which the paper concedes).

**6. Format.** Compliant as I read it. The body fits on page 1 and page 2 holds only references, which the call excludes. The paper uses the ACM template and is anonymized. CCS concepts and keywords are missing, which is minor. The AI-assistance disclosure is present.
