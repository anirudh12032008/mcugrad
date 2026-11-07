## 1. Score: 3 (borderline)
Careful and honest, but its one finding is already known and the headline speedup is over a weak CMSIS-NN target.

## 2. Summary
One Python codebase trains, quantizes and emits freestanding C99, checking each stage against the one before. The authors claim RP2040 output bit-identical to TFLM and 1.43x/1.20x faster than TFLM+CMSIS-NN with far less flash and RAM (Table 1). On the ESP32-S3, ESP-NN wins. The highlighted finding: building multipliers from float64 scales changes 99% of them by about 1e-7 relative. That flips logits in 17/24 graphs and the class of 2 in 10,000 MobileNet images.

## 3. Reasons to reject
1. **Weak baseline behind the headline.** The M0+ has no DSP extension, so CMSIS-NN there is mostly generic C. TFLM's build "runs part of the work on the second core", but the paper never says why it is still slower. On the one board with real vendor kernels, TFLM wins by 2-4x ("0.47x and 0.26x"), and those numbers appear only as ratios.
2. **Thin novelty.** The authors write "None of its components is new". The float32 rule is the .tflite convention, and [1] already "traced LSB errors to the precision of the same derivation".
3. **Identity may hold by construction.** The paper never says who wrote the .tflite. If the authors' exporter did, with their own scales, the TFLite converter is not in the loop, and identity only shows that two kernel sets agree on one integer program.

## 4. Poster questions
1. Was the .tflite built by the TFLite converter or by your exporter? Does identity survive the official converter?
2. What runs on TFLM's second core, and why is it slower than your single core?
3. Which op resolver did TFLM use? What are flash and RAM with MicroMutableOpResolver and a right-sized arena? Numbers, please.
4. What were the clock, compiler flags, run count and spread behind each median? What are the accuracies and MACs?
5. Why did 11 of the 1,000 fuzzed CNNs fail to compile? Was the fuzzer checked against TFLM or only your simulator?

## 5. Unclear, overclaimed, missing; fairness
- "the differential oracle at every stage is [new]" overclaims. Differential testing of DL compilers is standard (the authors cite NNSmith [9] themselves).
- "microTVM AOT [8] and tflmc [11]": reference [11] is MLonMCU, not tflmc.
- "four-leg claim ... was registered" names no registry or timestamp, and the latency leg (beat TFLM's reference kernels) is a low bar.
- "17 of the graphs produce a differing int8 logit" does not say on which inputs.
- ResNet-8 appears in Section 3 but has "no TFLM comparison".
- Missing: accuracy, model size and MACs, clock, variance, an ESP32-S3 table, and an artifact link.
- Fairness: the TFLM comparison is fair on correctness but tilted on cost. The arena is "as shipped", the resolver is unstated, and CMSIS-NN on the M0+ is not a real SIMD baseline. onnx2c runs float32 in soft float against int8, so "12.76x" is a strawman. It is a float reference point, not a competitor.

## 6. Compliance
Yes. The body fits on page 1 and the references spill onto page 2, which "1 page ... excluding references" allows. The layout looks like ACM sigconf.
