# Related-work map for the CODAI 2027 abstract

Built 2026-11-05. Every entry below was verified to exist by a fresh fetch on that date
(`_citation_check.md` has the URL and result per BibTeX key). Entries cited in the abstract are
marked [cited]; the rest shape the positioning and the defense brief.

## The delta, in one sentence

Unlike TFLM (an interpreter) and the code generators tflmc, TinyEngine, onnx2c and microTVM AOT
(each of which consumes a model that another framework trained and converted), we show that a
from-scratch train-to-C99 chain can be made bit-identical to TFLM on two boards and faster than
TFLM with CMSIS-NN on a Cortex-M0+, and that bit-identity depends on deriving requantization
multipliers from float32 scales, an omission that changes the predicted class of test images at
unchanged accuracy and that argmax-based acceptance tests do not catch.

That sentence is honest on current evidence: no paper found in the May 2025 to Nov 2026 window
combines train-to-C, device bit-identity with TFLM, the scale-precision measurement, and a
TFLM-plus-onnx2c comparison on RP2040 and ESP32-S3. Two things it does NOT say, because the
evidence does not support them: "first bit-exact MCU runtime" (nanoglia claims bit-exactness
with TFLite from an interpreter) and "first to notice the float32-scale rule" (the mechanism is
in a CMSIS-NN test-generator issue and a Google forum thread; the paper claims the measurement,
not the mechanism).

## Closest prior work

| # | Work | What it does | Gap this abstract fills |
|---|------|--------------|-------------------------|
| 1 | TFLite Micro, David et al., MLSys 2021 [cited] | Interpreter for `.tflite` models on MCUs; reference and vendor (CMSIS-NN, ESP-NN) kernels; the de-facto baseline. | It is the oracle, not a competitor: we match its output bit for bit on device and compare latency, flash and RAM against it with both kernel sets. |
| 2 | CMSIS-NN, Lai et al., 2018 [cited] | Arm's optimised int8 kernels for Cortex-M; used by TFLM on the RP2040. | We beat the CMSIS-NN build on an M0+ with scalar C, with the caveat that its build uses the second core for part of CIFAR-10. |
| 3 | MCUNet / TinyEngine, Lin et al., NeurIPS 2020 [cited] | NAS plus a code-generating runtime; reports interpreter overheads of up to 65% of peak memory and 22% of latency. | TinyEngine takes a converted model; it does not own training and cannot check each stage against the previous one. We quote its overhead numbers as motivation only. |
| 4 | MCUNetV2, Lin et al., NeurIPS 2021 | Patch-based inference to cut peak activation memory. | Orthogonal (scheduling inside a layer); our planner works at graph level. Not cited in the abstract for space. |
| 5 | TVM, Chen et al., OSDI 2018; microTVM AOT, Liu et al., CODAI 2022 [cited] | Compiler stack; the AOT executor emits C for bare metal. | microTVM AOT is the closest generator in spirit and appeared at this workshop; its paper reports a 1,525-parameter gesture model and no TFLM comparison or bit-exactness analysis. |
| 6 | MLonMCU / tflmc, van Kempen et al., CODAI 2023 [cited] | Benchmarking framework; tflmc removes the TFLM interpreter and keeps the kernels (15 to 30 kB ROM saved, at least 12% RAM). | The nearest "remove only the interpreter" number; we remove the interpreter and the converter and measure on hardware, not an instruction-set simulator. |
| 7 | onnx2c, Raiskila, 2020 (GitHub) [cited] | ONNX-to-C generator; the only other generator we could run on both boards. | Its QDQ graph runs as float, so its output differs between boards (soft float vs FMA); ours is identical. It is faster than our scalar C on the ESP32-S3 CIFAR-10 model, which we report. |
| 8 | Glow, Rotem et al., 2018 | Ahead-of-time graph compiler with a quantized backend. | Server and accelerator target; cited in the full paper as lineage, not in the abstract. |
| 9 | Integer-only quantization, Jacob et al., CVPR 2018; gemmlowp [cited] | The int8 scheme and the rounding-doubling-high-multiply requantization we implement. | We follow it exactly; the finding is about the precision of the scales fed into it, which the paper does not discuss. |
| 10 | LiteRT 8-bit quantization spec [cited] | Defines the scheme; explicitly disclaims cross-implementation bit-exactness. | We quantify how large the disclaimed gap is for one concrete cause. |
| 11 | AmbiqAI helia-core-tester issue 215, Sep 2026 [cited] | A CMSIS-NN test generator traced LSB errors to the precision of the effective-scale derivation; fixed by PR 219. | Same mechanism, found independently; no measurement of how often it changes logits or classes. We do not claim the mechanism. |
| 12 | NNSmith, Liu et al., ASPLOS 2023; Csmith, Yang et al., PLDI 2011 [cited] | Differential fuzzing of DL compilers and of C compilers. | Method precedent for our 1,000-model fuzz of the emitter against the simulator. |
| 13 | DORY (Burrello et al., IEEE TC 2021), Deeploy (Scherer et al., TCAD 2024) | Generators for PULP/RISC-V multi-core clusters with explicit memory tiling. | Different target class (multi-core with DMA); not run here. Cited in the full paper only. |
| 14 | MicroFlow, Carnelos et al., Internet of Things 2025 | Rust inference engine for MCUs. | Interpreter in another language; no bit-exactness claim found. Full paper only. |
| 15 | Liu, Vogginger, Mayr, arXiv 2610.36907 (CODAI 2025), read in full 2026-11-07 | TFLite-to-C generator with template backends; compile-time weight tuning and bias fusion fold rescaling into weights (truncating, not bit-exact); one RISC-V radar DSP; microTVM and microTVM+UMA baselines only. | Takes a TFLite model, no TFLM/CMSIS-NN/onnx2c comparison, no bit-exactness, no scale-precision discussion. Changes nothing in the abstract; cite in the full paper. |
| 16 | TinyGen, Ko and Heo, CC 2026, pp. 131-142, DOI 10.1145/3771775.3786278; ABSTRACT ONLY (ACM full text 403, no preprint) | Runtime-free portable code generation from a model via static tensor/operator analysis; 38.4% smaller binary than an unnamed TinyML framework. | Hardware, baselines, bit-exactness and scale handling unknown until the full text is read; nothing in the abstract pre-empts our claims. |

## Found in the last-18-months search (not yet cited; decide before the full paper)

| Work | Why it matters | Action |
|------|----------------|--------|
| nanoglia (GitHub, AlixANNERAUD, 2026) | Rust `.tflite` runtime for RP2040/ESP32-S3 claiming bit-exact output with TFLite on 219 of 222 golden cases. An interpreter, no scale-precision analysis, SIMD paths not run on hardware. | Never claim "first bit-exact". Cite and distinguish in the full paper. |
| Liu, Vogginger, Mayr, "A lightweight C code generator for heterogeneous TinyML systems", arXiv 2610.36907 (CODAI 2025) | Same genre, RISC-V radar DSP target, microTVM baseline only. | Cite in the full paper's related work; it shows the venue's interest. |
| TinyGen, Ko and Heo, CC 2026 | Runtime-free code generation, 38.4% smaller binaries. | Read in full before the full paper; no bit-exactness or device claims visible. |
| Shin, "Is INT8 portable?", arXiv 2609.16085; Chen, "Deterministic LLM inference across GPU kernels", arXiv 2609.00363 | Already in `refs.bib`; locate int8 disagreement in the requantization epilogue on other hardware. | Already cited in the full paper. |
| Chen, "The Integer Alibi", arXiv 2608.13756; Cruz Romero and Maldonado Guerra, arXiv 2607.23227 | GPU epilogue divergence; ARM int8 dispatch invariance. | Supporting evidence for the full paper. |

## Honest gaps the map exposes
- TinyGen and the Liu et al. generator have not been read in full; a sonnet pass on their PDFs is
  owed before the full paper (see GATE_STATUS.md).
- No LCTES 2026 or CODAI 2026 proceedings list was retrievable from here; a manual pass on the
  venue sites is owed before the spring submission.
