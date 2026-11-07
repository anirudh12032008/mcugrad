# Citation check (2026-11-05)

Nothing was copied from notes/citations.md. Every row below was fetched fresh. Elsevier, IEEE and ACM pages were blocked (403 or empty redirect), so DOIs were checked through the Crossref API, noted as "Crossref" in the table.

## Job 1

| key | checked | result |
|---|---|---|
| david2021tflm | proceedings.mlsys.org abstract page | VERIFIED. Title, authors and MLSys 2021 match. Pages 800-811 not shown on the page. |
| gemmlowp | github.com/google/gemmlowp | VERIFIED (repo and "small self-contained low-precision GEMM library"). The cited files doc/quantization.md and fixedpoint/fixedpoint.h were not confirmed by the fetch, and 2015 was not confirmed. |
| heliacoretester215 | github.com/AmbiqAI/helia-core-tester/issues/215 | VERIFIED. Title, closed 27 Sep 2026, fixed by PR #219, opened 26 Sep. Note: the fix computes the scales in double. |
| jacob2018quantization | arxiv.org/abs/1712.05877 | VERIFIED |
| kraiskil_onnx2c | github.com/kraiskil/onnx2c | VERIFIED repo ("ONNX to C compiler"). The author name "Raiskila, Kalle" and year 2020 are not shown on the page. |
| lai2018cmsisnn | arxiv.org/abs/1801.06601 | VERIFIED |
| lin2020mcunet | arxiv.org/abs/2007.10319 | VERIFIED (NeurIPS 2020) |
| liu2022microtvmaot | arxiv.org/abs/2304.04842 | VERIFIED. Title and authors match; comments say CODAI 2022. arXiv v1 was posted Apr 2023. |
| liu2023nnsmith | Crossref 10.1145/3575693.3575707 | VERIFIED. Authors, ASPLOS vol 2 and pp. 530-543 match. |
| tflitequantspec | developers.google.com/edge/litert/.../quantization_spec | VERIFIED. The page carries no explicit title (the "LiteRT 8-bit Quantization Specification" title was inferred from its opening sentence). It says non-bit-exact implementations may be acceptable within per-op tolerance. |
| vankempen2023mlonmcu | Crossref 10.1145/3615338.3618128 | VERIFIED. Title, authors, CODAI 2023 and pp. 32-36 match. |
| yang2011csmith | Crossref 10.1145/1993498.1993532 | VERIFIED. Authors, PLDI 2011 and pp. 283-294 match. |
| lin2021mcunetv2 | arxiv.org/abs/2110.15352 | VERIFIED title and authors. The arXiv page names no venue, so "NeurIPS 34" is unconfirmed here. |
| chen2018tvm | arxiv.org/abs/1802.04799 | VERIFIED title and authors. The arXiv page gives no OSDI venue. |
| rotem2018glow | arxiv.org/abs/1805.00907 | VERIFIED (the bib's "others" is fine) |
| edgeimpulse_eon | edgeimpulse.com/blog/introducing-eon | VERIFIED. Jan Jongboom, 20 Sep 2020, headline "up to 55% less RAM and 35% less ROM". |
| tflmc | github.com/cpetig/tflite_micro_compiler | VERIFIED repo. The year 2020 is not shown. |
| burrello2021dory | Crossref 10.1109/TC.2021.3066883 | VERIFIED. IEEE TC 70(8), pp. 1253-1268. |
| scherer2024deeploy | Crossref 10.1109/TCAD.2024.3443718, arxiv.org/abs/2408.04413 | VERIFIED. TCAD 43(11), pp. 4009-4020. |
| carnelos2024microflow | arxiv.org/abs/2409.19432, plus a web search for the journal details | VERIFIED title and authors. Journal, volume and DOI (Internet of Things 30, 101498, 2025) were confirmed only through search-result text, because Elsevier was blocked and Crossref returned 429. The key says 2024 but the bib year says 2025, which is fine. |
| shin2026int8portable | arxiv.org/abs/2609.16085 | VERIFIED. Submitted 14 Sep 2026. |
| chen2026deterministic | arxiv.org/abs/2609.00363 | VERIFIED. Submitted 25 Aug 2026. |
| provost2026mixedrounding | discuss.ai.google.dev thread 138662 | VERIFIED. Author Brian_Provost, 8 Apr 2026. |
| tf104605 | github.com/tensorflow/tensorflow/issues/104605 | VERIFIED. Opened 17 Nov 2025, closed 17 Jun 2026. Caveats: it is a Feature Request, the report is about -1 differences in about 1% of values, it was closed without a fix and redirected to LiteRT, and it never mentions float32 scales. |

No NOT FOUND and no MISMATCH. Unconfirmed details: the pages for david2021tflm, the venues for lin2021mcunetv2 and chen2018tvm, the years for onnx2c and tflmc, and the specific gemmlowp doc files.

## Job 2: overlap search, May 2025 to Nov 2026

Searches run: bit-exact TFLM code generator, requantization float32 mismatch, AOT TinyML compiler, CODAI 2026, LCTES 2026, differential testing, tinyML compiler arXiv 2026. No LCTES 2026 accepted-paper list was found.

1. nanoglia (GitHub user AlixANNERAUD, 2026; real name not on page). https://github.com/AlixANNERAUD/nanoglia
   - What it does: a no_std Rust runtime for .tflite models on RP2040, ESP32-S3 and others, using CMSIS-NN and ESP-NN kernels.
   - Overlap: it claims bit-exact output with TFLite (219 of 222 golden cases) and "TFLite-exact quantization math". It is an interpreter, not a generator, and its SIMD paths have not run on hardware. This is the closest threat to the bit-exact claim.
2. Chen Liu, Vogginger, Mayr, "A lightweight C Code Generator for Heterogeneous TinyML Systems", arXiv 2610.36907, Oct 2026 (CODAI'25). https://arxiv.org/abs/2610.36907
   - What it does: template-based C generation for int8 TFLite models onto a RISC-V radar DSP, 2.3x faster than microTVM.
   - Overlap: same train-to-C genre. The baseline is microTVM only, with no TFLM, onnx2c or bit-exactness analysis, and a different hardware target.
3. Ko and Heo, "TinyGen: Portable and Compact Code Generation for Tiny Machine Learning", CC 2026. https://conf.researchr.org/details/CC-2026/calls/11/TinyGen-Portable-and-Compact-Code-Generation-for-Tiny-Machine-Learning
   - What it does: generates runtime-free high-level code from a model, with 38.4% smaller binaries than an unnamed framework.
   - Overlap: same code-generator genre. No bit-exact, quantization or device claims were visible on the page. Read the full paper before submission.
4. Shin, "Is INT8 Portable?", arXiv 2609.16085, Sep 2026. https://arxiv.org/abs/2609.16085
   - What it does: a cross-platform measurement of INT8 disagreement on embedded and automotive accelerators.
   - Overlap: it locates the disagreement in the requantization epilogue. It is a measurement study with no generator and no TFLM comparison. Your paper already cites it.
5. Chen, "Deterministic LLM Inference Across GPU Kernels", arXiv 2609.00363, 2026. https://arxiv.org/abs/2609.00363
   - What it does: finds that scale precision and double rounding are among five epilogue faults, and fixes agreement with power-of-two scales.
   - Overlap: supports your scale-precision story, but for GPU LLMs. It is already cited.
6. Chen, "The Integer Alibi", arXiv 2608.13756, Aug 2026. https://arxiv.org/abs/2608.13756
   - What it does: shows that CUTLASS and Triton INT8 kernels diverge in scale application and rounding after an exact INT32 accumulate.
   - Overlap: independent evidence for the epilogue-divergence mechanism. GPU only, and not cited yet.
7. Cruz Romero and Maldonado Guerra, "INT8 Quantization Makes ARM Edge Inference Dispatch-Invariant", arXiv 2607.23227, Jul 2026. https://arxiv.org/abs/2607.23227
   - What it does: shows INT8 outputs are bit-identical across ARM microarchitectures while FP32 varies.
   - Overlap: related determinism evidence. It does not address cross-runtime scale derivation. Not cited yet.
8. Abushahla et al., "Neural Network Quantization for Microcontrollers: A Survey", arXiv 2508.15008 (v4, 2026). https://arxiv.org/abs/2508.15008
   - What it does: a survey of quantization methods and MCU platforms.
   - Overlap: background only. I could not read its body, so I did not check whether it discusses cross-runtime bit-exactness.
9. Provost forum thread (Apr 2026) and TF issue 104605 (already cited, so not re-described here).
   - They show that TFL reference ops mix single and double rounding, and that CMSIS-NN is patched to match.
   - Overlap: supports the problem statement and is not competing work.
10. TinyEngine extension (a Nov 2025 paper that surfaced in search results). I did not retrieve it. Check it manually.

### Flags
- No paper found with the full combination: from-scratch train-to-C, bit-identical to TFLM on device, float32-derived multipliers, and a TFLM (CMSIS-NN and reference) plus onnx2c comparison on RP2040 and ESP32-S3.
- Risk to the "first bit-exact" wording: nanoglia (item 1). Soften to "a code generator" or "emitted C", or cite nanoglia and distinguish it (interpreter, Rust, no float32/float64 analysis).
- Risk to the code-generator novelty: TinyGen (item 3) and Liu et al. (item 2). Read both in full.
- The float32 versus float64 scale finding has appeared only in forum threads and issues (Provost, TF 104605, helia-core-tester 215), plus GPU epilogue papers. No MCU paper found.
- Limits: the search tool is weak on very recent venues, and no LCTES 2026 list or CODAI 2026 proceedings were retrieved. Do a manual pass on arXiv listings and the ESWEEK, CASES and LCTES sites before submission.
