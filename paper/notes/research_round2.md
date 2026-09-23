# Literature notes, round 2: five specific gaps

Scope: the five gaps listed in the request, for `paper/main.tex`. Checked 2026-09-23 against
arXiv/DOI/publisher/GitHub pages. Anything I could not confirm is marked UNVERIFIED and is not
recommended for citation. Does not repeat `research_runtimes.md`, `research_planner_quant.md`
or `research_methodology.md`; keys already in `refs.bib` are referenced by key. Read-only on
`main.tex`/`refs.bib`.

## Gap 1: quantified interpreter overhead (beyond EON and MicroFlow)

| Source | What it measures | Number | Verdict |
|---|---|---|---|
| MCUNet, Lin et al., NeurIPS 2020 (`lin2020mcunet`, already cited) | TF-Lite Micro interpreter cost; TinyEngine vs TFLM and CMSIS-NN on STM32F746 | Verbatim (Sec. 4 / Fig. 4): "Most frameworks rely on an interpreter to interpret the network graph at runtime, which will consume a lot of SRAM and Flash (up to 65% of peak memory) and increase latency by 22%." Fig. 4: TinyEngine "3x and 1.6x faster than TF-Lite Micro and CMSIS-NN"; abstract: memory 4.8x (v2) lower, 1.7-3.3x faster. | Verified from the arXiv HTML. The only peer-reviewed number that isolates the interpreter (22% latency, up to 65% of peak memory). Use it; it is the strongest support for the Intro sentence. Note `research_methodology.md` quoted "3.4x" from an older abstract; v2 says 4.8x. |
| MLonMCU, van Kempen et al., CODAI 2023 (`vankempen2023mlonmcu`, already cited) | TFLM vs microTVM (AOT) ROM/RAM/cycles on an RV32GC ISS; tflmc | "In terms of ROM and RAM usage, TFLM outperforms TVM for more complex models, often even by a factor of two", blamed on TVM's 8-to-16-bit legalisation; TVM faster in cycles. tflmc (TFLite Micro Compiler) "reductions in ROM usage between 15-30 kB and RAM reductions of at least 12%" at equal latency. | Verified from arXiv HTML 2306.08951. The tflmc figure is the closest thing to a measured "remove only the interpreter, keep the kernels" number besides EON; cite alongside EON. |
| tflite_micro_compiler (tflmc), C. Petig, GitHub | Dumps a configured TFLM instance into C++ that "bypasses the interpreter (directly calls into kernels)" | No numbers in README (numbers are in MLonMCU above) | Verified as a tool; cite as `@misc` only when naming tflmc. |
| microTVM AOT, Liu et al., CODAI 2022 (`liu2022microtvmaot`, already cited) | AOT-to-C on Cortex-M4F | None: the paper reports a 1525-parameter gesture model at 96.6% and no flash/RAM/latency vs graph executor or TFLM | Verified absence. Do not attach any quantitative claim to this citation. The TVM AoT RFC (tvm-rfcs 0046) argues JSON-parsing overhead qualitatively only. |
| EON blog, Jongboom, 2020-09-20 | KWS 2D-CNN on Cortex-M4F | "32% decrease of RAM usage, and 37% of ROM usage", same latency; suite on ST IoT Discovery Kit (M4F, 80 MHz) and STM32F746G-DISCO | Verified; per-model numbers are in chart images only. Optional; `hymel2022edgeimpulse` already covers the 25-55% / 35% claim. |
| Sponner, Waschneck, Kumar, "Compiler Toolchains for Deep Learning Workloads on Embedded Platforms", tinyML 2021, arXiv:2104.04576 | Survey+benchmark of TFLM/TVM/Glow-class toolchains | Abstract verified; numbers not checked | UNVERIFIED contents; do not cite for a number. |

RP2040 / ESP32-S3 specifically: no paper isolates interpreter cost on either. Espressif's
`esp-nn` README and Raspberry Pi's pico-tflmicro post (Gap 2) compare kernels, not
interpreter vs generated code. The paper's own `.text` comparison on the RP2040 is, as far
as I can find, the first interpreter-vs-generated-code flash number on a Cortex-M0+; say
"we are not aware of a published figure" rather than "the first".

## Gap 2: published latency/energy on RP2040 and ESP32-S3; ESP-NN / CMSIS-NN speedups

### RP2040 (Cortex-M0+)
| Source | Number | Verdict |
|---|---|---|
| Raspberry Pi news, A. Allan, 2024-01-31, "A big bang update for TensorFlow Lite for Microcontrollers" | TFLM person-detection benchmark on RP2040: 824 ms -> 588 ms (x1.4) from dual-core + CMSIS-NN Conv2D; clock not stated | Verified. Vendor blog, single number; the only public RP2040 CNN latency from the TFLM port itself. Cite as `@misc` for a reference point of the TFLM baseline row (person detection, 96x96 MobileNet-v1 0.25, ~250 kB int8). |
| Sudharsan et al., "TinyML Benchmark: Executing Fully Connected Neural Networks on Commodity Microcontrollers", IEEE WF-IoT 2021 | Pico (board B7) is "99-175x slower" than Teensy 4.0 on FC nets; attributes it to M0+ vs M4/M7 | Peer-reviewed; FC nets only, no CNN. Xplore doc 9595024 confirms the paper; DOI pattern inferred, mark DOI UNVERIFIED. Useful only for "the M0+ is the slow end of the commodity range". |
| Chhetri et al. 2026 (`chhetri2026rp2040`, already cited) | Two RP2040 boards agree to 0.075% | Already used in Threats. |
| MDPI Appl. Sci. 16(15):7844, 2026, KWS on Pico 2 | fetch returned 403 twice | UNVERIFIED; omit (as in round 1). |
| Mandal, "MicroBi-ConvLSTM", arXiv:2602.06523 | 72.8 ms int8 on "Raspberry Pi Pico 2" (RP2350, Cortex-M33, not RP2040); HAR, not CNN-only | Verified but wrong core; do not use for RP2040. |
| eloquentarduino FC benchmark blog (2021) with Pico | Hobbyist blog | Not citeable. |

No peer-reviewed CNN latency on the RP2040 with a stated protocol exists (confirms round 1).
CMSIS-NN speedup on M0+: none published. `lai2018cmsisnn`'s 4.6x runtime / 4.9x energy is on
Cortex-M7 (STM32F746) with DSP SIMD; the tflite-micro CMSIS-NN README quotes ">4x" on Cortex-M4.
On M0+ (no SIMD, no MLA) the community has no number, so the paper's RP2040 TFLM row will be the
first measured CMSIS-NN-on-M0+ figure; state that the 4.6x does not transfer.

### ESP32-S3 (Xtensa LX7)
| Source | Number | Verdict |
|---|---|---|
| `espnn` README (already cited as `@misc`) | Person detection int8, 240 MHz: 2300 ms -> 54 ms with ESP-NN on ESP32-S3 (42x); ESP32: 4084 -> 380 ms; per-kernel s8 on S3: conv 14.24x (10x10 input), depthwise 6.30x, elementwise add 3.78x, prelu 11.48x. Apache-2.0. | Verified from README. This is the number the ESP32-S3 TFLM baseline (which links ESP-NN) should be read against; the 42x is a vendor micro-benchmark, not peer-reviewed. |
| Malik & Ahmad, "esp32-csi-har-frontier" (GitHub manuscript, Univ. Central Punjab) | ESP32-S3+esp-nn 4.8x faster / ~70% less energy than classic ESP32; conv up to 7.8x; ESP-NN 13.6x over reference on classic ESP32; 3.5-117.8 mJ/inference | Unpublished submission package, no arXiv/DOI. UNVERIFIED; do not cite. |
| Ellis, "On-Device Vision Training ... Thumb-Sized Microcontroller", arXiv:2604.23012 | ESP32-S3 XIAO, ~1750 lines of dependency-free C++ 2-layer CNN, 6.3 fps at 64x64 | Verified; single-author preprint. Interesting as a "no-runtime C++ on S3" data point, but no int8/TFLM comparison. Optional. |
| MicroFlow (`carnelos2024microflow`, already cited) | Classic ESP32 (LX6, 240 MHz), not S3: sine 10x faster than TFLM; speech 9% faster; person detector TFLM ~6% faster; "~65% less flash" on sine | Verified from arXiv HTML v3. Only classic ESP32; say so if used. |
| Vendor/blog ESP32-S3 TFLM latencies (19 ms KWS at 240 MHz, ~200 ms 96x96 person detection) | blogs (zediot, fss.cc) | Not citeable. |

No peer-reviewed ESP32-S3 int8 CNN latency with a stated protocol was found either. Energy on
either board: nothing citable beyond the unpublished manuscript above.

## Gap 3: 2025-2026 work

### Bit-exact / deterministic integer inference across toolchains
| Source | Relevance | Verdict |
|---|---|---|
| Y. Shin, "Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators", arXiv:2609.16085, Sept 2026 | Same ONNX int8 artifact with fixed scales on 7 targets (ARM/x86 CPU, dGPU, Jetson Orin iGPU+NVDLA, Hexagon HTP, DEEPX DX-M1): "FP32 predictions are bit-identical for every pair (1000/1000), while INT8 predictions agree 1000/1000 exactly when two targets share an integer kernel and 958-965/1000 whenever they do not." | Verified (single author, preprint). Directly the paper's thesis at accelerator scale: int8 agreement is a property of sharing the integer kernel semantics. Cite in the TFLM differential-test paragraph. |
| T.-R. Chen, "Deterministic LLM Inference Across GPU Kernels: Power-of-Two INT8 Quantization Scales and the Limits of Tolerance-Based Conformance", arXiv:2609.00363, Aug 2026 | Requantising weight scales to powers of two makes CUTLASS and Triton bit-exact on 196/196 and 252/252 layers vs 8/196 and 10/252 with original scales; shows tolerance checks miss whole fault classes | Verified (single author, preprint). The scale representation is the lever for cross-kernel bit-exactness, which is exactly the float32-scale fix. Cite next to the fix. |
| P. Xie, X. Zhang, S. Chen, "RepDL: Bit-level Reproducible Deep Learning Training and Inference", arXiv:2510.09180, Oct 2025 | Floating point only (correct rounding, order invariance) | Verified. Cite only if a sentence about fp32 non-associativity (the C-vs-Python accumulation order in Sec. III-B) wants a reference. |
| N. Cankaya, "Bit-Exact AI Inference Verification Without Performance Tradeoffs", arXiv:2606.00279, 2026 (ICML 2026 TAIGR workshop best paper per abstract page) | Bit-exact recomputation of LLM inference for audit | Verified; governance framing, GPU. Optional. |

### Single-file / no-runtime C generation from Python
| Source | Verdict |
|---|---|
| tinygrad CPU backend (docs.tinygrad.org/runtime): "Runs on CPU using the clang or llvm compiler. Clang JIT (default) or LLVM IR" | Verified: tinygrad renders C and JIT-compiles with clang per kernel; it is not a whole-model single-file emitter. Existing `tinygrad` entry suffices; if the text claims tinygrad "has a C backend", phrase it as "renders per-kernel C for a clang JIT". |
| Karpathy, llama2.c (GitHub, 2023): "Inference Llama 2 in one file of pure C"; train in PyTorch, run.c ~700 lines | Verified. The closest popular precedent for "train in Python, run in one dependency-free C file"; fp32 only, no MCU. Add `@misc`. |
| Mody, picoGPT (GitHub, 2023): GPT-2 forward pass in 40 lines of NumPy | Verified. Minimalism, not codegen. Optional; `karpathy2020micrograd` already makes the point. |
| Heidorn et al., "OpTC: A Toolchain for Deployment of Neural Networks on AURIX TC3xx Microcontrollers", arXiv:2404.15833, Stuttgart Int. Symp. Automotive and Engine Technology 2024 | Verified metadata; template-based ONNX-to-C "such that no dependence on an inference library is required" (search snippet, not checked in the PDF). Optional in the AOT-generator list. |
| Ellis 2026 (above) | Dependency-free C++ CNN on ESP32-S3, training on device. Optional. |
| No 2025-2026 peer-reviewed "single-file C from Python" paper was found; onnx2c and tflmc remain the reference tools. | |

### Reproducibility / artifact standards
| Source | Content | Verdict |
|---|---|---|
| ACM Artifact Review and Badging, v1.1 (2020) | Badges: Artifacts Available; Artifacts Evaluated - Functional ("documented, consistent, complete, and exercisable and include appropriate evidence of verification and validation"); Evaluated - Reusable; Results Reproduced ("main results have been successfully obtained by a person or team other than the author"); Results Replicated | acm.org page returned 403; version and definitions confirmed via SIGSIM PADS 2026 AE page. Cite the ACM URL as `@misc`. |
| MLSys 2026 Call for Artifact Evaluations | Voluntary, post-acceptance; submit artifact abstract + paper PDF with Artifact Appendix + public repo link; appendix states "minimal hardware and software requirements, how it supports your paper, how it can be validated and what the expected result is"; badges Available/Functional/Reproducible; deadline 2026-03-08 | Verified. |
| Pineau et al., "Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)", JMLR 22(164), 2021; arXiv:2003.12206 | ML Reproducibility Checklist: for every result, the seeds, number of runs, error bars, compute, data splits, hyperparameter ranges | Verified. The standard citation for "what a reproducibility statement contains". |
| Edge AI Research Track 2026 (EDGE AI Foundation, San Diego, Mar 24-26 2026) | Only dates and an EasyChair CFP link on the public page; no artifact/code rule found | Rules UNVERIFIED; round 1's "proceedings on arXiv" for 2025 stands. |

What the appendix should contain, distilled (ACM v1.1 + MLSys AE + Pineau checklist): public
archival URL and commit SHA; hardware (board, revision, clock) and software (toolchain versions,
ESP-IDF, pico-sdk, Python) minimum; one command per table/figure (`make results`); the raw
capture files (`results/sizes/*.size`, UART logs) committed; expected values with tolerance
(bit-exact: zero mismatches; latency: median and the five per-pass medians); seeds, number of
runs and boots per number; dataset hashes. The paper already does most of this in Sec. IV; the
appendix is a list, not new work.

## Gap 4: prior report of the float64-vs-float32 scale rounding mismatch

Searched: tensorflow/tensorflow and google-ai-edge/LiteRT issues, tflite-micro, TVM, blogs
(Sahni "Making Neural Nets Work With Low Precision", dogdog.run "TFLite Quantization Details"),
arXiv. Found the neighbouring issues, not this one:

| Source | What it is | Same bug? |
|---|---|---|
| tensorflow#25087 (2019-01-22) "Two roundings in MultiplyByQuantizedMultiplier(TFLite) leads to inconsistent result with tensorflow" | Double rounding (SRDHM then RDBPOT) vs a single float multiply | No: rounding-mode, not scale precision. |
| tensorflow#104605 (2025-11-17) "Issue Replicating TF-Lite Conv2D Quantized Inference Output" | Reimplementation off by -1 on ~1% of Conv2D values while DepthwiseConv2D matches; open, unresolved; scales pasted at full double precision | Symptom identical to ours (last-bit, subset of channels, one op matches another does not) and the double-precision scales in the report are consistent with the same cause, but the thread never names it. Cite as "an open report with the same symptom". |
| LiteRT#8567 (2026-07-09) "FULLY_CONNECTED reference kernel should perform requantization using integer kernels instead of float" | FC reference path requantises with float multiply + std::round, inconsistent with MultiplyByQuantizedMultiplier and with tosa-converter's double-rounding assumption | No: kernel-side inconsistency, but shows the ecosystem still has op-level requant mismatches in 2026. |
| TFLite 8-bit quantization spec (`tflitequantspec`, already cited) | "different hardware implementations may have slight deviations from the specification that result in implementations that are not bit-exact" | Acknowledges non-bit-exactness generically. |
| Chen 2026 (arXiv:2609.00363) | Scale representation determines cross-kernel bit-exactness (power-of-two scales) | Same mechanism at the GPU/LLM scale, different fix. Cite as the closest analysis. |
| `QuantizeMultiplier` in `tensorflow/lite/kernels/internal/quantization_util.h` | Takes `double`; TFLM computes `effective_output_scale = (double)input_scale * (double)filter_scale / (double)output_scale` from the float32 scales stored in the flatbuffer | Source-level fact, not a report. This is why rounding to float32 first makes mcugrad's float64 product equal TFLM's. |

Conclusion: no paper, issue or post that I can find states that deriving requantization
multipliers from float64 calibration scales, rather than from the float32 scales a `.tflite`
stores, produces last-bit multiplier differences and last-bit logit mismatches. The paper may
say "we are not aware of a prior report of this specific cause; open issues with the same
symptom exist (tensorflow#104605) and the TFLite specification disclaims bit-exactness across
implementations", citing #104605, the spec and Chen 2026. Do not claim it is unknown to
practitioners, only unreported.

## Gap 5: seed-variance references

| Source | Verified | Use |
|---|---|---|
| Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks", MLSys 2021 (Proc. MLSys 3), arXiv:2103.03098 | dblp + proceedings.mlsys.org | Variance from seeds/data order/init is often larger than reported improvements; recommends multiple seeds and reporting spread. |
| Picard, "Torch.manual_seed(3407) is all you need", arXiv:2109.08203, 2021 | arXiv | CIFAR-10 seed scans: spread small but outliers easy to find; do not present a single seed as representative. |
| Henderson et al., "Deep Reinforcement Learning That Matters", AAAI 2018 | AAAI ojs 11694, dblp | The canonical "report seeds and CIs" citation. |
| Jordan, "On the Variance of Neural Network Training with respect to Test Sets and Distributions", ICLR 2024, arXiv:2304.01910 | arXiv (v4 "Published as a conference paper at ICLR 2024") | Test-set variance of CIFAR-10 trainings is largely binomial noise on the finite test set; relevant to the "differences inside binomial standard error" argument. |
| Summers & Dinneen, "Nondeterminism and Instability in Neural Network Optimization", ICML 2021, PMLR 139:9913-9922, arXiv:2103.04514 | PMLR | One-bit initial-weight changes give run-to-run spread comparable to seed spread; supports treating seed 1's under-convergence as instability, not a distinct optimum. |

## Reference-to-sentence table

Exact `main.tex` sentence (current on-disk version), then what to attach.

| main.tex sentence | Attach |
|---|---|
| Intro: "The interpreter costs flash, RAM and cycles: Edge Impulse's EON compiler ... reports a 25--55\% SRAM and roughly 35\% flash reduction against TFLM~\cite{hymel2022edgeimpulse}, and MicroFlow reports a smaller footprint than TFLM on the same models~\cite{carnelos2024microflow}." | Prepend: "the MCUNet authors measure the TFLM interpreter at up to 65\% of peak memory and 22\% of latency~\cite{lin2020mcunet};" and append: "and MLonMCU measures 15--30\,kB of ROM and at least 12\% of RAM saved by compiling a TFLM model with tflmc at unchanged latency~\cite{vankempen2023mlonmcu,tflmc}." |
| Results, footprint: "The flash difference is almost entirely code: ... in line with the interpreter overhead EON and MicroFlow report~\cite{hymel2022edgeimpulse,carnelos2024microflow}." | Add `lin2020mcunet` and `vankempen2023mlonmcu` to the cite; optionally "and, on this core, without a published prior figure". |
| Setup, Baseline: "so the RP2040 TFLM baseline is CMSIS-NN on a core without the DSP extension, not the pure reference path." | Append: "CMSIS-NN's reported 4.6$\times$ speed-up is on a Cortex-M7 with SIMD~\cite{lai2018cmsisnn}; no figure for the M0+ is published, and the only public RP2040 CNN latency from the TFLM port is 588\,ms for 96$\times$96 person detection on two cores~\cite{rpi2024tflm}." |
| Setup, Baseline: "which pulls in the ESP-NN assembly kernels~\cite{espnn} by default, so on that board the baseline is vendor-optimised while mcugrad remains scalar C." | Append: "Espressif reports 2300 to 54\,ms for int8 person detection on the ESP32-S3 with ESP-NN, and 6--14$\times$ on the convolution kernels alone~\cite{espnn}." |
| Results, PENDING DEVICE paragraph: "Every latency, cycle-count, on-device accuracy ... cell on both boards, for both runtimes." | Append one sentence: "No peer-reviewed int8 CNN latency with a stated protocol exists for either board; the reference points are the vendor figures above and, for the classic ESP32, MicroFlow's TFLM comparison~\cite{carnelos2024microflow}." |
| Results, differential test: "in the reading of differential compiler testing~\cite{liu2023nnsmith,liu2022tzer} that is a bug to be located" | Append: "; Shin's cross-platform study finds the same pattern at accelerator scale, int8 outputs agreeing exactly only between targets that share an integer kernel~\cite{shin2026int8portable}." |
| Results, differential test: "mcugrad derived it from float64 calibration scales, whereas TFLM re-derives it at \texttt{Prepare()} time from the float32 scales stored in the flatbuffer." | Append: "We are not aware of a prior report naming this cause; an open TensorFlow issue shows the same last-bit symptom on a re-implementation of quantized \texttt{CONV\_2D}~\cite{tf104605}, the TFLite specification disclaims bit-exactness across implementations~\cite{tflitequantspec}, and Chen shows on GPU kernels that the scale representation, not the kernel, decides cross-implementation bit-exactness~\cite{chen2026deterministic}." |
| Method, Quantization: "Every scale is rounded to float32 at the point it is computed, so the fixed-point multipliers baked into the C are the ones any consumer of a \texttt{.tflite} file ... re-derives from them" | Optional: `\cite{chen2026deterministic}` after "re-derives from them". |
| Sec. III-B: "(the C kernels accumulate in a different order, so bit-identity is defined against the Python path)" | Optional: `\cite{xie2025repdl}`. |
| Results, Training: "The spread is dominated by seed~1, which starts from a markedly higher initial loss and is still at ... i.e.\ it has not converged under the fixed five-epoch cosine schedule rather than converged to a worse optimum" | After "worse optimum": `~\cite{summers2021nondeterminism,picard2021seed}`. |
| Results, Training: "This seed-to-seed spread is an order of magnitude larger than any fp32-to-int8 or per-channel-to-per-tensor difference reported below, which is why those differences are not treated as significant." | `~\cite{bouthillier2021variance,henderson2018deeprl}`. |
| Results, Quantization: "with every difference in the table inside the binomial standard error of a \QuantTestN-image estimate" | `~\cite{jordan2024variance}`. |
| Limitations: "only \texttt{mnist\_cnn} has a measured seed spread, and no confidence intervals are reported, so differences of a few tenths of a point are not significant." | `~\cite{bouthillier2021variance,pineau2021reproducibility}`. |
| Intro: "micrograd, tinygrad and llm.c are the same argument made as code~\cite{karpathy2020micrograd,tinygrad,karpathy2024llmc}." | Add `karpathy2023llama2c` (train in PyTorch, infer in one C file is the nearest precedent to mcugrad's artifact shape). |
| Limitations or a new "Artifact" paragraph (none exists) | "The repository, captured size files and UART logs regenerate every number with one command, following the ACM badging definitions~\cite{acmbadging} and the NeurIPS reproducibility checklist~\cite{pineau2021reproducibility}." |

## Verified BibTeX (refs.bib style)

```bibtex
@misc{rpi2024tflm,
  author       = {Alasdair Allan},
  title        = {A big bang update for {TensorFlow Lite} for Microcontrollers},
  howpublished = {\url{https://www.raspberrypi.com/news/a-big-bang-update-for-tensorflow-lite-for-microcontrollers/}},
  year         = {2024},
  month        = jan,
  note         = {Raspberry Pi news, 31 Jan 2024. RP2040 person-detection benchmark 824 to 588 ms with dual-core and CMSIS-NN Conv2D}
}

@misc{tflmc,
  author       = {Christof Petig},
  title        = {tflite\_micro\_compiler: generate {C++} that calls {TFLM} kernels directly},
  howpublished = {\url{https://github.com/cpetig/tflite_micro_compiler}},
  year         = {2020},
  note         = {Accessed Sept 2026}
}

@inproceedings{sudharsan2021tinymlbench,
  author    = {Bharath Sudharsan and Simone Salerno and Duc-Duy Nguyen and Muhammad Yahya and Abdul Wahid and Piyush Yadav and John G. Breslin and Muhammad Intizar Ali},
  title     = {{TinyML} Benchmark: Executing Fully Connected Neural Networks on Commodity Microcontrollers},
  booktitle = {IEEE 7th World Forum on Internet of Things (WF-IoT)},
  year      = {2021},
  note      = {IEEE Xplore document 9595024. UNVERIFIED: DOI 10.1109/WF-IoT51360.2021.9595024 inferred from the document number; pages not confirmed}
}

@article{shin2026int8portable,
  author  = {Yuyeong Shin},
  title   = {Is {INT8} Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators},
  journal = {arXiv preprint arXiv:2609.16085},
  year    = {2026}
}

@article{chen2026deterministic,
  author  = {Teng-Ruei Chen},
  title   = {Deterministic {LLM} Inference Across {GPU} Kernels: Power-of-Two {INT8} Quantization Scales and the Limits of Tolerance-Based Conformance},
  journal = {arXiv preprint arXiv:2609.00363},
  year    = {2026}
}

@article{xie2025repdl,
  author  = {Peichen Xie and Xian Zhang and Shuo Chen},
  title   = {{RepDL}: Bit-level Reproducible Deep Learning Training and Inference},
  journal = {arXiv preprint arXiv:2510.09180},
  year    = {2025}
}

@article{cankaya2026bitexact,
  author  = {Naci Cankaya},
  title   = {Bit-Exact {AI} Inference Verification Without Performance Tradeoffs},
  journal = {arXiv preprint arXiv:2606.00279},
  year    = {2026},
  note    = {ICML 2026 TAIGR workshop, per the arXiv abstract page}
}

@article{ellis2026ondevice,
  author  = {Jeremy Ellis},
  title   = {On-Device Vision Training, Deployment, and Inference on a Thumb-Sized Microcontroller},
  journal = {arXiv preprint arXiv:2604.23012},
  year    = {2026}
}

@inproceedings{heidorn2024optc,
  author    = {Christian Heidorn and Frank Hannig and Dominik Riedelbauch and Christoph Strohmeyer and J{\"u}rgen Teich},
  title     = {{OpTC}: A Toolchain for Deployment of Neural Networks on {AURIX TC3xx} Microcontrollers},
  booktitle = {Stuttgart International Symposium on Automotive and Engine Technology},
  year      = {2024},
  note      = {arXiv:2404.15833}
}

@misc{karpathy2023llama2c,
  author       = {Andrej Karpathy},
  title        = {llama2.c: Inference {Llama 2} in one file of pure {C}},
  howpublished = {\url{https://github.com/karpathy/llama2.c}},
  year         = {2023}
}

@misc{mody2023picogpt,
  author       = {Jay Mody},
  title        = {{picoGPT}: An unnecessarily tiny implementation of {GPT-2} in {NumPy}},
  howpublished = {\url{https://github.com/jaymody/picoGPT}},
  year         = {2023}
}

@misc{tf104605,
  author       = {{TensorFlow issue \#104605}},
  title        = {Issue Replicating {TF-Lite} {Conv2D} Quantized Inference Output},
  howpublished = {\url{https://github.com/tensorflow/tensorflow/issues/104605}},
  year         = {2025},
  note         = {Opened 17 Nov 2025; open as of Sept 2026}
}

@misc{litert8567,
  author       = {{LiteRT issue \#8567}},
  title        = {{FULLY\_CONNECTED} reference kernel should perform requantization using integer kernels instead of float},
  howpublished = {\url{https://github.com/google-ai-edge/LiteRT/issues/8567}},
  year         = {2026},
  note         = {Opened 9 Jul 2026}
}

@misc{acmbadging,
  author       = {{Association for Computing Machinery}},
  title        = {Artifact Review and Badging, Version 1.1},
  howpublished = {\url{https://www.acm.org/publications/policies/artifact-review-and-badging-current}},
  year         = {2020},
  note         = {Version confirmed via SIGSIM PADS 2026 AE page; acm.org returned 403 on fetch}
}

@misc{mlsys2026ae,
  author       = {{MLSys}},
  title        = {{MLSys} 2026 Call for Artifact Evaluations},
  howpublished = {\url{https://mlsys.org/Conferences/2026/CallForAEs}},
  year         = {2026}
}

@article{pineau2021reproducibility,
  author  = {Joelle Pineau and Philippe Vincent-Lamarre and Koustuv Sinha and Vincent Larivi{\`e}re and Alina Beygelzimer and Florence d'Alch{\'e}-Buc and Emily Fox and Hugo Larochelle},
  title   = {Improving Reproducibility in Machine Learning Research (A Report from the {NeurIPS} 2019 Reproducibility Program)},
  journal = {Journal of Machine Learning Research},
  volume  = {22},
  number  = {164},
  pages   = {1--20},
  year    = {2021},
  note    = {arXiv:2003.12206}
}

@inproceedings{bouthillier2021variance,
  author    = {Xavier Bouthillier and Pierre Delaunay and Mirko Bronzi and Assya Trofimov and Brennan Nichyporuk and Justin Szeto and Nazanin Mohammadi Sepahvand and Edward Raff and Kanika Madan and Vikram Voleti and Samira Ebrahimi Kahou and Vincent Michalski and Tal Arbel and Chris Pal and Ga{\"e}l Varoquaux and Pascal Vincent},
  title     = {Accounting for Variance in Machine Learning Benchmarks},
  booktitle = {Proceedings of Machine Learning and Systems (MLSys)},
  volume    = {3},
  year      = {2021},
  note      = {arXiv:2103.03098}
}

@article{picard2021seed,
  author  = {David Picard},
  title   = {Torch.manual\_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision},
  journal = {arXiv preprint arXiv:2109.08203},
  year    = {2021}
}

@inproceedings{henderson2018deeprl,
  author    = {Peter Henderson and Riashat Islam and Philip Bachman and Joelle Pineau and Doina Precup and David Meger},
  title     = {Deep Reinforcement Learning That Matters},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {32},
  number    = {1},
  year      = {2018}
}

@inproceedings{jordan2024variance,
  author    = {Keller Jordan},
  title     = {On the Variance of Neural Network Training with respect to Test Sets and Distributions},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  note      = {arXiv:2304.01910}
}

@inproceedings{summers2021nondeterminism,
  author    = {Cecilia Summers and Michael J. Dinneen},
  title     = {Nondeterminism and Instability in Neural Network Optimization},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {139},
  pages     = {9913--9922},
  year      = {2021}
}
```

Author lists for `bouthillier2021variance` are from the MLSys proceedings page; if the paper's
bib style truncates to "et al." nothing is lost. `sudharsan2021tinymlbench` carries an
UNVERIFIED DOI; `heidorn2024optc` venue is from the arXiv comments field.

## Not found / not used
- Any measurement isolating interpreter cost on RP2040, ESP32-S3 or any Xtensa part.
- Any peer-reviewed int8 CNN latency or energy on RP2040 or ESP32-S3 with a stated protocol.
- Any CMSIS-NN speed-up on Cortex-M0+.
- Any prior report naming float64-vs-float32 scale rounding as a requantization mismatch cause.
- Edge AI Research Track 2026 artifact rules (public page has dates only).
- MDPI Appl. Sci. 16(15):7844 (403); Malik & Ahmad ESP32-S3 manuscript (unpublished).
