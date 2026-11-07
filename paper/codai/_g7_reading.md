# G7 reading: TinyGen (CC 2026) and Liu et al. (arXiv 2610.36907)

Date: 2026-11-07. Verdict: **abstract needs change: no**

## Access status (plain)
- Liu et al.: READ IN FULL (arXiv PDF, 5 pages, text extracted locally).
- TinyGen: FULL TEXT NOT OBTAINED. dl.acm.org (DOI page and PDF) returns HTTP 403; no arXiv, preprint, or
  author-hosted PDF exists (author page seonyheo.github.io lists it with no PDF link; web search finds none).
  Everything below on TinyGen comes from the CC 2026 program page abstract and Crossref metadata only.
  Hardware, baselines, bit-exactness and scale-precision content are UNKNOWN, not "absent". G7 stays
  partly open until someone with ACM access (university proxy) reads pp. 131-142.

## 1. Liu, Vogginger, Mayr
- Bibliographic (verified on arxiv.org/abs/2610.36907): Chen Liu, Bernhard Vogginger, Christian Mayr (TU Dresden),
  "A lightweight C Code Generator for Heterogeneous TinyML Systems", arXiv:2610.36907v1 [cs.SE], submitted
  27 Oct 2026, DOI 10.48550/arXiv.2610.36907. Comment on page: accepted by CODAI'25 (Barcelona, Jan 2025), 5 pages.
- What it does: Python tool that parses a TFLite (int8, TFLite-quantized) model into an IR and emits template-based
  C (Jinja2) per backend. Two AOT passes, "weight tuning" and "bias fusion", fold bias addition and rescaling into
  the weights so an accelerator does the work with a final shift (>> N); paper admits truncation error, says
  accuracy impact is "minimal". Ping-pong activation buffers. Operators: conv2d, dense, flatten, maxpool.
- Hardware: one RISC-V radar DSP with an ML accelerator (TU Dresden chip), RadarNet 9,704 params. No RP2040, no ESP32-S3, no Cortex-M.
- Baselines: microTVM and microTVM+UMA only. Reports 13.8% of microTVM time and 63.6% of its binary size
  (about 2.3x faster than microTVM+UMA by the abstract). TFLM, CMSIS-NN, onnx2c: no measured comparison
  (TFLM only named in the introduction as a C++ runtime).
- Bit-exactness with TFLite/TFLM: not claimed; the weight-tuning pass deliberately changes arithmetic.
- Float32 vs float64 scale derivation: not discussed. Scales are mentioned only as FP32 values to be removed at compile time.
- Training: none; model is trained and quantized elsewhere (TFLite).
- vs body.tex: no contradiction, no pre-emption. It strengthens the "starts from a converted model" sentence in
  Motivation (it also takes a TFLite file). Optional full-paper citation next to microTVM AOT.
- Short quote: "weight tuning and bias fusion".

## 2. TinyGen (abstract-level only)
- Bibliographic (verified: CC 2026 program page + Crossref record): Gaeun Ko, Seonyeong Heo (Kyung Hee University),
  "TinyGen: Portable and Compact Code Generation for Tiny Machine Learning", Proceedings of the 35th ACM SIGPLAN
  International Conference on Compiler Construction (CC '26), pp. 131-142, ACM, 2026 (Crossref issued 2026-01-28;
  talk 31 Jan 2026, Sydney), DOI 10.1145/3771775.3786278.
- What it does (abstract): code generator that emits portable high-level code from a model without external runtime
  APIs, using static analysis of tensor/operator usage; claims 38.4% smaller binary than "an existing TinyML
  framework" and fewer lines of code for TinyML apps.
- Hardware / baselines / bit-exactness / float32-vs-float64: UNKNOWN (full text unread). Abstract mentions none.
- vs body.tex: nothing in the abstract contradicts or pre-empts our claims (no bit-identity, no train-to-C
  ownership, no scale-precision claim is advertised). Cannot rule out from the body text.
- Short quote: "without depending on external runtime APIs" (program page).

## BibTeX (paste into ../refs.bib; not added by this pass)
```bibtex
@article{liu2026lightweightc,
  author        = {Liu, Chen and Vogginger, Bernhard and Mayr, Christian},
  title         = {A lightweight {C} Code Generator for Heterogeneous {TinyML} Systems},
  journal       = {arXiv preprint arXiv:2610.36907},
  year          = {2026},
  eprint        = {2610.36907},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2610.36907},
  note          = {Accepted at CODAI'25}
}

@inproceedings{ko2026tinygen,
  author    = {Ko, Gaeun and Heo, Seonyeong},
  title     = {{TinyGen}: Portable and Compact Code Generation for Tiny Machine Learning},
  booktitle = {Proceedings of the 35th ACM SIGPLAN International Conference on Compiler Construction (CC '26)},
  pages     = {131--142},
  publisher = {ACM},
  year      = {2026},
  doi       = {10.1145/3771775.3786278}
}
```
Note: the Liu venue is CODAI'25 (Jan 2025) though the arXiv posting is Oct 2026; the map previously said "CODAI 2025", consistent.

## Verdict
abstract needs change: no. No sentence in body.tex needs editing. The "none start inside the trained-model
chain" framing in Motivation still holds for Liu (TFLite input). Caveat: TinyGen conclusion rests on its abstract only.
