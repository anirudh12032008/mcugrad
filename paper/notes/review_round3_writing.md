# Round-3 writing review: clarity, structure, reader economy

Tree `eb496ff` (2026-10-21). Persona: senior editor for systems/ML venues. Scope: writing only
(abstracts, title, structure, page budget, prose, captions, table/figure design, front matter); no
benchmark was run and no paper file was edited. `Lnnn` = line in `paper/main.tex` (conference),
`J-Lnnn` = line in `paper/journal/main.tex`. Page numbers are read from `paper/build/main.pdf`
(10 pp) and `paper/journal/build/main.pdf` (22 pp) with `pdftotext -layout` and page renders.
Every macro proposed below was checked against `paper/tables/numbers.tex` (list in Appendix A).

Extends `review_round2.md` (N3 abstract, N4 title, N6 two flash tables, N10). Not re-reported:
the broken `\ref` at L434-435, the false "counts re-run" sentence (L494, J-L1541), "every
checkpoint we trained" (L101, J-L125, J-L139), and the other round-2 items (N2 stale libgcc text,
N5 float64-producer generalization, N7, N8, N9). Replacement text below avoids all of them.

---

## 0. The ten changes that matter most

1. **Two sentences are now false because the boards arrived**: L471 "With no board available for
   this paper" (same at J-L1483) and L566-568 "scalar C is unlikely to match ESP-NN" (it was
   measured: it does not). Both are in the conference paper, which otherwise reports the boards.
2. **The TFLM arena story is inconsistent across three places.** L278-280 (and the registered
   definition in `docs/SPEC.md` §2) say TFLM's arena is right-sized on the device before the
   comparison; L431 calls the 65 KB static RAM "TFLM's over-provisioned arena"; Sec. V-F's peak
   RAM (`\DevPeakRamRpTflmMnistCnn`=67 KB) is built on that same static figure
   (`results/device.csv`: `static_ram_bytes`=66,536 with `arena_bytes`=9,588 for RP2040 TFLM
   `mnist_cnn`). The abstract meanwhile compares against 28 KB "with a host-measured right-sized
   arena". Say which TFLM arena the timed and the sized images used; Section 5.1, C-1.
3. **Abstracts**: rewritten to lead with the device result, 197 and 247 words, 8 macros each,
   every load-bearing disclaimer kept (Section 1).
4. **Title**: drop "the Scale-Precision Rule"; recommended:
   *mcugrad: Train-to-C99 Int8 Inference on Microcontrollers, Bit-Identical to TFLM and Faster
   on a Cortex-M0+* (Section 2).
5. **Page budget**: the "10 pages" are 6.7 pp of body + 2.35 pp of references (80 entries) + a
   6-line overflow onto p.10. The body already fits "≤ 8 pp + refs". The cut list (Section 3.4)
   takes the body to ≈5.4 pp and the whole IEEEtran PDF to 8 pp, losing no claim or disclaimer.
6. **Drop `tab:device`** (conference) and **merge `tab:device`+`tab:devmem`, drop `fig:memory`
   and `fig:planner`** (journal). `tab:device`'s caption contradicts its own TFLM Arena column, and
   L419 "All images in Table III link" contradicts its own "---" row.
7. **Planner ablation is graph-level, not "from emitted binaries"** (L110, L454, J-L153, J-L1448
   say binaries; J-L1457 and `ablations.tex`, whose Planner column is "on" in every row, say
   otherwise).
8. **Move the registered claim out of the Introduction** into the protocol subsection, cite the
   commit that registered it (`34bd0a7`, 2026-10-10; the tag `fin-m2` cited at L262 and J-L1090
   does not exist in this clone, whose tags are `fin-m1`, `m1`-`m9`), and show the 16 verdicts as a
   4×4 table instead of the macro list at L529-544.
9. **Journal**: results are reported twice (System Design oracle paragraphs and Results
   subsections); the on-device section belongs in a new "Results II: Deployment" section, before
   emulation, which becomes a cross-check (Section 4).
10. **One vocabulary**: bit-exact / bit-identical / embedded test set / TFLM-vendor vs TFLM-ref /
    `resnet8` / KB = 1,024 B / American spelling (style sheet, Section 5.0).

---

## 1. Abstracts

### 1.1 Diagnosis

| | Conference L36-63 | Journal J-L46-74 |
|---|---|---|
| Words (rendered, `pdftotext`) | ≈282 | ≈325 |
| Numeric macros | 21 | 15 |
| Runtimes / boards / ISAs named | TFLM-CMSIS, TFLM-ref, TFLM-ESP-NN, onnx2c / Pico, RP2040, ESP32-S3 | TFLM, onnx2c / RP2040 / ARMv6-M, Xtensa |
| First sentence with a number | sentence 4 ("We show that ...") | sentence 4 |
| Renders wrongly today | none | "accuracy legs (0 verdicts) await a board" (`\DevClaimLegsPending`=0) |

Both open with two sentences of system description before any result, then stack four results
of different kinds (scale precision, TFLM agreement, footprint, latency) at equal weight. The
conference abstract's RAM comparison (static RAM against TFLM "with a host-measured right-sized
arena") is not the metric its claim sentence rests on (peak RAM, measured on the board), and the
paper does not say which TFLM arena the timed images carried (C-1). "Raspberry Pi Pico" (L55)
and "RP2040" (L50) name the same board two ways inside the abstract.

### 1.2 Conference abstract (197 words, 8 numeric macros; replaces L36-64)

Leads with the measured device result; the scale-precision finding is presented as a measured
effect of a previously reported mechanism; the three load-bearing disclaimers are kept (ESP-NN
faster; onnx2c's float build faster on CIFAR-10 on the LX7; residual `add`/ResNet-8 outside the
TFLM check).

```latex
\begin{abstract}
On an RP2040 (Cortex-M0+), int8 CNNs compiled to C99 by mcugrad run
\DevLatRatioRpTflmMnistCnn$\times$ (MNIST) and \DevLatRatioRpTflmCifarMobilenet$\times$
(CIFAR-10) faster than TensorFlow Lite Micro (TFLM) with CMSIS-NN kernels, need
\LinkmapRpMcugradMnistCnnModelRuntimeKb\,KB of model-plus-runtime flash for MNIST against
TFLM's \LinkmapRpTflmMnistCnnModelRuntimeKb\,KB, and produce outputs bit-identical to TFLM's
on every embedded test image. mcugrad trains, quantizes and emits one static-arena C99 file
from a single dependency-free codebase that tests each stage against the previous one. A
falsifiable claim registered before any board run (lower latency than TFLM's reference
kernels; lower peak RAM and flash than TFLM with either kernel set; identical output) holds in
all \DevClaimLegsHolds\ leg verdicts on the RP2040 and an ESP32-S3. On the ESP32-S3, TFLM
with Espressif's SIMD ESP-NN kernels beats mcugrad's scalar C, as does onnx2c's float32
build on CIFAR-10. Bit-identity required deriving requantization multipliers from float32,
not float64, scales. This mechanism was reported earlier for a CMSIS-NN test generator; we
measure its effect. With float64 scales, a CIFAR-10 MobileNet changes the int8 logits of
\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff\ of \ScaleRndCifarOneZeroSgdSZeroNImages\ test
images and the class of \ScaleRndCifarOneZeroSgdSZeroArgmaxFlips\ at unchanged accuracy,
which argmax-based acceptance tests miss. Residual addition and the ResNet-8 model are not yet
covered by the TFLM comparison.
\end{abstract}
```

Six-macro variant (if the flash pair is wanted out): delete ", need
`\LinkmapRpMcugradMnistCnnModelRuntimeKb`\,KB ... `\LinkmapRpTflmMnistCnnModelRuntimeKb`\,KB," (the
claim sentence still carries flash qualitatively; 185 words).

### 1.3 Journal abstract (247 words, 8 numeric macros; replaces J-L46-75)

```latex
\begin{abstract}
On an RP2040 (Cortex-M0+), int8 CNNs compiled to C99 by mcugrad run
\DevLatRatioRpTflmMnistCnn$\times$ (MNIST) and \DevLatRatioRpTflmCifarMobilenet$\times$
(CIFAR-10) faster than TensorFlow Lite Micro (TFLM) with CMSIS-NN kernels, need
\LinkmapRpMcugradMnistCnnModelRuntimeKb\,KB of model-plus-runtime flash for MNIST against
TFLM's \LinkmapRpTflmMnistCnnModelRuntimeKb\,KB, and produce outputs bit-identical to TFLM's
on every embedded test image. mcugrad replaces the usual framework--converter--interpreter
chain with one dependency-free codebase that trains, quantizes and emits a single static-arena
C99 file, testing each stage against the previous one: gradients against finite differences,
graph passes against eager execution, and the C against a bit-exact integer simulator and
against TFLM. A falsifiable four-leg claim (latency, peak RAM, flash, output identity),
registered before any board run, holds in all \DevClaimLegsHolds\ leg verdicts on the RP2040
and an ESP32-S3. Its latency leg is set against TFLM's portable kernels, isolating interpreter
overhead from vendor SIMD: on the ESP32-S3, TFLM with Espressif's ESP-NN kernels beats
mcugrad's scalar C, as does onnx2c's float32 build on CIFAR-10. Matching TFLM bit for bit
required deriving requantization multipliers from float32 rather than float64 scales. The
mechanism was reported shortly before this work for a CMSIS-NN test generator; we
characterize it over trained checkpoints and untrained controls of three architectures. On a
CIFAR-10 MobileNet, float64 scales change the int8 logits of
\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff\ of \ScaleRndCifarOneZeroSgdSZeroNImages\ test
images and the predicted class of \ScaleRndCifarOneZeroSgdSZeroArgmaxFlips\ at unchanged
accuracy, so a port accepted on argmax or accuracy can still diverge. Residual addition and
the ResNet-8 model are not yet covered by the TFLM comparison.
\end{abstract}
```

### 1.4 Checks

| Macro | Value in `numbers.tex` | Statement it supports |
|---|---|---|
| `\DevLatRatioRpTflmMnistCnn` | 1.43 | TFLM-CMSIS / mcugrad latency, MNIST |
| `\DevLatRatioRpTflmCifarMobilenet` | 1.20 | same, CIFAR-10 |
| `\LinkmapRpMcugradMnistCnnModelRuntimeKb` | 15 | mcugrad M+R flash |
| `\LinkmapRpTflmMnistCnnModelRuntimeKb` | 93 | TFLM-CMSIS M+R flash |
| `\DevClaimLegsHolds` | 16 | leg verdicts that hold |
| `\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff` | 32 | images with a differing logit |
| `\ScaleRndCifarOneZeroSgdSZeroNImages` | 10,000 | images evaluated |
| `\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips` | 2 | class flips |

Facts behind the qualitative clauses: ESP-NN beats mcugrad (`\DevLatRatioEspTflmMnistCnn`=0.47,
`\DevLatRatioEspTflmCifarMobilenet`=0.26); onnx2c beats it on CIFAR-10 on the ESP32-S3 only
(`\DevLatRatioEspOnnxTwocCifarMobilenet`=0.85, MNIST 1.13); "unchanged accuracy" is the +0.00
Δacc of row `cifar10-sgd-s0` in `tables/scale_rounding.tex`; "bit-identical on every embedded test
image" is the equal output hash of every mcugrad and TFLM capture (L527-529,
`\DevTflmOptOutputDiffers*`=no).

Both abstracts write the two ratios as "X (MNIST) and Y (CIFAR-10)" rather than a range, so they
stay correct if a regeneration reorders them (round 2 caught "3.64--3.05"). If a range is
preferred, have `bench/make_tables.py` emit `\DevLatRatioRpTflmMin`/`\DevLatRatioRpTflmMax`
(append-only).

What left the abstract and where it now lives: static RAM 23/28/95 KB → Sec. V-D; latency in ms →
Table VI; reference-kernel ratios (3.94/3.28, 10.07/8.61) → Sec. V-F and Fig. 2;
`\ScaleRndTrainedMultsDiffPct`% of multipliers and the TFLM-check n (1,000/400) → Sec. V-A;
"on the host and under QEMU" → Secs. V-A/V-E. Nothing load-bearing is lost: the claim sentence
covers RAM and flash, and the n is one section away.

---

## 2. Title

Current (L28-29, J-L36-37), 17 words: *mcugrad: A Verifiable Train-to-C99 Pipeline for Int8 CNNs
on Microcontrollers, and the Scale-Precision Rule for Cross-Runtime Bit-Exactness*. Three
problems: "the ... Rule" asserts a contribution the introduction disowns (L95-96 "We do not claim
the rule as new"); "Verifiable" suggests formal verification where the paper does differential
testing; and the measured device result, now the strongest fact in the paper, is absent.

Options (each honest about both the characterization and the device result):

| # | Title | Words | Leads with | Comment |
|---|---|---|---|---|
| T1 | mcugrad: Train-to-C99 Int8 Inference on Microcontrollers, Bit-Identical to TFLM and Faster on a Cortex-M0+ | 14 | measured result | Both device facts, each scoped ("on a Cortex-M0+" keeps ESP-NN's win honest); the characterization is the *why* of "bit-identical" and is named in the abstract. |
| T2 | How Often Do Float64 Scales Break Int8 Bit-Exactness? A Train-to-C99 Compiler Measured Against TFLM on Microcontrollers | 16 | characterization | Frames the scale study as a measurement question; speed is absent. Best if the venue is the short/LBR track built around the scale finding. |
| T3 | Matching TFLM Bit for Bit on Microcontrollers: Requantization-Scale Precision, Measured End to End in a Train-to-C99 Compiler | 17 | agreement | Descriptive, covers both; flat, and "end to end" is vague. |

**Recommendation: T1**, for both versions (one title across conference and journal simplifies
the prior-version disclosure).

```latex
\title{mcugrad: Train-to-C99 Int8 Inference on Microcontrollers,\\
Bit-Identical to TFLM and Faster on a Cortex-M0+}
\hypersetup{pdftitle={mcugrad: Train-to-C99 Int8 Inference on Microcontrollers,
Bit-Identical to TFLM and Faster on a Cortex-M0+}}
```

Running head (journal, IEEEtran): `\markboth{Preprint, October 2026}{Sahu: Bit-identical int8
inference on microcontrollers}` (Section 7.3).

---

## 3. Conference structure and page budget

### 3.1 Where the ten pages go

| Page | Content (from the PDF) |
|---|---|
| 1 | Title block, abstract (left), Introduction (right) |
| 2 | Claim paragraph (left top), Related Work, start of Sec. III |
| 3 | **Fig. 1** (pipeline, full width, top); rest of Sec. III; Sec. IV Setup and IV-A protocol |
| 4 | **Table I** (scale), **Table II** (quant) at top; V-A, V-B, start of V-C |
| 5 | **Tables III, IV, V** (device, linkmap, ablations): about 60% of the page is tables; V-C end, V-D |
| 6 | V-E emulation, **Table VI** (latency, 24 rows), V-F, start of Limitations |
| 7 | **Fig. 2** (speedup, full width, top); Limitations, Artifact, Conclusion, Acknowledgment; references start 40% down the right column |
| 8-9 | References |
| 10 | Six lines of references ([79], [80]) |

Body ≈ 6.7 pp, references ≈ 2.35 pp (80 entries). The limit as stated ("≤ 8 pp + refs") is
already met in IEEEtran; the MLSys style (`mlsys2025style`, ICML-derived two-column) holds
roughly the same text per page (±10%), so the body would be ≈6.7-7.4 pp there. Removing six
body lines or two references makes the IEEEtran PDF nine pages. The budget problem is therefore
reader economy, not the limit: 1.5 pp of floats, of which two full-width figures and six tables,
and roughly 0.7 pp of text that repeats something or that the device data have superseded.

### 3.2 Figure and table placement

- **Fig. 1 (pipeline)** is cited once, at L187 (start of Sec. III, p.2 right column), and lands
  at the top of p.3. A reader needs it in the Introduction, where the single codebase and the
  per-stage oracles are introduced (L86-89). Cite it there and move the `figure*` environment into
  the Introduction, so it floats to the top of p.2 beside the contributions. Two content fixes
  (Section 6.6): the planner box precedes quantization although the planner runs inside the
  emitter on the int8 graph (`mcugrad/codegen/emit.py`: `emit(graph_int8, plan_strategy=...)`),
  and the planner's check box states a result ("LOAD lower bound reached") instead of the gate
  (valid plan; peak against LOAD).
- **Fig. 2 (speedup)** is cited once, at L512 (V-F, p.6), and lands at the top of p.7, after the
  Limitations heading. As a single-column figure with `[t]` in V-F it lands on p.6. Cite it also
  from the new Introduction paragraph and the Conclusion.
- **Tables I-VI** are cited in numerical order and each lands on the page of its first
  citation. Table VI (`tab:latency`) is cited (L512) before its environment (L545-550), which is
  harmless. Nothing is out of order; the problem is density (p.5) and redundancy, not placement.
- `\label{sec:claimstmt}` (L114) is never referenced, so Sec. V-F never points back to the
  statement it adjudicates; the restructure below gives the claim its own subsection label.

### 3.3 Redundancy inventory (conference)

| Topic | Copies | Keep | Cut or replace |
|---|---|---|---|
| Flash | `tab:device` (net of test set, L403-411), `tab:linkmap` (L412-418), V-F macro list (L531-541), abstract | `tab:linkmap` M+R | `tab:device`; the 12-macro sentence L531-541 |
| Static/peak RAM | `tab:device` RAM column, L431-434 (static), L525-527 (peak), abstract (static, right-sized TFLM) | peak RAM in the device table (the claim's metric) + one static sentence in V-D | `tab:device` |
| Fusion ablation | `tab:ablations` (L453-458), `tab:linkmap` `_nofuse` rows, L465-468, L496-497 (emulated), L524-525 (latency) | text + `_nofuse` rows + latency sentence | `tab:ablations` (its Planner column is "on" in all 12 rows) |
| Vendor kernels "reported, not claimed" | L124, L501-502, L566-567 | protocol (new IV-A) | L501-502, L566-567 |
| ESP-NN beats mcugrad | abstract, L519-523, L553-555, L566-568 (a prediction, now measured) | abstract, V-F, one Limitations clause | L567-568 prediction and its 43× citation |
| "Instruction counts, not latency" | L498 only (the abstract copy N3 flagged is gone) | one clause in the new V-E | the rest of L498-502 |
| Claim statement | intro L114-125 (full text + verdict), V-F L529-544 (legs, verdict) | full text in IV-A; verdicts in a 4×4 table in V-F | intro paragraph; L124-125 verdict sentence; L529-544 macro list |
| Timer/cycles, input copy, stack painting | protocol L262-272 and Limitations L558-566 | definitions in the protocol, consequences in Limitations | the restated mechanisms in L558-566 |
| ResNet-8 | Setup L234-237, V-B L368-371 ("what it is not"), V-A L356, L462, Limitations L581 | one Setup sentence stating its role (untrained control only) + the V-A scope clause | L368-371 reduced to one clause |
| Code-generator list | intro L77-81 and Related Work L132-141 | Related Work | intro list |
| PTQ remedies and the ImageNet MobileNet collapse | RW L157-163, V-C L388-390, Limitations L574-576 | V-C (where it is used) and Limitations | RW sentence and 4 citations there |
| Scale-study scope | V-A L356-357 and Limitations L581 | V-A | Limitations copy |
| Repository paths | L247, L257-260, L315, L319, L399, L444, L472, L571, captions L509, L547 | Artifact paragraph | all inline paths |
| TFLM build matrix | Baselines L291-299 and Fig. 2 legend, Table VI rows | Baselines | none (but one name per build; Section 5.0) |

### 3.4 Target and ordered cuts

Section letters in this table refer to the current PDF (V-E emulation, V-F device).

**Target:** body ≤ 5.5 pp in IEEEtran (≈5.5-6.0 pp in the MLSys template) and the whole IEEEtran
PDF, references included, at 8 pp. That satisfies "≤ 8 pp + refs" with ≥2 pp to spare in either
template, and an 8-page-total preprint without touching the bibliography. Estimates use 111
column-lines per page (10 pt on 12 pt in 9.25 in); ±25% per line item.

| # | Change (ready text in 3.5) | Source lines | Saves (col-lines) | Body after (pp) | Where every claim/disclaimer survives |
|---|---|---|---|---|---|
| 0 | (start) | | | 6.67 | |
| 1 | V-E becomes a 10-line cross-check; counting method and absolute counts go to an appendix (MLSys appendix is unlimited) | L470-502 | 27 | 6.43 | bit-identity on both ISAs and "counts are not latency" stay in V-E; history sentences L490-495 deleted |
| 2 | Drop `tab:device`; peak RAM moves into the device table | L403-411, L419, L429-431 | 25 | 6.21 | static RAM stays in V-D text; arena stays in V-D text |
| 3 | Rebuild `tab:latency`: claimed boards only, board blocks, models as column pairs (8 rows instead of 24), ESP32 (LX6) block to the appendix (generated) | L545-550 | 11 | 6.11 | ESP32 numbers stay in the appendix table, flagged "outside the claim" |
| 4 | Fig. 2: two panels (RP2040, ESP32-S3), single column; ESP32 panel to the appendix | L505-511 | 19 | 5.94 | all claimed ratios stay; ESP-NN loss visible in the ESP32-S3 panel |
| 5 | Drop `tab:ablations`; fusion numbers in text, flash from `tab:linkmap` `_nofuse` rows | L453-468 | 14 | 5.81 | planner and fusion ablations stay in text, now labelled graph-level / emitted |
| 6 | V-F: macro sentences L529-544 → 4×4 verdict table + two sentences | L512-544 | 4 | 5.78 | every leg verdict, now visible per cell |
| 7 | Abstract (Section 1.2) | L36-64 | 9 | 5.70 | Section 1.4 |
| 8 | Limitations rewrite (dedupe with protocol; drop the stale ESP-NN prediction and the stale half of the re-capture note) | L552-591 | 13 | 5.59 | every disclaimer listed in 3.5(j) |
| 9 | Related Work quantization paragraph; intro generator list | L71-84, L154-170 | 10 | 5.50 | helia prior report and portability work kept |
| 10 | ResNet-8 role stated once | L234-237, L368-371 | 4 | 5.47 | "not quantized", "no MLPerf Tiny claim" kept |
| 11 | Repository paths out of text and captions | see 3.3 | 5 | 5.42 | Artifact paragraph lists them |
| 12 | Captions of Tables I and IV shortened (small caps are expensive) | L305-309, L413-415 | 4 | 5.39 | Section 6.2 |
| 13 | Claim moved from the Introduction to IV-A (costs lines: list format) | L114-125 → IV-A | −4 | 5.42 | full claim text kept |

Total PDF (IEEEtran, references unchanged ≈2.35 pp): after cut 1 → 9 pp; after cut 8 → 8 pp;
after cut 13 → 7.8 pp, i.e. 8 pp. Cuts 1-4 (the emulation section and the three heaviest floats)
give most of the gain and suffice for MLSys; go through 13 for an 8-page-total format or a short
track. Optional, only if a venue counts references:
the bibliography has 80 entries for a 5-7-page body; trimming the 15-20 that support only
background clauses (both Kierstead bounds, the three exact-placement solvers beyond one, the two
surveys, TinyIREE/Glow, Tzer/DeepDiffer beyond NNSmith, PULP-NN/CMix-NN, on-device training)
saves ≈0.5 pp.

### 3.5 Ready-to-paste text (conference)

**(a) Introduction, paragraph 1 (replaces L71-84).** Drops the generator list duplicated in
Related Work and the typed literature percentages other than MCUNet's (and with them the stray
`kB`):

```latex
\section{Introduction}
Microcontroller inference is dominated by interpreter runtimes such as TensorFlow Lite Micro
(TFLM)~\cite{david2021tflm}. The MCUNet authors attribute up to 65\% of peak memory and 22\% of
latency to the TFLM interpreter~\cite{lin2020mcunet}, and the compilers that replace it report
SRAM, flash or ROM savings~\cite{hymel2022edgeimpulse,vankempen2023mlonmcu,tflmc,carnelos2024microflow}.
Per-model code generation with a static memory plan is therefore established
(Sec.~\ref{sec:related}), but every such generator consumes a model from an external framework
and converter, so the chain from gradient to C spans several codebases. Flashlight's authors
argue that such complexity keeps framework internals out of reach of systems
researchers~\cite{kahn2022flashlight}; micrograd, tinygrad and llm.c make the same case in
code~\cite{karpathy2020micrograd,tinygrad,karpathy2024llmc}.
```

and at L127: `\section{Related Work}\label{sec:related}`.

**(b) Introduction, paragraph 2 (L86-89; L89-97 unchanged) and a new results paragraph after it.**

```latex
mcugrad puts the whole chain, training included, in one stdlib-only Python package with a
small C kernel library, so that each stage can be tested against the one before it
(Fig.~\ref{fig:pipeline}). None of its components is new. What the single codebase buys is a
differential oracle for every stage, and one of those oracles produced the finding of
Sec.~\ref{sec:scale}.
```

```latex
On the boards, the generated C is bit-identical to TFLM and, on an RP2040, faster than TFLM even
with CMSIS-NN kernels; on an ESP32-S3, TFLM with Espressif's SIMD ESP-NN kernels is faster
(Fig.~\ref{fig:speedup}). A falsifiable four-leg claim, committed before the first board
capture, holds in all \DevClaimLegsHolds\ leg verdicts (Sec.~\ref{sec:claim}).
```

**(c) Contributions (replaces L99-125; the claim paragraph moves to IV-A).**

```latex
Contributions:
\begin{itemize}
  \item mcugrad, a train-to-C99 pipeline in one dependency-free codebase whose stages are each
        tested against the previous one, from finite-difference gradients to the generated C
        against TFLM (Fig.~\ref{fig:pipeline}, Sec.~\ref{sec:method}).
  \item A measurement, over the trained checkpoints of Table~\ref{tab:scale} and
        \ScaleRndRandinitModels\ untrained controls, of how often float64-derived
        requantization multipliers differ from the float32-derived ones TFLM computes, and how
        often that changes an int8 activation, a logit or a predicted class
        (Sec.~\ref{sec:scale}).
  \item An on-device comparison with TFLM (vendor and reference kernels) and the onnx2c code
        generator on an RP2040 and an ESP32-S3: latency, peak RAM, linker-map flash and output
        identity, a fusion ablation from emitted binaries and a graph-level planner ablation
        (Secs.~\ref{sec:footprint} and~\ref{sec:claim}).
  \item A falsifiable device claim registered with its refutation rule and protocol before the
        first capture (Sec.~\ref{sec:protocol}).
\end{itemize}
```

**(d) New first part of Sec. IV-A (replaces L256-260; the claim text comes from L114-124).**
`docs/SPEC.md` §2 is the registered text; the paper paraphrases it, so say so. The tag `fin-m2`
(L262) is not in this clone; cite the commit instead (or create and push the tag at the commit
that froze the contract, before the first capture).

```latex
\subsection{Registered claim and device protocol}\label{sec:protocol}
The claim, its refutation rule and its metric definitions were committed on 2026-10-10
(\texttt{docs/SPEC.md}, commit \texttt{34bd0a7}), before the first committed board capture on
2026-10-13; we paraphrase it. On an RP2040 (Cortex-M0+, 125\,MHz) and an ESP32-S3 (Xtensa LX7,
240\,MHz), running the same int8 \texttt{mnist\_cnn} and \texttt{cifar\_mobilenet} graphs over
the same flash-resident test images, built with the same compiler and optimization level, the
generated C99 has
\begin{itemize}
  \item[(\textbf{L})] a lower median per-inference latency than TFLM with its portable
        reference kernels;
  \item[(\textbf{R})] a lower peak RAM (static \texttt{.data}+\texttt{.bss} plus stack
        high-water) than TFLM with either kernel set;
  \item[(\textbf{F})] less model-plus-runtime flash than TFLM with either kernel set; and
  \item[(\textbf{A})] output and top-1 accuracy identical to TFLM's reference kernels on the
        embedded test set.
\end{itemize}
One cell (one board, one model) failing one leg refutes the claim; verdicts are never averaged,
and a latency win whose run-medians overlap is \emph{inconclusive}. Vendor kernels and onnx2c
are reported, not claimed. Leg F is decided from linker maps, legs L, R and A from on-device
captures. Every device number reaches the paper through one scripted path (build, flash,
capture, collect, render); no value is typed.
```

At L262 replace "(firmware contract frozen at tag \texttt{fin-m2} before any capture)" by
"(the firmware contract, frozen with the claim)".

**(e) Sec. III order.** Move the "Memory planner" paragraph (L203-208) after "Int8
quantization" (L210-219), matching the data flow and Fig. 1 as corrected in 6.6, and open it
with: `\textbf{Memory planner.} The emitter plans the int8 activations. Liveness gives each
intermediate tensor a ...` (rest of L203-208 unchanged). Split L187-188 so the figure sentence is
not run into the first bold heading:

```latex
Fig.~\ref{fig:pipeline} shows the stages in execution order and the check that verifies each.

\textbf{Tensors and autograd.} Tensors are flat ...
```

**(f) Emulation subsection, compressed and placed after the on-device subsection (replaces
L470-502; L472-489 and L496-497 move to an appendix `\section{Emulation method}\label{app:emu}`,
L490-495 are deleted).**

```latex
\subsection{Emulation as a cross-check}\label{sec:emu}
Before the boards were available, the cross-compiled images ran under QEMU: the ARMv6-M build
on QEMU's Cortex-M0 model with the Pico's memory sizes, the Xtensa build as the full ESP-IDF
application on Espressif's \texttt{esp32s3} machine. In all \EmuRuns\ runs, every image produced
int8 logits bit-identical to the host build, for mcugrad (fused and unfused) and for TFLM with
reference kernels. Retired-instruction counts give a CPI-free view of the same comparison:
against TFLM with reference kernels, mcugrad retires \EmuArmRatioMnistCnn$\times$ and
\EmuArmRatioCifarMobilenet$\times$ fewer instructions on ARMv6-M, close to the measured RP2040
latency ratios of \DevLatRatioRpTflmRefMnistCnn$\times$ and
\DevLatRatioRpTflmRefCifarMobilenet$\times$, and \EmuXtRatioMnistCnn$\times$ and
\EmuXtRatioCifarMobilenet$\times$ fewer on Xtensa. Counts are not latency: QEMU models no
flash wait states, cache or pipeline, and counts are not comparable across ISAs.
Appendix~\ref{app:emu} gives the counting method and the absolute counts.
```

**(g) On-device subsection (replaces L512-550), with a verdict table and a rebuilt latency table.**

```latex
\subsection{On-device results and claim}\label{sec:claim}
Table~\ref{tab:latency} gives the on-device medians and peak RAM, Fig.~\ref{fig:speedup} the
speedups and Table~\ref{tab:verdicts} the verdict of every leg. On the RP2040, TFLM takes
\DevLatRatioRpTflmMnistCnn$\times$ (\texttt{mnist\_cnn}) and
\DevLatRatioRpTflmCifarMobilenet$\times$ (\texttt{cifar\_mobilenet}) mcugrad's latency with
CMSIS-NN kernels and \DevLatRatioRpTflmRefMnistCnn$\times$ and
\DevLatRatioRpTflmRefCifarMobilenet$\times$ with reference kernels; onnx2c, whose
quantize--dequantize graph runs in soft float on the M0+, takes
\DevLatRatioRpOnnxTwocMnistCnn$\times$ and \DevLatRatioRpOnnxTwocCifarMobilenet$\times$. On
the ESP32-S3 the reference-kernel ratios are \DevLatRatioEspTflmRefMnistCnn$\times$ and
\DevLatRatioEspTflmRefCifarMobilenet$\times$, but TFLM with ESP-NN's SIMD kernels takes only
\DevLatRatioEspTflmMnistCnn$\times$ and \DevLatRatioEspTflmCifarMobilenet$\times$ mcugrad's
latency, and onnx2c's float32 build \DevLatRatioEspOnnxTwocMnistCnn$\times$ and
\DevLatRatioEspOnnxTwocCifarMobilenet$\times$. Every mcugrad and TFLM capture of a model on a
board reports the same output hash, so leg A holds bit-exactly, not only in accuracy. Of the 16
leg verdicts, \DevClaimLegsHolds\ hold, \DevClaimLegsRefuted\ are refuted,
\DevClaimLegsInconclusive\ are inconclusive and \DevClaimLegsPending\ are pending; overall
verdict: \DevClaimOverall. An original ESP32 (WROVER, Xtensa LX6), added after the claim was
registered and outside it, is reported in Appendix~\ref{app:esp32}; onnx2c's
\texttt{cifar\_mobilenet} does not link there (static RAM exceeds DRAM).

\begin{table}[t]
\centering\caption{Verdict of each leg of the registered claim (Sec.~\ref{sec:protocol}).
L: latency against TFLM-ref; R: peak RAM and F: model-plus-runtime flash against both TFLM
builds; A: output and accuracy against TFLM-ref.}
\label{tab:verdicts}
\fittable{\begin{tabular}{llcccc}
\toprule
Board & Model & L & R & F & A \\
\midrule
RP2040   & \texttt{mnist\_cnn}       & \DevClaimRpMnistCnnL & \DevClaimRpMnistCnnR & \DevClaimRpMnistCnnF & \DevClaimRpMnistCnnA \\
RP2040   & \texttt{cifar\_mobilenet} & \DevClaimRpCifarMobilenetL & \DevClaimRpCifarMobilenetR & \DevClaimRpCifarMobilenetF & \DevClaimRpCifarMobilenetA \\
ESP32-S3 & \texttt{mnist\_cnn}       & \DevClaimEspMnistCnnL & \DevClaimEspMnistCnnR & \DevClaimEspMnistCnnF & \DevClaimEspMnistCnnA \\
ESP32-S3 & \texttt{cifar\_mobilenet} & \DevClaimEspCifarMobilenetL & \DevClaimEspCifarMobilenetR & \DevClaimEspCifarMobilenetF & \DevClaimEspCifarMobilenetA \\
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[t]
\centering\caption{On-device median latency (ms; median of five run-medians) and peak RAM (KB;
static RAM plus stack high-water) over the embedded test set. mcugrad is fastest on the RP2040;
on the ESP32-S3, TFLM-vendor and, on \texttt{cifar\_mobilenet}, onnx2c are faster. TFLM-vendor
links CMSIS-NN (RP2040) or ESP-NN (ESP32-S3). Measured, never estimated or emulated.}
\label{tab:latency}
\fittable{\begin{tabular}{llrrrr}
\toprule
 & & \multicolumn{2}{c}{\texttt{mnist\_cnn}} & \multicolumn{2}{c}{\texttt{cifar\_mobilenet}} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Board & Runtime & ms & RAM & ms & RAM \\
\midrule
RP2040   & mcugrad     & \DevRpMcugradMnistCnnMsMedian  & \DevPeakRamRpMcugradMnistCnn  & \DevRpMcugradCifarMobilenetMsMedian  & \DevPeakRamRpMcugradCifarMobilenet \\
         & TFLM-vendor & \DevRpTflmMnistCnnMsMedian     & \DevPeakRamRpTflmMnistCnn     & \DevRpTflmCifarMobilenetMsMedian     & \DevPeakRamRpTflmCifarMobilenet \\
         & TFLM-ref    & \DevRpTflmRefMnistCnnMsMedian  & \DevPeakRamRpTflmRefMnistCnn  & \DevRpTflmRefCifarMobilenetMsMedian  & \DevPeakRamRpTflmRefCifarMobilenet \\
         & onnx2c      & \DevRpOnnxTwocMnistCnnMsMedian & \DevPeakRamRpOnnxTwocMnistCnn & \DevRpOnnxTwocCifarMobilenetMsMedian & \DevPeakRamRpOnnxTwocCifarMobilenet \\
\midrule
ESP32-S3 & mcugrad     & \DevEspMcugradMnistCnnMsMedian  & \DevPeakRamEspMcugradMnistCnn  & \DevEspMcugradCifarMobilenetMsMedian  & \DevPeakRamEspMcugradCifarMobilenet \\
         & TFLM-vendor & \DevEspTflmMnistCnnMsMedian     & \DevPeakRamEspTflmMnistCnn     & \DevEspTflmCifarMobilenetMsMedian     & \DevPeakRamEspTflmCifarMobilenet \\
         & TFLM-ref    & \DevEspTflmRefMnistCnnMsMedian  & \DevPeakRamEspTflmRefMnistCnn  & \DevEspTflmRefCifarMobilenetMsMedian  & \DevPeakRamEspTflmRefCifarMobilenet \\
         & onnx2c      & \DevEspOnnxTwocMnistCnnMsMedian & \DevPeakRamEspOnnxTwocMnistCnn & \DevEspOnnxTwocCifarMobilenetMsMedian & \DevPeakRamEspOnnxTwocCifarMobilenet \\
\bottomrule
\end{tabular}}
\end{table}
```

This table is macro-built, as the journal's `tab:seeds` and `tab:scalectrl` already are; it
uses one decimal (the text's precision) instead of the generated table's two. If a generated
table is preferred, have `bench/make_tables.py` emit exactly this layout (Section 6.4). Peak RAM
for TFLM inherits the arena question of Section 5.1 (C-1); settle that before freezing the
table. Add `\label{app:esp32}` to an appendix that `\input`s the generated ESP32 (LX6) rows.

**(h) Sec. V-D edits.** L419-420: replace "All images in Table~\ref{tab:device} link, and
Table~\ref{tab:linkmap} splits each one's flash by the linker map." by "Table~\ref{tab:linkmap}
splits the flash of every linked image by the linker map." L428-431: replace "which is why flash
net of the test set alone (Table~\ref{tab:device}) overstates the cost of a model" by "which is
why runtimes are compared on M+R rather than on ELF totals".

**(i) Ablations (replaces L453-468; `tab:ablations` dropped).**

```latex
\textbf{Ablations.} Without the planner (each tensor in its own slot; a graph-level ablation,
since no planner-off image is emitted), the arena grows to \ArenaNoPlannerMnistCnn\ and
\ArenaNoPlannerCifarMobilenet\,B, so planning saves \PlannerSavingPctMnistCnn\% and
\PlannerSavingPctCifarMobilenet\%, and \PlannerSavingPctCifarResnetTiny\% on \texttt{resnet8}.
Without fusion, \texttt{bias\_add} and \texttt{relu} survive as separate int8 nodes, as an
unfused runtime would execute them. In the emitted unfused images the arena grows by
\CodegenMnistCnnNofuseArenaPct\% (\texttt{mnist\_cnn}) and \CodegenCifarMobilenetNofuseArenaPct\%
(\texttt{cifar\_mobilenet}), RP2040 static RAM by exactly that delta, model-plus-runtime flash
from \LinkmapRpMcugradMnistCnnModelRuntimeKb\ to \LinkmapRpMcugradMnistCnnNofuseModelRuntimeKb\,KB
and from \LinkmapRpMcugradCifarMobilenetModelRuntimeKb\ to
\LinkmapRpMcugradCifarMobilenetNofuseModelRuntimeKb\,KB (Table~\ref{tab:linkmap}), and RP2040
latency from \DevRpMcugradMnistCnnMsMedian\ to \DevRpMcugradMnistCnnNofuseMsMedian\,ms and from
\DevRpMcugradCifarMobilenetMsMedian\ to \DevRpMcugradCifarMobilenetNofuseMsMedian\,ms. The
unfused models remain bit-exact against the simulator; their accuracy differs by
\CodegenMnistCnnNofuseAccDrop\ and \CodegenCifarMobilenetNofuseAccDrop\,pp on
\CodegenMnistCnnNofuseN\ images.
```

(The causal "from the extra rounding" of L468 is dropped; round 2 M7 stands.)

**(j) Limitations (replaces L552-591).** Keeps every disclaimer of the current section: one
board per kind; ESP-NN beats scalar C (now as a measured fact); onnx2c beats it on
`cifar_mobilenet` on the ESP32-S3; energy; timer-derived cycles; stack comparability; interrupt
noise; harness buffers in static RAM; TFLM input copy; scope; LOAD; simulator-defined
bit-exactness; fuzzer limits; linker-map lower bound; external RP2040 figures. Drops: the
ESP-NN prediction and 43× quote (superseded by measurement), the forward-looking half of the
re-capture note ("the harness freeze rebuilds every image once more", now past; the disclosure
itself moves to Artifact), and the scale-study scope sentence (kept in V-A).

```latex
\section{Limitations and Threats to Validity}
\textbf{Devices and kernels.} Each board type was measured once, so chip-to-chip spread is
unknown; on the RP2040, build configuration rather than chip-to-chip variation is reported to
dominate latency~\cite{chhetri2026rp2040}. The only published int8 TFLM figure we found for the
RP2040 is a dual-core vendor number~\cite{rpi2024tflm}, which we do not compare against; every
board here runs the benchmark on one core. mcugrad's kernels are scalar C: on the ESP32-S3,
TFLM with ESP-NN's SIMD kernels is faster, and so is onnx2c's float32 build on
\texttt{cifar\_mobilenet} (Sec.~\ref{sec:claim}). The latency advantage is an
interpreter-overhead result, not a kernel result. Energy per inference needs a bench instrument
and is not measured; no energy claim is made.

\textbf{Measurement.} RP2040 ``cycles'' are the microsecond timer scaled by the clock, the same
measurement as the time. Stack high-water marks are not comparable across boards (a painted
region on the RP2040, a FreeRTOS task mark on the Espressif boards) and include harness and
\texttt{printf} frames. USB CDC, UART and FreeRTOS-tick interrupts run during timing for every
runtime alike, so they inflate all latencies by about the same fraction and leave the ratios
unchanged. Static RAM includes the harness's per-image timing buffers
(\texttt{TESTSET\_N}$\times$8\,B), so it is read next to the platform group of the linker map,
not as a bare ratio. TFLM copies its input into the arena inside the timed region while mcugrad
reads it from flash in place: one image copy per inference, small against the inference. Flash
groups sum to each ELF total, but \texttt{ld} merges string sections across objects, so TFLM's
runtime group is a lower bound.

\textbf{Scope.} mcugrad supports small static-shape CNNs, host-side training and global min/max
calibration~\cite{migacz2017tensorrt,wu2020integer,banner2019post,nagel2019dfq,nagel2020adaround}.
The planner keeps the topological order and operator semantics, so it cannot go below
LOAD~\cite{ahn2020ordering,liberis2019reordering,lin2021mcunetv2}. Bit-exactness is defined
against mcugrad's simulator, with TFLM as the only external integer oracle. The fuzzer
(Sec.~\ref{sec:fuzz}) is narrower than NNSmith~\cite{liu2023nnsmith}, runs no sanitizer and
compares against the same simulator, so a bug shared by the simulator and the C kernels would
escape it.

\textbf{Artifact.} \texttt{make -C paper tables} regenerates every table and scalar from
committed measurement files~\cite{acmbadging,pineau2021reproducibility}; the claim was
committed before the first capture (Sec.~\ref{sec:protocol}). The static footprints were
re-captured on 2026-10-10 from images rebuilt from the current generated C
(\texttt{results/notes/size\_refresh\_2026-10-10.md}).
```

**(k) Conclusion (replaces L593-600).** Removes the non sequitur at L599-600 ("faster than TFLM
even with CMSIS-NN kernels, so the pre-registered claim holds on both boards").

```latex
\section{Conclusion}
A train-to-C99 pipeline for MCU inference fits in one small, dependency-free codebase with a
differential check at every stage, and those checks exposed one portability requirement:
requantization multipliers must be derived from float32 scales, or a runtime silently disagrees
with TFLM on a measurable fraction of images, occasionally in the predicted class, while
agreeing on accuracy. With that requirement met, the generated C is bit-identical to TFLM on
both boards, needs a fraction of the interpreter's flash and, against onnx2c, of the RAM, and
on the RP2040 is faster than TFLM even with CMSIS-NN kernels; every leg of the registered claim
holds. On the ESP32-S3, vendor SIMD kernels remain faster than scalar C.
```

**(l) Related Work, quantization paragraph (replaces L154-170).** The ImageNet-MobileNet
collapse and the PTQ remedies are kept where they are used (V-C, Limitations).

```latex
\textbf{Quantization and its portability.} The int8 scheme is
TFLite's~\cite{tflitequantspec,jacob2018quantization,gemmlowp} with per-channel
weights~\cite{krishnamoorthi2018quantizing}; surveys cover the design
space~\cite{nagel2021whitepaper,gholami2021survey}. On portability, Shin finds that int8 outputs
agree exactly only between targets sharing an integer kernel~\cite{shin2026int8portable}, and
Chen localizes int8 GPU kernel divergence to scale application and output
rounding~\cite{chen2026deterministic,chen2026integeralibi}. Closest to our finding, AmbiqAI's
helia-core-tester traced single-LSB differences in its CMSIS-NN kernel tests to per-channel
multipliers derived from float32 rather than double scales~\cite{heliacoretester215}. That
report states the mechanism for a test generator; we measure its incidence and effect across
trained and untrained models and a deployed artifact.
```

**(m) ResNet-8 (replaces L234-237 and L368-371).**

```latex
\texttt{resnet8} (\ParamsCifarResnetTiny\ parameters) has the topology of MLPerf Tiny's
image-classification reference~\cite{banbury2021mlperftiny}: a 16-channel stem and three
residual stages of 16, 32 and 64 channels with 1$\times$1 projections, with BatchNorm in place
of convolution biases. It appears only with random weights, as the residual control of
Sec.~\ref{sec:scale} and in the planner ablation, and is never emitted to a board.
```

```latex
A seed-0 \texttt{resnet8} trained in fp32 reaches \TrainCifarOneZeroResnetSgdSZeroBestVal\%; it
is not quantized, and as a retrained network selected on the test split it is not an MLPerf
Tiny closed-division model~\cite{mlperftinyrules}.
```

**(n) Setup, boards (replaces L243-254).** Adds the ESP32 that Fig. 1 and V-F mention but Setup
never introduces, defines KB and M+R once, fixes "no hardware divide" (the RP2040 has the SIO
divider that pico-sdk uses, J-L1494; the Cortex-M0+ lacks a divide *instruction*), and defines
the embedded test set:

```latex
\textbf{Boards and toolchains.} RP2040 (Raspberry Pi Pico~WH: Cortex-M0+ at 125\,MHz, 264\,KB
SRAM, 2\,MB flash; no divide instruction, SIMD or DWT counter), built with
pico-sdk~\cite{picosdk} and \texttt{arm-none-eabi-gcc} at \texttt{-O3}; ESP32-S3 (DevKit: Xtensa
LX7 at 240\,MHz, 512\,KB SRAM), built with ESP-IDF~\cite{espidf} v5.5.5. An original ESP32
(WROVER, Xtensa LX6), added after the claim was registered, is reported outside the claim. KB
means 1,024 bytes throughout. Each firmware image embeds \HostTflmNMnistCnn\ MNIST or
\HostTflmNCifarMobilenet\ CIFAR-10 test images, the \emph{embedded test set}. Flash and static
RAM come from each toolchain's \texttt{size -A} of the linked ELF. The GNU \texttt{ld} map of
each link attributes every flash byte to the \emph{model} (weights, requantization tables), the
\emph{runtime code} (kernels, interpreter), the \emph{platform} (SDK, C library, harness) or the
embedded \emph{test set}~\cite{banbury2021micronets}; the groups sum to the ELF total, and we
compare runtimes on model-plus-runtime (M+R) flash. Sec.~\ref{sec:footprint} reports what the
ELFs and the host determine, Sec.~\ref{sec:claim} the device measurements and the claim, and
Sec.~\ref{sec:emu} what QEMU adds.
```

### 3.6 Resulting conference outline (estimates, IEEEtran)

| Section | pp |
|---|---|
| Abstract + I. Introduction (Fig. 1 at top of p.2) | 1.0 |
| II. Related Work | 0.55 |
| III. mcugrad (quantization before planner) | 0.5 |
| IV. Setup; IV-A Registered claim and device protocol | 0.95 |
| V-A Scale precision (Table I); V-B Training; V-C Quantization and fuzzing (Table II) | 1.2 |
| V-D Footprint (Table IV) and ablations | 0.45 |
| V-E On-device results and claim (Tables VI, verdicts; Fig. 2 single column) | 0.6 |
| V-F Emulation cross-check | 0.12 |
| VI. Limitations; VII. Conclusion | 0.5 |
| **Body** | **≈5.4** |
| Appendix A emulation method; Appendix B ESP32 (LX6) table and panel | (unlimited in MLSys) |

The relabelled order (device results V-E, emulation V-F) puts the measurement before its
cross-check; the labels `sec:claim` and `sec:emu` move with their text.

---

## 4. Journal structure

### 4.1 Cross-references and promised content

All 104 `\ref`s resolve (49 labels; none undefined). Unreferenced labels: `sec:bg-int8`,
`sec:found`, `sec:rule`, `sec:sweepresults`, `sec:limitations`, `sec:repro` (harmless; the
roadmap covers the last two by range). Promised content, checked against the text:

| Promise | Where promised | Delivered? |
|---|---|---|
| Background on the int8 scheme, where scales live, arena planning | J-L129-135, roadmap J-L181-182 | yes, Sec. II |
| Each stage with its oracle | J-L130-131, contribution 2 | yes, Sec. IV (8 subsections, 8 oracle paragraphs) |
| Per-checkpoint sweep tables incl. untrained controls | J-L132 | yes, Tables IV-V |
| Per-layer quantization sensitivity | J-L133 | yes, Fig. 4 |
| Full footprint tables for both boards | J-L133 | yes, three times over (Tables IX, X, XI + Fig. 5) |
| Emulation methodology | J-L134, contribution 5 | yes, Sec. VII-I |
| Reproducibility section | J-L134-135 | yes, Sec. X |
| Exporter bugs found before the multiplier | contribution 3 | yes, J-L743-754 |
| "The state of its four legs today" | contribution 6, J-L158-160 | **no**: `sec:devlat` (J-L1562-1580) is a placeholder that says every cell is pending while `tab:latency` is full |
| "Fusion and planner ablations from emitted binaries" | contribution 4, J-L153; caption J-L1448 | **no** for the planner: J-L1457-1458 says the planner ablation is graph-level |
| "What remains to be measured" | roadmap J-L186-187 | stale once latency is in |
| A device-protocol section to point to | J-L1540 points to `sec:setup` for "the device protocol" | no label; add `\label{sec:protocol}` (4.4) |

### 4.2 Duplicated passages

Background (Sec. II), Related Work (III), System Design (IV) and Results (VII) tell several
stories two to four times. Keep one home per fact and leave a pointer elsewhere.

| ID | Passage | Copies (J-L) | Keep | Replace the others with |
|---|---|---|---|---|
| D1 | TFLite int8 scheme | Background 191-234; Related Work 315-326; System Design 612-627 | Background (definition); System Design keeps only mcugrad-specific deltas | RW: "Beyond the scheme of Section~\ref{sec:bg-int8}, ..." (remedies, portability only) |
| D2 | LOAD bound, first-fit bounds, Pisarchyk's five of six CNNs | Background 248-264; Related Work 300-304; Results 1233-1236; Limitations 1661-1663 | Background | RW: drop 300-304, keep "other work reorders ... USMP" and the first-fit/best-fit note; Results: one clause; Limitations: one clause |
| D3 | Why multipliers differ (three float32 inputs vs float64) | Background 236-246; mechanism 797-800; Discussion 1606-1609 | Background | mechanism: "(Section~\ref{sec:bg-scales})"; Discussion: shorten to the generalization |
| D4 | What TFLM's interpreter does | Intro 84-86; Related Work 269-272; Background 238-241 (`Prepare()`) | RW (architecture), Background (`Prepare`) | Intro: delete 84-86's second sentence |
| D5 | List of code generators | Intro 91-94; Related Work 281-292 | Related Work | Intro: "Per-model code generation with a static memory plan is established (Section~\ref{sec:related})." |
| D6 | TF issue + spec disclaimer + helia | Intro 121-124; Related Work 333-341 | Related Work (detail), Intro (one sentence on helia) | Intro: drop the TF-issue/spec clause |
| D7 | TFLM build matrix (host ref, CMSIS-NN, ESP-NN, ref on boards) | System Design 733-737; Setup Baselines 1111-1115 | Baselines | exporter subsection: "built as described in Section~\ref{sec:setup}" |
| D8 | Harness and protocol | Setup 1077-1087 and 1089-1108; Limitations 1637-1647 | one Setup subsection `sec:protocol` | Limitations: consequences only (reuse the "Measurement" paragraph of 3.5(j)) |
| D9 | TFLM arena capacity / tightening | Baselines 1115-1120; Footprint 1411-1416; Limitations 1686-1687 | Baselines (definition), Footprint (numbers) | Limitations copy is stale; delete |
| D10 | Why onnx2c's RAM is high | Baselines 1122-1139; Footprint 1433-1436; Discussion 1598-1601 | Baselines (cause), Footprint (measurement) | Discussion: one clause |
| D11 | Seed spread as the yardstick | RW 355-362; Training 1210-1213; Quant accuracy 1269-1272; Limitations 1675-1679 | Quant accuracy (where applied) + Limitations | fold RW §III-F into one RW sentence; drop 1210-1213 |
| D12 | Three overviews of the article | "journal version" 129-135; Contributions 137-161; Roadmap 180-187 | Contributions + Roadmap | prior-version paragraph (4.6) or delete |
| D13 | Stage results reported twice | Tracing/passes oracle 448-452, 506-521 vs Results "IR pass verification" 1215-1221; planner oracle 588-604 vs Results "Planner" 1223-1236; emitter oracle 705-711 vs "Host bit-exactness" 1300-1321; exporter oracle 756-763 vs rule 961-965 | the oracle paragraphs in Sec. IV | delete Results VII-B and VII-E; move the planner on/off numbers into Ablations; rule 961-965: pointer |
| D14 | 2026-10-10 re-capture note | Limitations 1687-1691 | one clause in Reproducibility (as in 3.5(j)) | delete the forward-looking half ("the harness freeze rebuilds every image once more") |
| D15 | "Counts are not latency" and "no board" | Emulation 1550-1560; Discussion 1602-1604; Limitations 1627-1629 | Emulation (one sentence) | delete the other two once latency is in |
| D16 | Footprint shown three ways | Tables IX (`tab:device`), XI (`tab:devmem`), Fig. 5 (`fig:memory`) | `tab:linkmap` for flash + one memory table | 4.7 |

### 4.3 The "Verification oracle" pattern

Consistent in form: all eight System Design subsections (J-L397-763) end with an
`\emph{Verification oracle.}` paragraph, and `tab:oracles` (J-L375-395) lists them in order.
Inconsistent in content, in four ways:

1. **Method and result are mixed.** Tensors/autograd and fp32 kernels state only the test;
   tracing (J-L448-452) and passes (J-L506-521) state the result with macros; the emitter
   (J-L705-711) defers to Results; the exporter (J-L756-763) states the full TFLM result, which
   §V-E (J-L961-965) and §VII-E (J-L1319-1321) state again. Use one template: *reference;
   criterion; result (one sentence with macros, or "Table~X")*, and do not restate it in
   Results (D13).
2. **The exporter subsection runs "Bugs the oracle found before the multiplier" (J-L743)
   before the oracle is described (J-L756).** Swap the two paragraphs.
3. **Criterion vocabulary varies** ("bit-identical (max ULP 0)", "byte-identical",
   "byte-identical logits", "multipliers identical"). Use "bit-identical" for every output
   comparison (Section 5.0).
4. **Two oracles are missing from `tab:oracles`**: the exporter's (reflection + constant
   read-back, J-L722-725 and J-L752-754) and the board's (FNV-1a output hash against the host
   build, J-L1092-1094), which the conference's Fig. 1 already shows. Replacement body, in data
   flow order (quantization before planning, as in 6.6):

```latex
\fittable{\begin{tabular}{lll}
\toprule
Stage & Compared against & Criterion \\
\midrule
autograd backward & float64 central differences & rtol $10^{-3}$, atol $10^{-4}$ \\
fp32 C kernels & pure-Python forward/backward & tolerance (accumulation order) \\
tracer & eager fp32 (Python kernels) & bit-identical (max ULP 0) \\
passes & eager fp32 & same argmax; max rel.\ error recorded \\
quantizer scales & TFLM \texttt{Prepare()} recomputation & identical multipliers \\
int8 simulator & C kernels via ctypes & bit-identical \\
planner & \texttt{check\_plan}, LOAD bound & valid plan; peak vs.\ bound \\
emitted C (host) & int8 simulator & bit-identical logits \\
TFLite exporter & flatbuffer reflection, constant read-back & valid structure, equal bytes \\
emitted C (host) & TFLM reference kernels & bit-identical logits \\
emitted C (QEMU) & host build of the same C & bit-identical logits \\
emitted C (board) & host build of the same C & identical output hash \\
\bottomrule
\end{tabular}}
```

Also include the conference's TikZ pipeline figure (`../figures/pipeline`, corrected per 6.6) at
the top of Sec. IV; the journal loads neither `tikz` nor the `positioning,arrows.meta`
libraries yet.

### 4.4 Where the on-device section goes

Today `sec:devlat` is the last subsection of Results (after emulation) and the claim lives in
the Introduction. With measurements in hand, the order should be measurement first, cross-check
second, and the claim should sit next to the protocol that tests it. Proposed skeleton (labels
kept where they exist, so every current `\ref` still resolves):

```latex
\section{Experimental Setup}\label{sec:setup}
  \subsection{Models}
  \subsection{Training recipe and seeds}
  \subsection{Boards and toolchains}          % add the ESP32 (WROVER), outside the claim
  \subsection{Size measurement}
  \subsection{Registered claim and device protocol}\label{sec:protocol}
      % the claim text from J-L163-178 (Section 3.5(d) wording), commit 34bd0a7,
      % then J-L1077-1108 merged: timer, runs, hash, stack, flags, two-pass arena, gate
  \subsection{Baselines}

\section{Results I: Verifying the Pipeline}\label{sec:results}
  \subsection{Training and seed variance}\label{sec:training}
  \subsection{Quantization accuracy}\label{sec:quantacc}
  \subsection{Random-model differential fuzzing}\label{sec:fuzz}
  % IR passes, planner and host bit-exactness now live in the Sec. IV oracle paragraphs;
  % move tab:bitexact and \label{sec:bitexact} to the emitter oracle paragraph so J-L709
  % and the repro list (J-L1710) still resolve.

\section{Results II: Deployment on Microcontrollers}\label{sec:deploy}
  \subsection{On-device latency and output identity}\label{sec:devlat}
      % tab:latency (Section 3.5(g) layout, plus the ESP32 block), fig:speedup
  \subsection{Memory and flash}\label{sec:footprint}
      % tab:linkmap + one merged memory table (4.7)
  \subsection{The registered claim}\label{sec:verdicts}
      % 4x4 verdict table (Section 3.5(g)); run-median spread per cell
  \subsection{Ablations: fusion on the device, planner on the graph}\label{sec:ablations}
      % fusion: latency, arena, flash; planner on/off moved here from Results "Planner"
  \subsection{Emulation as a cross-check}\label{sec:emu}
      % J-L1483-1560 minus the history sentences; instruction ratios vs measured ratios

\section{Discussion}\label{sec:discussion}
\section{Limitations and Threats to Validity}\label{sec:limitations}
\section{Reproducibility and Artifact}\label{sec:repro}
\section{Conclusion and Future Work}\label{sec:conclusion}
```

The Scale-Precision Study stays a section of its own (Sec. V) before Setup: it has its own
method, its tables are referenced by contribution 3, and the device section depends on it
(bit-identity on the board is the rule's end-to-end test).

### 4.5 "Where the results are weakest" (replaces J-L1617-1623)

```latex
\emph{Where the results are weakest.} The latency advantage is an interpreter-overhead result,
not a kernel result. It is largest against TFLM's reference kernels and smallest against
CMSIS-NN on the RP2040 (\DevLatRatioRpTflmCifarMobilenet$\times$ on
\texttt{cifar\_mobilenet}), and it reverses against ESP-NN on the ESP32-S3, where TFLM takes
only \DevLatRatioEspTflmMnistCnn$\times$ and \DevLatRatioEspTflmCifarMobilenet$\times$
mcugrad's latency; onnx2c's float32 build takes \DevLatRatioEspOnnxTwocCifarMobilenet$\times$
there on \texttt{cifar\_mobilenet}. Each board was measured as a single unit, so chip-to-chip spread is
unknown, and energy was not measured. The deployed models are two small CNNs on ten-class
datasets; the residual network appears only untrained, in the scale study and the planner, and
its \texttt{add} has no external oracle. The seed spread of the deployed MNIST recipe exceeds
every quantization effect measured, and the planner comparison is uninformative because every
strategy meets the bound on these graphs. The claims that survive these limits are agreement
(bit-exactness at every stage, on the host, under emulation and on both boards), footprint from
linked ELFs, latency against TFLM on the Cortex-M0+, and the scale-precision mechanism,
measured over \ScaleRndAllModels\ graphs and explained down to the rounding boundary.
```

And the last sentence of "Interpreter versus code generation" (J-L1601-1604) becomes:

```latex
The measured latencies agree with the instruction counts: against TFLM's reference kernels,
which share mcugrad's scalar arithmetic, the emulated ARMv6-M ratios
(\EmuArmRatioMnistCnn$\times$ and \EmuArmRatioCifarMobilenet$\times$) are close to the measured
RP2040 latency ratios (\DevLatRatioRpTflmRefMnistCnn$\times$ and
\DevLatRatioRpTflmRefCifarMobilenet$\times$), which suggests that on the Cortex-M0+ the
interpreter costs mostly extra instructions rather than extra cycles per instruction.
```

### 4.6 Abstract, introduction and conclusion once latency exists

*Abstract*: Section 1.3. *Introduction*: four replacements.

(i) Prior-version paragraph (replaces J-L129-135, whose "seven-page format" is stale), for use
if a conference version is under review or published. ACM's prior-publication policy asks for
disclosure and substantial new material, and its simultaneous-submission rule may bar sending
the journal version while the conference version is still under review: check both before
submitting (not verified in `venues.md`).

```latex
A shorter version of this work is under review at a conference. This article adds the
background needed to follow the requantization arithmetic (Section~\ref{sec:background}), each
pipeline stage with its verification oracle (Section~\ref{sec:system}), the full scale-precision
tables including untrained controls (Section~\ref{sec:scale}), per-layer quantization
sensitivity, the complete device and footprint tables, the emulation method, and a
reproducibility section (Section~\ref{sec:repro}).
```

If no conference version exists at submission, delete the paragraph.

(ii) Contributions (replaces J-L137-161):

```latex
\subsection*{Contributions}
\begin{enumerate}
  \item mcugrad, a train-to-C99 pipeline in one dependency-free codebase whose every stage is
        tested against the previous one: finite-difference gradients in float64, IR passes
        against eager execution, a bit-exact int8 simulator against the generated C, and the
        generated C against TFLM on the host and on the board (Section~\ref{sec:system}).
  \item A hand-encoded TFLite flatbuffer exporter with no TensorFlow dependency and a per-image
        differential harness against TFLM, which found two silent layout bugs in the exporter
        before it found the multiplier divergence (Section~\ref{sec:exporter}).
  \item A characterization, over the trained checkpoints of Table~\ref{tab:scale} and
        \ScaleRndRandinitModels\ untrained controls, of how often float64-derived requantization
        multipliers differ from the float32-derived ones TFLM computes and how often that
        changes an int8 activation, a logit or a predicted class, traced to individual rounding
        boundaries (Section~\ref{sec:scale}).
  \item An on-device evaluation on an RP2040 and an ESP32-S3 against TFLM with vendor and with
        reference kernels and against the onnx2c code generator (latency, peak RAM, linker-map
        flash, output identity), testing a four-leg claim registered before the first capture
        (Sections~\ref{sec:protocol} and~\ref{sec:deploy}).
  \item Execution of the same images under QEMU on both ISAs, whose retired-instruction counts
        cross-check the measured latency ratios (Section~\ref{sec:emu}).
\end{enumerate}
```

(iii) "The device claim" subsection (J-L163-178) moves to `sec:protocol`; in its place:

```latex
\subsection*{On-device results}
Before the first board capture we committed a falsifiable four-leg claim
(Section~\ref{sec:protocol}): on an RP2040 and an ESP32-S3, the generated C has lower latency
than TFLM with reference kernels, lower peak RAM and model-plus-runtime flash than TFLM with
either kernel set, and output identical to TFLM's. All \DevClaimLegsHolds\ leg verdicts hold
(Section~\ref{sec:verdicts}). On the RP2040 the generated C is also faster than TFLM with
CMSIS-NN kernels (\DevLatRatioRpTflmMnistCnn$\times$ on \texttt{mnist\_cnn},
\DevLatRatioRpTflmCifarMobilenet$\times$ on \texttt{cifar\_mobilenet}); on the ESP32-S3, TFLM
with ESP-NN's SIMD kernels takes only \DevLatRatioEspTflmMnistCnn$\times$ and
\DevLatRatioEspTflmCifarMobilenet$\times$ its latency. What the claim tests is the removal of
interpreter overhead, not better kernels.
```

(iv) Roadmap (replaces J-L180-187):

```latex
\subsection*{Roadmap}
Section~\ref{sec:background} reviews the TFLite int8 scheme, where its scales live, and arena
planning; Section~\ref{sec:related} surveys related work. Section~\ref{sec:system} describes
each stage of mcugrad with its verification oracle, and Section~\ref{sec:scale} the
scale-precision study. Section~\ref{sec:setup} gives the models, boards, baselines and the
registered device protocol. Section~\ref{sec:results} verifies the pipeline end to end and
Section~\ref{sec:deploy} reports the on-device evaluation and the claim.
Sections~\ref{sec:discussion} to~\ref{sec:repro} discuss what generalizes, the limitations,
and how every number is regenerated.
```

*Conclusion* (replaces J-L1736-1756):

```latex
\section{Conclusion and Future Work}\label{sec:conclusion}
A train-to-C99 pipeline for MCU inference fits in one small, dependency-free codebase with a
differential check at every stage, and the checks exposed one portability requirement:
requantization multipliers must be derived from float32 scales, or a runtime silently disagrees
with TFLM on a measurable fraction of images, occasionally in the predicted class, while
agreeing on accuracy. The mechanism is a product landing within the multiplier's perturbation of
a rounding boundary, rare per activation and common per image; the remedy is one rounding at
the point each scale is created, after which agreement with a TFLite consumer holds by
construction. With the rule in place, the generated C is bit-identical to TFLM on an RP2040 and
an ESP32-S3, needs a fraction of the interpreter's flash and, against onnx2c, of the RAM, and
on the RP2040 is faster than TFLM even with CMSIS-NN kernels; every leg of the claim registered
before the first capture holds. On the ESP32-S3, TFLM with ESP-NN's SIMD kernels remains faster
than scalar C.

The extensions are the ones the limitations name: SIMD kernels behind the existing scalar
fallback, to test whether the advantage survives against ESP-NN; chip-to-chip spread and energy
per inference; an external oracle for the residual \texttt{add} and softmax paths, with
\texttt{resnet8} deployed end to end; per-image predictions in the quantization bench, so that
paired tests replace binomial intervals; and MLPerf Tiny workloads in place of the two custom
datasets.
```

### 4.7 Journal floats: cut, merge, add

| Float | Verdict | Why |
|---|---|---|
| Fig. 3 `fig:planner` (J-L1238-1243) | cut | Three identical bars per model at the bound; `tab:planner` and one sentence say the same |
| Fig. 5 `fig:memory` (J-L1388-1394) | cut | Never cited in the text (only in the repro bullet list, J-L1714); ~33 tiny bar labels, illegible at column width; duplicates Tables IX and XI |
| Table IX `tab:device` + Table XI `tab:devmem` | merge into one memory table | Both carry arena and static RAM; IX adds flash net of the test set (which J-L1408-1409 itself calls misleading), XI adds total flash and stack in KB (1-2 KB values, below useful precision). Merged columns: Arena (KB), Static RAM (KB), Stack (B), Peak RAM (KB) |
| Table XII `tab:ablations` | replace by text + `_nofuse` rows of `tab:linkmap` + fusion latency | Planner column is "on" in every row; caption claims planner ablation "from emitted binaries" |
| Table XIII `tab:latency` | rebuild (6.4) | placeholder caption; 24 rows runtime-major |
| Fig. 1 pipeline (conference) | add | System Design has no overview figure; `tab:oracles` is its only map |
| `fig:speedup` (conference Fig. 2) | add to `sec:devlat` | the device section has no figure |
| `tab:verdicts` (3.5(g)) | add to `sec:verdicts` | 16 verdicts readable at a glance |

### 4.8 Stale-on-arrival checklist for the agent rewriting the journal

Sentences in sections that otherwise survive but that the device data now contradict (line
numbers at `eb496ff`): J-L42 (`\markboth` "September 2026"); J-L71-74 (abstract, renders "(0
verdicts) await a board"); J-L129-135 ("seven-page format"); J-L158-160 ("state of its four legs
today"); J-L175-178 ("legs L, R and A await a board"); J-L186-187 ("what remains to be
measured"); J-L1033 ("at the IDF default `-O2`", contradicted by J-L1097-1098 `-O3`); J-L1054
("stack high-water mark is a separate, pending cell"); J-L1105-1108 ("No board was available");
J-L1114 ("a later latency comparison"); J-L1119-1120 ("must be confirmed by the board"); J-L1381
(`tab:devmem` caption "pending a board"); J-L1476-1477 (reason to fuse "under emulation"); J-L1483
("With no board available"); J-L1564-1580 (placeholder caption and text); J-L1602-1604 (Xtensa
ratio "without an explanation"); J-L1617-1623 (4.5); J-L1627-1631 ("No board", and
`\EnergyRpMcugradMnistCnnUj` renders "[MEASURE] μJ" inside a sentence saying energy is not
measured); J-L1687 ("host-measured until the two-pass on-device run replaces it"); J-L1729-1734
("When a board is attached ... no prose changed"); J-L1744-1751 (conclusion).

---

## 5. Prose

### 5.0 Style sheet (apply once, globally)

| Concept | Use | Retire |
|---|---|---|
| Two implementations that compute the same integers | *bit-exact* (relation), *bit-exactness* | |
| Two outputs equal in every bit | *bit-identical* | *byte-identical*, *to the byte*, *bit for bit* in body text (byte-identical / to the byte / bit for bit: conference 1/0/2, journal 14/4/2); keep *byte-identical* only for files |
| The test images compiled into each firmware | *embedded test set* (define once, 3.5(n)) | "flash test set", "emitted images", "images compiled into the firmware", "flash-resident test images" (except inside the registered claim) |
| TFLM with CMSIS-NN (RP2040) / ESP-NN (ESP32, ESP32-S3) | *TFLM-vendor* in tables and figures; "TFLM with CMSIS-NN" / "with ESP-NN" in text where the board is known | `tflm`, "TFLM (opt.)" (Fig. 2 legend), "vendor-optimized" |
| TFLM with reference kernels | *TFLM-ref* in tables/figures, "TFLM with reference kernels" in text | `tflm_ref`, "TFLM (ref.)" |
| The systems compared | *runtime* = any TFLM build, onnx2c's output, mcugrad's generated C | |
| The flash group of executable code | *runtime code*; *M+R* = model plus runtime code | "runtime" alone for the group (L251 "Runtimes are compared on model plus runtime") |
| Models | `\texttt{mnist\_cnn}`, `\texttt{cifar\_mobilenet}`, `\texttt{resnet8}` in body and tables; "MNIST CNN", "CIFAR-10 MobileNet", "ResNet-8" only in abstract/title-level prose | "MNIST-CNN" (L115, J-L165), `cifar_resnet_tiny` (J-L1005, `planner_peaks.tex`), checkpoint ids `mnist-sgd-s0` in tables, "MNIST model" |
| Boards | RP2040 (first mention: Raspberry Pi Pico WH), ESP32-S3 (DevKit), ESP32 (WROVER; "outside the claim" at first mention); tables RP2040 / ESP32-S3 / ESP32 | `rp2040`, `esp32s3`, "a Pico" (L599), "Raspberry Pi Pico" alone (L55) |
| Sizes | KB = 1,024 B, defined once; B | kB (L75, J-L89), KiB (J-L1116) |
| Accuracy differences | *percentage points (pp)*, defined at first use | "f64 minus f32" (L308, J-L862): write float64/float32 |
| Number format in typed text | thousands separator, 1,000 | 1000 and 4000 (journal: 17 occurrences on 14 lines; J-17 below) |
| Spelling | American | equalisation (L161), favourable (L367, J-L1191), hypothesised (L491, J-L1537), behaviour (J-L839-840), labelled (J-L1013, J-L1137). "Optimisation" occurs in neither paper, but `docs/SPEC.md` uses it: paraphrase the registered claim, or quote it verbatim and accept the British form inside the quotation |
| The headline | name it: "the finding of Sec.~V-A", "the device result" | "the paper's main result" (L89, J-L112), ambiguous now that two results compete |
| Intensifiers | delete | "the honest statement" (J-L700), "the honest arithmetic cost" (J-L645), "one real portability rule" (J-L1738) |

Optional, to enforce the model names:

```latex
\newcommand{\mnistcnn}{\texttt{mnist\_cnn}}
\newcommand{\cifarmn}{\texttt{cifar\_mobilenet}}
\newcommand{\resnetcnn}{\texttt{resnet8}}
```

### 5.1 Conference: 40 fixes, most valuable first

**C-1. L278-280 vs L431-434 vs L525-527 vs abstract L53-54: three TFLM RAM figures, two arena
stories.** Setup: "TFLM's arena is right-sized on the device by a two-pass run ... only the second
capture is evidence"; the registered metric definition (`docs/SPEC.md` §2) says the same. V-D:
"Static RAM is 23 against 65\,KB with TFLM's over-provisioned arena, and 28\,KB for TFLM
tightened". V-F: peak RAM 24/32 against 67/111\,KB, i.e. built on the 65\,KB static figure.
`results/device.csv` records, for the timed RP2040 TFLM `mnist_cnn` image, `static_ram_bytes`
66,536 and `arena_bytes` (used) 9,588. Determine which case holds and use the matching text:

- *Case A, the timed images carried the shipped capacity.* Replace L278-280 by "TFLM's arena
  capacity is the compile-time value the firmware ships with; the arena it uses is read on the
  board (\texttt{arena\_used\_bytes}) and reported, and a build tightened to the host-measured
  requirement gives the static RAM of Sec.~\ref{sec:footprint}." In V-F add after the peak-RAM
  sentence: "These TFLM figures use the shipped arena capacity; tightened to its requirement,
  TFLM's static RAM alone is \StaticRamRpTflmMnistCnnTightArena\,KB for \texttt{mnist\_cnn},
  still above mcugrad's peak." and disclose in IV-A that leg R was decided on the shipped build,
  which departs from the registered definition.
- *Case B, the timed images were right-sized and the 65\,KB comes from a different ELF.* Say
  which ELF the static column describes, and recompute the TFLM peak RAM from the timed image.

**C-2. L471** "With no board available for this paper, we ran ..." is false in a paper that
reports three boards. Fix: 3.5(f), which opens "Before the boards were available, ...".

**C-3. L566-568** "scalar C is unlikely to match ESP-NN, whose vendor-reported speedup over its
portable path is about 43$\times$ ..." is a prediction the paper now refutes or confirms by
measurement (V-F). Delete; 3.5(j) states the measured fact.

**C-4. L598-600** "... and on a Pico it is faster than TFLM even with CMSIS-NN kernels, so the
pre-registered claim holds on both boards" is a non sequitur (the claim's latency leg is against
reference kernels, and "both boards" does not follow from one). Fix: 3.5(k).

**C-5. L419** "All images in Table~\ref{tab:device} link" while Table III shows "---" for
ESP32 onnx2c `cifar_mobilenet`, which V-F says does not link. Fix: 3.5(h).

**C-6. L404-408 (`tab:device` caption)** says TFLM's "Arena cell is --- because its interpreter
sizes the arena at run time", but the table prints 9 and 44 for every TFLM row. If the table is
kept (the plan drops it): "... TFLM's Arena is the \texttt{arena\_used\_bytes} its interpreter
reports on the board; onnx2c's is the sum of its static tensor unions."

**C-7. L110 and L454** "fusion and planner ablations from emitted binaries": no planner-off image
is emitted (J-L1457-1458; `ablations.tex` Planner = "on" in every row). Fix: "a fusion ablation
from emitted binaries and a graph-level planner ablation" (3.5(c), 3.5(i)).

**C-8. L262** cites "tag \texttt{fin-m2}", which does not exist in this clone (`git tag`:
`fin-m1`, `m1`-`m9`). The registration evidence is commit `34bd0a7` (2026-10-10 14:52 IST,
`docs/SPEC.md`), before the first committed capture (`29322f3`, 2026-10-13). Fix: 3.5(d); or push
the tag at the right commit before submission.

**C-9. L243-244** "no hardware divide": the RP2040 has the SIO hardware divider that pico-sdk
uses (J-L1494); the Cortex-M0+ lacks a divide *instruction*. Fix: "no divide instruction, SIMD or
DWT counter".

**C-10. L252** lists the Pico WH and "an ESP32-S3 board" but not the ESP32 (WROVER) that Fig. 1,
Fig. 2 and V-F use; and the abstract (L55) says "Raspberry Pi Pico", the conclusion (L599) "a
Pico". Fix: 3.5(n); then "RP2040" everywhere after the first mention.

**C-11. L566** "Both boards run single-core." There are three. Fix: "Every board runs the
benchmark on one core."

**C-12. L561-562** "equally for every runtime, so they add proportional noise, not bias":
interrupts that steal a fixed share of time are a multiplicative bias, which cancels in ratios.
Fix: "for every runtime alike, so they inflate all latencies by about the same fraction and
leave the ratios unchanged."

**C-13. L590** "a \todo{MEASURE} cell is one that no committed capture supports", but the only
[MEASURE] cells (Table VI, ESP32 onnx2c `cifar_mobilenet`) mark an image that cannot link, which
no capture will ever support. Fix in `bench/make_tables.py` / `results/schema.md`: a distinct
marker (e.g. `n/l`) with a table note "does not link (static RAM exceeds DRAM)"; then L590 is
true as written. The same row is "---" in `device.tex` and "PENDING DEVICE" in
`device_memory.tex`: three notations for one fact.

**C-14. L512-513** "Table~\ref{tab:latency} gives ... and Fig.~\ref{fig:speedup} the speedups.
Its \texttt{esp32} rows ..." ("Its": the table or the figure?). Fix: 3.5(g) moves the ESP32 rows
to an appendix and names them explicitly.

**C-15. L124-125, L529-531, L544**: macro-as-word constructions render "the overall verdict
reads holds" and "reads holds, holds, holds and holds in the four cells". Fix: the verdict table
of 3.5(g) and "overall verdict: \DevClaimOverall." (renders "overall verdict: holds.").

**C-16. L541** renders "Of the sixteen leg verdicts 16 hold". Fix: "Of the 16 leg verdicts
(four legs in four board--model cells), \DevClaimLegsHolds\ hold, ...".

**C-17. L251** "Runtimes are compared on model plus runtime." Fix: "We compare runtimes on
model-plus-runtime (M+R) flash, which excludes platform and test set." (in 3.5(n)).

**C-18. L88-89** "one of those oracles produced the paper's main result". Fix: "... produced the
finding of Sec.~\ref{sec:scale}." (3.5(b)).

**C-19. L320-321** "once with every scale rounded to float32, which is bit-identical to TFLM on
the host" (what is bit-identical: the scales, the multipliers, the outputs?). Fix: "once with
every scale rounded to float32, the variant whose multipliers equal those TFLM derives."

**C-20. L329** "What differs is the multipliers:" Fix: "Only the multipliers differ:".

**C-21. L336-337** "Accuracy is unchanged because the flips cancel." The cause is not shown (two
flips can both be between wrong classes). Fix: "Accuracy is unchanged (Table~\ref{tab:scale})."

**C-22. L356-357** "The result covers one requantization scheme (TFLite's double-rounding path)
and the models in Table~\ref{tab:scale}. Single-rounding and float requantization diverge for
other reasons." Fix (and delete the copy in Limitations L581):

```latex
This agreement, and the measurement above, cover one requantization scheme, TFLite's
double-rounding path, and the models of Table~\ref{tab:scale}; single-rounding and float
requantization diverge from TFLM for other reasons.
```

**C-23. L308** "$\Delta$acc: f64 minus f32 accuracy (pp)": "pp" is never defined and the caption
is its first use. Fix: "$\Delta$acc: float64 minus float32 accuracy, in percentage points (pp)."

**C-24. L115, L121 (claim)** "MNIST-CNN" and "while (A) reporting output and top-1 accuracy
identical" (a program does not "report" output; the journal has "producing"). Fix: 3.5(d)
wording.

**C-25. Spelling and units**: L161 "equalisation" → "equalization"; L367 "favourable" →
"favorable"; L491 "hypothesised" (deleted by 3.5(f)); L165 "INT8 GPU kernel divergence" → "int8
GPU kernel divergence"; L75 "15--30\,kB" → removed by 3.5(a) (or "KB").

**C-26. L82-84** "Flashlight's authors argue ..., as do micrograd, tinygrad and llm.c":
repositories do not argue. Fix: "...; micrograd, tinygrad and llm.c make the same case in code"
(3.5(a)).

**C-27. L187-188** "Fig.~\ref{fig:pipeline} shows the pipeline. \textbf{Tensors and autograd.}"
renders as one run-on paragraph (p.2). Fix: 3.5(e).

**C-28. L203-208** describe the planner before quantization, but the planner runs inside the
emitter on the int8 graph. Fix: move after L210-219, opening "The emitter plans the int8
activations." (3.5(e)); reorder Fig. 1 to match (6.6).

**C-29. L391** "The generated C matches the simulator on every emitted image of every model":
the check covers `\BitexactCifarMobilenetN` (1,000) CIFAR-10 images while only
`\HostTflmNCifarMobilenet` (400) are embedded. Fix: "on every compared image of every model".

**C-30. L399-400** "The campaign fixed four upstream compiler bugs": "upstream" reads as
"upstream projects". Fix: "The campaign found four bugs in earlier compiler stages (tracer,
layout pass, quantizer, emitter), all fixed, and none in the kernels or the planner;".

**C-31. L427** "This matches the interpreter overhead reported on larger cores" ("This": the
runtime-code gap). Fix: "The runtime-code gap matches the interpreter overhead reported on
larger cores~\cite{...}."

**C-32. L439-450**: a 50-word and a 42-word sentence; "QDQ" first used at L518 but never
defined; "with a larger cause" is opaque. Fix:

```latex
onnx2c cannot compile this graph with integer operators: its \texttt{QLinearConv} rejects
per-channel weight scales and its \texttt{ConvInteger} rejects depthwise convolution. We
therefore export the same int8 weights, biases, scales and zero points in ONNX's
quantize--dequantize (QDQ) form, which onnx2c compiles to float32 convolutions over weights
dequantized into RAM, linking \texttt{libm}. Its model-plus-runtime flash is
\LinkmapRpOnnxTwocMnistCnnModelRuntimeKb\ and \LinkmapRpOnnxTwocCifarMobilenetModelRuntimeKb\,KB
on the RP2040, close to mcugrad's, but its static RAM is \StaticRamRpOnnxTwocMnistCnn\ and
\StaticRamRpOnnxTwocCifarMobilenet\,KB, above even TFLM's. Because it requantizes in float, its
logits are not bit-identical to the integer program's, and on \texttt{cifar\_mobilenet} its
argmax differs from the generated C on some embedded test images: the portability hazard of
Sec.~\ref{sec:scale}, from a larger cause (float instead of integer requantization). Against a
code generator, mcugrad's footprint advantage is therefore in RAM, not in flash.
```

**C-33. L465-466** renders "The arena grows by 60.0% and 60.0%", which reads like a typo. Fix:
name the models (3.5(i)).

**C-34. L490** `% ORCHESTRATOR: confirm after make emu (2026-10-10)`: invisible in the PDF but
shipped in the arXiv source and supplementary material. Delete (also J-L1536).

**C-35. L264-267** (45 words, two levels of "median" and a colon appendix). Fix:

```latex
Latency is the median, over \texttt{BENCH\_RUNS} passes, of each pass's median per-image time
over the embedded test set, with one untimed warm-up image excluded. It is a per-inference
latency, not an MLPerf Tiny score~\cite{banbury2021mlperftiny,mlperftinyrules,hoefler2015scientific}.
```

**C-36. L256-260** "One path leads into \texttt{results/device.csv}: \texttt{make measure} builds
..." is process narration with three repository paths. Fix: last sentence of 3.5(d).

**C-37. Repository paths** in running text (L247, L315, L319, L399, L444, L472, L571) and
captions (L509, L547): noise for the reader and nothing for a double-blind reviewer. Move them to
the Artifact paragraph as one list.

**C-38. L234-237, L368-371** ResNet-8: the Setup describes its topology but not its role, and
V-B spends 45 words on what it is not. Fix: 3.5(m).

**C-39. L200-201** "BatchNorm folding and fusion change only last bits, as reassociation must".
Fix: "... change only the last bits, as reassociating a floating-point product must".

**C-40. L388-390** "Per-tensor weights are not free in general: the ImageNet MobileNet collapse
... is not reproduced by these small models." The colon joins a general claim to a fact that
seems to contradict it. Fix: "We do not conclude that per-tensor weights are free: the ImageNet
MobileNet collapse~\cite{krishnamoorthi2018quantizing,sheng2018quantfriendly} does not occur at
this model size."

### 5.2 Journal: 40 fixes in the parts that survive

**J-1. J-L1031-1033 vs J-L1096-1098**: Setup says the ESP32-S3 is built "at the IDF default
\texttt{-O2}"; the protocol says every ESP32-S3 image is \texttt{-O3}. Fix J-L1033: "... with its
pinned \texttt{xtensa-esp-elf-gcc}~14.2.0 at \texttt{-O3} (Section~\ref{sec:protocol})".

**J-2. J-L1029-1030 vs J-L1494**: "no hardware divide" vs "pico-sdk's hardware-divider". Fix:
"no divide instruction (pico-sdk routes division to the SIO divider), no SIMD, no DWT cycle
counter".

**J-3. J-L153 and J-L1448 vs J-L1457-1458**: "planner ablations from emitted binaries" vs "a
planner-off binary has not been emitted". Fix as C-7.

**J-4. J-L1396** "All images in Tables~\ref{tab:device} and~\ref{tab:devmem} link": the ESP32
onnx2c `cifar_mobilenet` image does not. Fix: "Table~\ref{tab:linkmap} splits the flash of every
linked image by the linker map; one image, onnx2c's \texttt{cifar\_mobilenet} on the ESP32, does
not link (static RAM exceeds DRAM)."

**J-5. J-L829-832** "Its measured blast radius ... was zero changed int8 weights (measured), an
estimated thirty or so of the 810 \texttt{cifar\_mobilenet} int32 biases that may move by one
count ..., and essentially no activation zero point." The sweep measured it:
`\ScaleRndAllBiasDiff` biases, `\ScaleRndAllZpDiff` zero points, `\ScaleRndAllWeightsDiff`
weights. Fix:

```latex
The fix is one helper in the quantizer, applied where activation and weight scales are
created; no kernel, simulator or emitter line changed. Across all \ScaleRndAllModels\ graphs of
the sweep below it changes \ScaleRndAllBiasDiff\ biases, \ScaleRndAllZpDiff\ zero points and
\ScaleRndAllWeightsDiff\ int8 weights (one weight of one untrained checkpoint, counted in its
fused and unfused graph); what moves is the multipliers.
```

**J-6. J-L427-428** "which matters for two of the runs reported": three runs were resumed
(J-L1023-1024: CIFAR seeds 1 and 2 once, `resnet8` twice). Fix: "which matters for three of the
runs reported in Section~\ref{sec:training}".

**J-7. J-L410-411** footnote "the tolerances are fixed in \texttt{CLAUDE.md}": a journal reader
does not know the file and it is an assistant configuration. Fix:
`\footnote{\texttt{mcugrad/gradcheck.py}; the tolerances are fixed project-wide and enforced by \texttt{tests/test\_grad\_*.py}.}`

**J-8. J-L1089-1090** "The firmware contract was frozen (tag \texttt{fin-m2}) before any
capture": as C-8; cite commit `34bd0a7` and its date.

**J-9. J-L111-112** "one of those oracles produced the paper's main result". Fix: "... produced
the finding of Section~\ref{sec:scale}."

**J-10. J-L96-101** (66 words, colon list of four clauses). Fix:

```latex
Each of these systems consumes a model from an external framework and converter, so the chain
from gradient to C spans several codebases with independent numerics. The training framework
computes in float32; the converter chooses quantization parameters in whatever precision its
host language offers; the runtime re-derives fixed-point constants from what the file format can
store; and the vendor kernel library implements the arithmetic once more. None of these
components can be checked against the one before it without instrumenting somebody else's code.
```

**J-11. J-L84-86** duplicates Related Work J-L269-272 (D4). Delete "The interpreter parses a
serialized graph at start-up, dispatches kernels through a registry and plans tensor memory on
the device at initialization."

**J-12. Units**: J-L89 "15--30\,kB" → "15--30\,KB"; J-L1116 "16\,KiB" → "16\,KB" (KB = 1,024 B
defined in Setup).

**J-13. J-L273-275** "no figure is published for the Cortex-M0+": the paper now has one. Append:
"Section~\ref{sec:devlat} measures TFLM with CMSIS-NN against its reference kernels on an
RP2040."

**J-14. J-L308** "A subtlety worth recording:" Delete the phrase; start "TFLM's own paper
describes ...".

**J-15. J-L355-362** (RW §III-F, seed variance) restates what Section VII applies (D11). Replace
the subsection by one sentence in RW "Benchmarking and testing": "Seed and test-set variance
bound what a single run can show~\cite{bouthillier2021variance,picard2021seed,jordan2024variance};
Section~\ref{sec:quantacc} applies that bar."

**J-16. J-L644-646** "This is the honest arithmetic cost of not fusing, and it is why the
unfused model scores slightly differently on the same images." Fix: "This is the arithmetic
cost of not fusing."

**J-17. Number format**: "1000" without separator at J-L751, J-L759, J-L769, J-L819 (twice),
J-L852, J-L869, J-L1071-1073, J-L1317, J-L1382, J-L1438 (twice), J-L1471, and "4000" at J-L759 →
"1,000", "4,000" (better: the existing macros `\BitexactMnistCnnN`, `\HostTflmNMnistCnn`,
`\CodegenMnistCnnNofuseN`).

**J-18. J-L700-703** "The honest statement is therefore no libc or libm symbols and four libgcc
integer helpers, ..." Fix: "In sum: no libc or libm symbol, and only libgcc integer helpers,
checked by two Xtensa compilers ... as well as the Arm one." (Round-2 N2 on which helpers remain
still applies.)

**J-19. J-L722-724** "skipped because no such interpreter may be installed in this repository"
("may": permission or possibility?). Fix: "skipped because the repository's dependency rule
excludes a TFLite interpreter".

**J-20. J-L743-763**: "Bugs the oracle found before the multiplier" (J-L743) precedes the
oracle it refers to (J-L756). Swap the two paragraphs (4.3).

**J-21. J-L801** "Two checks confirmed the model rather than asserting it" ("the model" reads as
the ML model). Fix: "Two checks confirmed this explanation rather than assuming it:".

**J-22. Spelling**: J-L839-840 "behaviour" ×2 → "behavior"; J-L1013, J-L1137 "labelled" →
"labeled"; J-L1191 "favourable" → "favorable"; J-L1537 "hypothesised" → "hypothesized" (the
sentence goes with the emulation rewrite).

**J-23. J-L1215-1221** ("IR pass verification") says only that Table~\ref{tab:ir} and
Section~\ref{sec:passes} give the result. Delete the subsection (D13).

**J-24. J-L1223-1236** ("Planner"): its first half restates J-L597-604; its second half is the
planner on/off ablation. Move the ablation into `sec:ablations`; delete the rest (D13).

**J-25. J-L1300-1321** ("Host bit-exactness") restates the emitter oracle (J-L705-711) and the
exporter oracle (J-L756-763). Fold its one new fact (three independent paths agree on
`\CodegenCifarMobilenetIntAcc`%) into the emitter oracle and move `tab:bitexact` there.

**J-26. J-L1273-1274** "which is the same accident in the same direction and is not a result
either". Fix: "a difference inside the same binomial interval, so not a result either."

**J-27. J-L1418** "the ESP-IDF application runtime (FreeRTOS, start-up code and drivers)":
"runtime" is already taken. Fix: "the ESP-IDF application framework (FreeRTOS, start-up code and
drivers)".

**J-28. J-L1436-1443** (97 words). Fix:

```latex
Because onnx2c requantizes in float, its logits are not bit-identical to the integer program.
On the host it agrees with the generated C on every argmax of the 1,000 MNIST images, with
873 of 1,000 logit vectors bit-identical and 144 of 10,000 logit elements differing by one LSB.
On \texttt{cifar\_mobilenet} it agrees on 395 of the 400 argmaxes, with differences of up to
3 LSB compounding through the fourteen requantization points. Its accuracy on both embedded
test sets equals mcugrad's within one image.\src{results/notes/onnx2c\_baseline.md}
```

(The typed counts are round-2 N10b material: make them macros when `make_tables.py` next
grows.)

**J-29. J-L1460-1470** (119 words). Fix:

```latex
Without fusion, \texttt{bias\_add} and \texttt{relu} survive as separate int8 \texttt{affine}
nodes, each with its own output scale, int32 bias table and per-channel requantization table,
as an unfused runtime would execute them. The emitted operator count rises from 7 to 12 on
\texttt{mnist\_cnn} and from 15 to 42 on \texttt{cifar\_mobilenet}. The weight arrays are
byte-identical in both builds; the bias and requantization tables grow from 408 to 1,104 and
from 9,720 to 29,040 bytes.\src{results/ABLATIONS.md}
```

**J-30. J-L590-598** (113 words, four test descriptions in one sentence). Fix:

```latex
The tests check four things. On eight seeds of forty random buffers, every strategy produces a
valid plan with peak at or above the bound, and hill-climb is never worse than greedy. A
hand-built chain with a known optimum checks all three strategies against it. Two hand-built
lifetime sets on which the strategies differ pin that they are distinct algorithms: on a
nine-buffer adversarial set greedy reaches a peak of 2096, best-fit 2272 and hill-climb the
bound of 1488; on a three-block skip-connection shape with non-power-of-two sizes, greedy and
best-fit reach 1520 against hill-climb's bound of 1184.\src{results/MILESTONE\_4.md}
```

(Round 2 N10b: these typed peaks should become macros.)

**J-31. J-L672-682** (125 words; the C file's contents in one sentence). Fix: an `itemize`
with one item per section of `model.c` (kernel header, used kernels, arena, constant tables,
per-node functions, `model_run`), and the `emit_testset` sentence after the list.

**J-32. J-L1577-1580** "because the TFLM host harness copies the input into the arena outside
its timed region while mcugrad reads the flash array directly" reads as contradicting the device
protocol (J-L1091-1092: the copy is *inside* the timer on the board). Fix: "because on the host
harness, unlike the board firmware, TFLM's input copy falls outside the timed region."

**J-33. J-L1629-1630** "The procedure for whoever holds the boards is in
\texttt{HARDWARE\_TODO.md}." Delete (stale, and a to-do file is not a reference); the runbook
belongs in the Reproducibility section as `docs/DEVICE_RUNBOOK.md`.

**J-34. J-L1630-1631** "Energy per inference ... is not measured (\EnergyRpMcugradMnistCnnUj\,
$\mu$J for \texttt{mnist\_cnn} on the RP2040)": the macro renders "[MEASURE] μJ" inside a
sentence that says energy is not measured. Delete the parenthesis.

**J-35. J-L1733-1734** "\texttt{make results} then rebuilds this document with the cells filled
and no prose changed": the prose had to change. Delete "and no prose changed".

**J-36. J-L1737-1738** "the checks found one real portability rule". Fix: "the checks exposed
one portability requirement" (4.6).

**J-37. J-L1687-1691** (re-capture on 2026-10-10): its second half ("the harness freeze rebuilds every
image once more, so the footprint macros move with it") is now past. Keep the first sentence as
one clause in Reproducibility; delete the rest (D14).

**J-38. `tab:oracles` (J-L383-392)** mixes "byte-identical", "bit-identical (max ULP 0)" and
"multipliers identical". Fix: 4.3 table body.

**J-39. J-L979-982** "a clamp of shifts above 30 ... no reported model has a shift above zero,
so the clamp had never fired": the reader trips on "above 30" vs "above zero". Fix: "every
reported model's shifts are at most zero, far below the clamp at 30, so the clamp never fired."

**J-40. J-L1071-1074** "The test set is 1000 images for MNIST and 400 for CIFAR-10, ...; verification
against the simulator still covers 1000 images and only 400 are baked into the firmware." Define
the term here, with macros:

```latex
Each firmware image embeds \HostTflmNMnistCnn\ MNIST or \HostTflmNCifarMobilenet\ CIFAR-10 test
images, the \emph{embedded test set}; 1,000 CIFAR-10 images alone would exceed the RP2040's
flash. Host verification against the simulator covers \BitexactCifarMobilenetN\ CIFAR-10 images.
```

---

## 6. Captions, tables and figures

### 6.1 Caption audit

"Columns only" = the caption explains how to read the float but not what to see in it.

| Float | Caption today | Verdict |
|---|---|---|
| Fig. 1 `fig:pipeline` | stages + checks; "only artifact that reaches the microcontroller" | good; keep (one word: "gates" → "verifies") |
| Table I `tab:scale` (L305-309) | columns only; "Logits" column undefined (the journal's J-L860 defines it); "f64/f32"; "pp" undefined | rewrite (6.2) |
| Table II `tab:quant` (L377-378) | columns only | add the takeaway (6.2) |
| Table III `tab:device` (L404-408) | 7 lines of small caps; contradicts its own Arena column | drop the table (6.5) |
| Table IV `tab:linkmap` (L413-415) | columns only | add the takeaway (6.2) |
| Table V `tab:ablations` (L454-455) | columns only; claims a planner ablation the table does not contain | drop the table (3.5(i)) |
| Table VI `tab:latency` (L546-547) | says what is *not* in it ("nothing is estimated"), not what is; does not say what `tflm` vs `tflm_ref` are, nor that `esp32` is outside the claim; "per image" is ambiguous (stack is per run) | replace (3.5(g)) |
| Fig. 2 `fig:speedup` (L507-509) | good reading instruction (log scale, dashed line); no takeaway; repository path | rewrite (6.2) |
| Journal `fig:quantlayers` (J-L1257-1260) | states the takeaway ("Every bar is inside the binomial interval") | the model to copy |
| Journal `tab:oracles` (J-L376-377) | states the point ("a disagreement is localized to one stage") | good |
| Journal `tab:ir`, `tab:planner`, `tab:scalectrl`, `tab:seeds`, `tab:bitexact`, `fig:train`, `fig:planner`, `fig:memory` | columns only | 6.2 (cut `fig:planner`, `fig:memory`) |
| Journal `tab:devmem` (J-L1380-1383) | "stack high-water mark (pending a board)" | stale; merge (4.7) |
| Journal `tab:latency` (J-L1564-1566) | "This table awaits a board" | stale; replace |

### 6.2 Ready-to-paste captions

Conference:

```latex
\caption{The mcugrad pipeline (top) and the differential check that verifies each stage
(bottom). Everything left of the board runs in one stdlib-only Python package; the emitted C99
file is the only artifact that reaches the microcontroller.}
```

```latex
\caption{float32- against float64-derived requantization multipliers on the trained
checkpoints (same int8 weights, biases and zero points; full 10,000-image test sets). Almost
every multiplier changes, yet most images keep every logit and accuracy barely moves, so argmax
or accuracy checks cannot see the divergence. Mult.\ diff: multipliers that differ; Img.\ diff:
images with any differing int8 logit; Logits: differing logit elements; Max: largest difference
(LSB); Flips: images whose predicted class changes; $\Delta$acc: float64 minus float32
accuracy, in percentage points (pp).}
```

```latex
\caption{Post-training int8 accuracy through the bit-exact simulator (full 10,000-image test
sets, seed~0, \QuantCalibN\ calibration images) and host mismatches between the generated C and
the simulator. Both weight schemes stay within the binomial interval of fp32, and the C never
disagrees with the simulator.}
```

```latex
\caption{Flash by linker-map group (KB): model constants, runtime code (kernels, interpreter),
platform (SDK, C library, harness) and embedded test set; the groups sum to the ELF total.
Runtimes are compared on M+R, model plus runtime code. The gap to TFLM is runtime code; the
model constants are of similar size. \texttt{\_nofuse} rows are the fusion ablation.}
```

```latex
\caption{On-device speedup of mcugrad: each runtime's median latency divided by mcugrad's on
the same board and model (log scale; above the dashed line mcugrad is faster). On the RP2040
mcugrad is faster than every baseline; on the ESP32-S3, TFLM-vendor (ESP-NN) and, on CIFAR-10,
onnx2c's float32 build are faster.}
```

(`tab:latency` and `tab:verdicts`: 3.5(g).)

Journal, where it differs:

```latex
% tab:ir
\caption{Graph size and agreement with eager fp32 after each pass, cumulative in pipeline order
(\ttc{fold\_const} is a no-op here and omitted). Only BatchNorm folding and fusion change any
bit, and every image keeps its eager argmax. Mismatches: output elements that differ in any bit;
max rel.\ err: over logits; argmax agree: per image. \ttc{mnist\_cnn} on \IrMnistCnnN\ MNIST and
\ttc{cifar\_mobilenet} on \IrCifarMobilenetN\ CIFAR-10 test images.}
% tab:planner
\caption{Arena peak per strategy against the LOAD lower bound, from the optimized IR of each
model. Every strategy reaches the bound on every model, the residual one included; only the
no-planner baseline (one slot per tensor) exceeds it. \ttc{hill\_climb} is the emitted plan.}
% tab:scalectrl
\caption{Untrained controls (random initialization, three seeds per architecture, first 1,000
test images), same columns as Table~\ref{tab:scale}. The controls diverge like the trained
graphs, the residual network's \ttc{add} path included. Act.: differing int8 activations, in
parts per million over every node output of the first 100 images.}
% tab:bitexact
\caption{Generated C (host build) against the bit-exact int8 simulator: no image differs in any
logit, for any model, fused or unfused. \ttc{randinit}: random-weight copy kept for kernel
coverage; \ttc{nofuse}: the same checkpoints emitted without the fusion pass.}
```

### 6.3 Table design changes (all in `bench/make_tables.py`; tables are generated)

| Table | Problem | Change |
|---|---|---|
| `linkmap.tex` | Header repeats "Model" (network) and "Model" (constants group), and "Runtime" (system) and "Runtime" (code group); rows are ordered board, then model, with `_nofuse` rows interleaved | Two-level header (below); rows grouped by board, then model, `_nofuse` rows last within each board after a `\midrule`; board and runtime labels per style sheet |
| `device_latency.tex` | Runtime-major order interleaves the three boards; `esp32` (outside the claim) sits between claimed rows; ms to two decimals while the text uses one; "Acc (\%)"; `\todo{MEASURE}` for an image that cannot link | 6.4 |
| `device.tex` | Units only in the caption; Arena not one quantity across runtimes | drop (conference), merge (journal, 4.7) |
| `device_memory.tex` | "Stack (KB)" prints 1 or 2 for 764-2,776 B; "PENDING DEVICE" for the non-linking image; three flash notions across `device.tex`, `device_memory.tex`, `linkmap.tex` | merged memory table: Arena (KB), Static RAM (KB), Stack (B), Peak RAM (KB); flash only in `linkmap.tex` |
| `ablations.tex` | Planner column is "on" in all 12 rows; `esp32` rows included; units only in caption | drop (conference); journal: remove Planner column and `esp32` rows, header "Arena (KB)", "Flash (KB)", or replace by text |
| `scale_rounding.tex` | Checkpoint ids (`cifar10-sgd-s0-nofuse`) duplicate the Fusion column and use a third naming scheme; CIFAR rows sit between MNIST seed 0 and seeds 1-2 | Columns Model / Seed / Fusion; order `mnist_cnn` s0, s1, s2, then `cifar_mobilenet`; fused before unfused |
| `quant.tex`, `quant_accuracy.tex` | `per_channel` reads as a code identifier | "per-channel", "per-tensor" |
| `planner_peaks.tex` | `cifar_resnet_tiny`; `best_fit`, `no_planner` | `resnet8`; "best-fit", "greedy", "hill-climb", "none" |
| all | model names in `\texttt` in `ir_passes.tex` only; boards lowercase; units missing in headers | `\texttt{}` model names everywhere (or none anywhere); RP2040/ESP32-S3/ESP32; units in every numeric header |

`linkmap.tex` header:

```latex
\begin{tabular}{lllrrrrr}
\toprule
 & & & \multicolumn{5}{c}{Flash by linker-map group (KB)} \\
\cmidrule(lr){4-8}
Board & System & Network & Model & Runtime & Platform & Test set & M+R \\
\midrule
```

("System" in the table only; the prose keeps "runtime" for the systems, per the style sheet.)

### 6.4 `device_latency.tex`: separate the boards, and mark the ESP32 as outside the claim

Yes to both. Board-major order with a `\midrule` between boards lets the eye compare runtimes
within a board (the comparison the claim makes); a labeled block makes the ESP32's status
visible without reading V-F. Models as column pairs halve the rows. Conference: claimed boards
only (3.5(g), macro-built), ESP32 block in the appendix. Journal (`table*`), generated:

```latex
\begin{tabular}{llrrrrrr}
\toprule
 & & \multicolumn{3}{c}{\texttt{mnist\_cnn}} & \multicolumn{3}{c}{\texttt{cifar\_mobilenet}} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Board & Runtime & Latency (ms) & Acc.\ (\%) & Peak RAM (KB) & Latency (ms) & Acc.\ (\%) & Peak RAM (KB) \\
\midrule
RP2040   & mcugrad & ... \\   % four runtimes: mcugrad, TFLM-vendor, TFLM-ref, onnx2c
\midrule
ESP32-S3 & mcugrad & ... \\
\midrule
\multicolumn{8}{l}{\emph{ESP32 (WROVER, Xtensa LX6): added after registration, outside the claim}} \\
ESP32    & mcugrad & ... \\   % onnx2c cifar_mobilenet cells: n/l (does not link)
\bottomrule
\end{tabular}
```

Generator rules: one decimal for ms (matching `\Dev*MsMedian`); `n/l` with a table note for
images that do not link, distinct from `PENDING DEVICE`; Stack (B) moves to the memory table
(it is inside Peak RAM and not comparable across boards anyway). Also emit
`\DevRunSpreadMaxPct` (the largest run-median spread over all cells; every per-cell
`\Dev*RunSpreadPct` is 0.0 today) so the caption can say "run-median spread at most
\DevRunSpreadMaxPct\% in any cell", which is what makes the "inconclusive" rule checkable by a
reader.

### 6.5 Does `tab:device` still earn its place next to `tab:linkmap`?

No. (1) Its flash column is net of the test set but still includes the platform group, which V-D
itself says "overstates the cost of a model" (L429-431); `tab:linkmap` has the right notion
(M+R). (2) Its RAM column is static RAM, while the claim is decided on peak RAM, which the new
device table carries. (3) Its Arena column is "not one quantity across runtimes" (its own
caption) and contradicts that caption for TFLM. (4) It costs ≈26 column-lines of small type. The
two facts the text needs from it (mcugrad's arena; static RAM against TFLM and onnx2c) are
already sentences in V-D. Round 2 N6 asked for one flash table; this extends it to "no
`tab:device` at all" in the conference and one merged memory table in the journal.

### 6.6 Figures

**Fig. 2 (`results/figures/latency.pdf`, `bench/make_figures.py`).** (a) Panel order is RP2040,
ESP32 (LX6), ESP32-S3: the out-of-claim board sits between the two claimed ones. Conference: two
panels (RP2040, ESP32-S3) at `\columnwidth`, ESP32 panel in the appendix; journal: three panels
with the ESP32 last and its title in grey with "(outside claim)". (b) Legend "TFLM (opt.)" is a
third name for the vendor build; use "TFLM-vendor", "TFLM-ref", "onnx2c". (c) The goldenrod
(TFLM opt.) and dark-orange (onnx2c) bars are close in hue and in greyscale; use a
colour-blind-safe set (e.g. Okabe-Ito blue / orange / grey) plus hatching on one series. (d) The
figure is set in DejaVu Sans (`pdffonts` lists it) beside Times text; set
`rcParams['font.family']='serif'` with TeX Gyre Termes/Times. (e) Drop "Generated from
results/device.csv." from the caption (it belongs in the Artifact paragraph).

**Fig. 1 (`paper/figures/pipeline.tex`).** (a) Order: the planner runs inside the emitter on the
int8 graph, so "Memory plan" goes after "Int8 quantize". (b) Check boxes should state the
criterion: "LOAD lower bound reached" is a result on these graphs, not the gate (greedy misses
LOAD on the adversarial sets of J-L593-597); "bit-exact int8 simulator" names a tool, not a
check. (c) "fp32 scales" conflicts with the paper's "float32" for scales. (d) The `\tiny` check
text is about 5 pt after `\resizebox`; `\scriptsize` still fits the 15.5 mm boxes at two lines.
Replacement node block:

```latex
  \node[io]                     (train) {Train\\(autograd,\\fp32 C kernels)};
  \node[stage, right=of train]  (ir)    {Trace to\\SSA graph IR};
  \node[stage, right=of ir]     (pass)  {Passes: fold\\const/BN, fuse,\\NHWC, DCE};
  \node[stage, right=of pass]   (quant) {Int8 quantize\\(per-channel,\\float32 scales)};
  \node[stage, right=of quant]  (plan)  {Memory plan\\(first-fit +\\hill-climb)};
  \node[stage, right=of plan]   (emit)  {Emit one\\C99 file\\(static arena)};
  \node[io, right=of emit]      (mcu)   {Build \& run\\RP2040 /\\ESP32-S3 (ESP32)};
  \foreach \a/\b in {train/ir, ir/pass, pass/quant, quant/plan, plan/emit, emit/mcu}
    \draw[arr] (\a) -- (\b);
  \node[check, below=of train]  (c1) {finite-difference\\grad checks};
  \node[check, below=of ir]     (c2) {trace = eager\\(bit-identical)};
  \node[check, below=of pass]   (c3) {argmax = eager\\after every pass};
  \node[check, below=of quant]  (c4) {multipliers =\\TFLM's; sim = C};
  \node[check, below=of plan]   (c5) {valid plan;\\peak vs.\ LOAD};
  \node[check, below=of emit]   (c6) {host C = sim =\\TFLM ref.\ logits};
  \node[check, below=of mcu]    (c7) {on-board output\\hash = host};
  \foreach \s/\c in {train/c1, ir/c2, pass/c3, quant/c4, plan/c5, emit/c6, mcu/c7}
    \draw[gate] (\c) -- (\s);
```

with `font=\scriptsize` in the `check` style. Move the `figure*` environment into the
Introduction (3.2).

---

## 7. Front matter

### 7.1 Affiliation ("TODO Affiliation", L32 and J-L40)

Use "Independent Researcher", as the author's other papers do. IEEE asks for a city and country
in the affiliation line; add them if wanted. One flag for the author only: `venues.md` asks
whether MANIT is on the ACM Open list; if this work was done as a MANIT student, some venues
expect the institution as the affiliation. Author's call.

IEEEtran (arXiv/preprint build of either version):

```latex
\author{\IEEEauthorblockN{Anirudh Sahu}
\IEEEauthorblockA{Independent Researcher\\ renudilip19@gmail.com}}
```

```latex
% journal (IEEEtran journal class)
\author{Anirudh~Sahu%
\thanks{A. Sahu is an independent researcher (e-mail: renudilip19@gmail.com).}}
```

MLSys (review build is anonymous; `mlsys2025style` is ICML-derived, so check the macro names
against the style's example file before use):

```latex
\begin{mlsysauthorlist}
\mlsysauthor{Anirudh Sahu}{ind}
\end{mlsysauthorlist}
\mlsysaffiliation{ind}{Independent Researcher}
\mlsyscorrespondingauthor{Anirudh Sahu}{renudilip19@gmail.com}
\mlsyskeywords{TinyML, microcontrollers, int8 quantization, code generation, bit-exactness}
```

ACM TECS (`acmart`, `acmsmall`): the journal source uses `IEEEtran` (J-L1) while the target is
TECS; the move to `acmart` replaces `\markboth`, `IEEEkeywords` and `\section*{Acknowledgment}`.

```latex
\documentclass[acmsmall,screen,review]{acmart}
\author{Anirudh Sahu}
\affiliation{\institution{Independent Researcher}\country{India}}
\email{renudilip19@gmail.com}
\renewcommand{\shortauthors}{A. Sahu}
```

### 7.2 Keywords

Conference (`IEEEkeywords`, L66-68) misses three of the paper's own subjects
(requantization, TFLM, differential testing):

```latex
\begin{IEEEkeywords}
TinyML, microcontrollers, deep learning compilers, int8 quantization, requantization,
TensorFlow Lite Micro, differential testing, bit-exactness
\end{IEEEkeywords}
```

Journal (TECS wants CCS concepts as well; generate the `CCSXML` block with the ACM CCS tool so
its concept ids match these descriptions):

```latex
\ccsdesc[500]{Computer systems organization~Embedded software}
\ccsdesc[500]{Software and its engineering~Compilers}
\ccsdesc[300]{Software and its engineering~Software testing and debugging}
\ccsdesc[300]{Computing methodologies~Machine learning}
\keywords{TinyML, microcontrollers, int8 quantization, requantization, code generation,
differential testing, bit-exactness, static memory planning}
```

### 7.3 Running head (J-L42)

`\markboth{Journal version, September 2026}{...}` prints "JOURNAL VERSION, SEPTEMBER 2026" on
every page (p.7 header). The date is stale and "Journal version" is not a venue. Until the move
to `acmart` (which drops `\markboth`):

```latex
\markboth{Preprint, October 2026}{Sahu: Bit-identical int8 inference on microcontrollers}
```

### 7.4 Acknowledgment and the AI-use disclosure (L602-605, J-L1758-1761)

Keep the disclosure. What `paper/notes/venues.md` records: mandatory GenAI disclosure at IEEE
TCAD (L76), an AI-use disclosure at VLSID (L44) and an "AI usage disclosure" section at JOSS
(L82); it records nothing for MLSys or TECS (UNVERIFIED; check the 2027 CFP and the ACM policy
page before submitting). From the publishers' general policies (not re-checked in this session):
IEEE asks for the disclosure in the acknowledgments section, naming the tool and where it was
used; ACM's authorship policy allows generative-AI use with disclosure, for example in the
acknowledgments (`acks` environment in `acmart`). Placement per build:

| Build | Where |
|---|---|
| IEEEtran preprint, any IEEE venue | `\section*{Acknowledgment}` as now |
| TECS (`acmart`) | `\begin{acks} ... \end{acks}` |
| MLSys review (double-blind; acknowledgments are removed, `submission_checklist.md` L85) | an unnumbered paragraph that survives anonymization, e.g. `\paragraph{Use of AI tools.}` before the references; "Claude (Anthropic)" does not identify the author. Restore it under Acknowledgments in the camera-ready |

Wording (adds the responsibility statement both publishers expect):

```latex
\section*{Acknowledgment}
The author used Claude (Anthropic), a large language model, to write and refactor code, to
orchestrate experiments and to draft and edit the text, under the author's direction. The
author reviewed all output and is responsible for the content. Every number in the paper is
produced by the repository's scripts from committed measurement files.
```

### 7.5 Other front-matter items

- `\hypersetup{pdftitle=...}` with the new title (Section 2); keep `pdfauthor` empty in the MLSys
  review build (`pdfinfo` shows no Author field today, which is right).
- The IEEEtran conference template is not the MLSys template; the conversion (owned by the other
  paper agent per `submission_checklist.md`) should carry over these front-matter fixes rather
  than the current ones.

---

## Appendix A. Macro verification

Every `\Macro` in the LaTeX blocks of this report was checked against
`paper/tables/numbers.tex` at `eb496ff`; the list and values are below. Two macros are
*proposed* and do not exist yet: `\DevRunSpreadMaxPct` (6.4) and
`\DevLatRatioRpTflmMin`/`\DevLatRatioRpTflmMax` (1.4, optional).


```text
\ArenaNoPlannerCifarMobilenet=66,688   \ArenaNoPlannerMnistCnn=13,328
\BitexactCifarMobilenetN=1,000   \BitexactMnistCnnN=1,000
\CodegenCifarMobilenetIntAcc=82.90   \CodegenCifarMobilenetNofuseAccDrop=0.20
\CodegenCifarMobilenetNofuseArenaPct=60.0   \CodegenMnistCnnNofuseAccDrop=0.10
\CodegenMnistCnnNofuseArenaPct=60.0   \CodegenMnistCnnNofuseN=1,000
\DevClaimEspCifarMobilenetA=holds   \DevClaimEspCifarMobilenetF=holds
\DevClaimEspCifarMobilenetL=holds   \DevClaimEspCifarMobilenetR=holds
\DevClaimEspMnistCnnA=holds   \DevClaimEspMnistCnnF=holds
\DevClaimEspMnistCnnL=holds   \DevClaimEspMnistCnnR=holds
\DevClaimLegsHolds=16   \DevClaimLegsInconclusive=0
\DevClaimLegsPending=0   \DevClaimLegsRefuted=0
\DevClaimOverall=holds   \DevClaimRpCifarMobilenetA=holds
\DevClaimRpCifarMobilenetF=holds   \DevClaimRpCifarMobilenetL=holds
\DevClaimRpCifarMobilenetR=holds   \DevClaimRpMnistCnnA=holds
\DevClaimRpMnistCnnF=holds   \DevClaimRpMnistCnnL=holds
\DevClaimRpMnistCnnR=holds   \DevEspMcugradCifarMobilenetMsMedian=99.7
\DevEspMcugradMnistCnnMsMedian=14.4   \DevEspOnnxTwocCifarMobilenetMsMedian=85.2
\DevEspOnnxTwocMnistCnnMsMedian=16.3   \DevEspTflmCifarMobilenetMsMedian=25.9
\DevEspTflmMnistCnnMsMedian=6.7   \DevEspTflmRefCifarMobilenetMsMedian=858.7
\DevEspTflmRefMnistCnnMsMedian=144.9   \DevLatRatioEspOnnxTwocCifarMobilenet=0.85
\DevLatRatioEspOnnxTwocMnistCnn=1.13   \DevLatRatioEspTflmCifarMobilenet=0.26
\DevLatRatioEspTflmMnistCnn=0.47   \DevLatRatioEspTflmRefCifarMobilenet=8.61
\DevLatRatioEspTflmRefMnistCnn=10.07   \DevLatRatioRpOnnxTwocCifarMobilenet=13.81
\DevLatRatioRpOnnxTwocMnistCnn=12.76   \DevLatRatioRpTflmCifarMobilenet=1.20
\DevLatRatioRpTflmMnistCnn=1.43   \DevLatRatioRpTflmRefCifarMobilenet=3.28
\DevLatRatioRpTflmRefMnistCnn=3.94   \DevPeakRamEspMcugradCifarMobilenet=38
\DevPeakRamEspMcugradMnistCnn=31   \DevPeakRamEspOnnxTwocCifarMobilenet=211
\DevPeakRamEspOnnxTwocMnistCnn=103   \DevPeakRamEspTflmCifarMobilenet=116
\DevPeakRamEspTflmMnistCnn=71   \DevPeakRamEspTflmRefCifarMobilenet=115
\DevPeakRamEspTflmRefMnistCnn=70   \DevPeakRamRpMcugradCifarMobilenet=32
\DevPeakRamRpMcugradMnistCnn=24   \DevPeakRamRpOnnxTwocCifarMobilenet=204
\DevPeakRamRpOnnxTwocMnistCnn=96   \DevPeakRamRpTflmCifarMobilenet=111
\DevPeakRamRpTflmMnistCnn=67   \DevPeakRamRpTflmRefCifarMobilenet=111
\DevPeakRamRpTflmRefMnistCnn=66   \DevRpMcugradCifarMobilenetMsMedian=179.5
\DevRpMcugradCifarMobilenetNofuseMsMedian=255.2   \DevRpMcugradMnistCnnMsMedian=30.0
\DevRpMcugradMnistCnnNofuseMsMedian=41.5   \DevRpOnnxTwocCifarMobilenetMsMedian=2480.1
\DevRpOnnxTwocMnistCnnMsMedian=383.4   \DevRpTflmCifarMobilenetMsMedian=215.6
\DevRpTflmMnistCnnMsMedian=42.8   \DevRpTflmRefCifarMobilenetMsMedian=588.7
\DevRpTflmRefMnistCnnMsMedian=118.3   \EmuArmRatioCifarMobilenet=3.05
\EmuArmRatioMnistCnn=3.64   \EmuRuns=12
\EmuXtRatioCifarMobilenet=7.49   \EmuXtRatioMnistCnn=8.41
\EnergyRpMcugradMnistCnnUj=[MEASURE]   \HostTflmNCifarMobilenet=400
\HostTflmNMnistCnn=1,000   \IrCifarMobilenetN=100
\IrMnistCnnN=1,000   \LinkmapRpMcugradCifarMobilenetModelRuntimeKb=61
\LinkmapRpMcugradCifarMobilenetNofuseModelRuntimeKb=85   \LinkmapRpMcugradMnistCnnModelRuntimeKb=15
\LinkmapRpMcugradMnistCnnNofuseModelRuntimeKb=17   \LinkmapRpOnnxTwocCifarMobilenetModelRuntimeKb=65
\LinkmapRpOnnxTwocMnistCnnModelRuntimeKb=18   \LinkmapRpTflmMnistCnnModelRuntimeKb=93
\ParamsCifarResnetTiny=78,042   \PlannerSavingPctCifarMobilenet=69.3
\PlannerSavingPctCifarResnetTiny=57.2   \PlannerSavingPctMnistCnn=41.2
\QuantCalibN=512   \ScaleRndAllBiasDiff=0
\ScaleRndAllModels=26   \ScaleRndAllWeightsDiff=2
\ScaleRndAllZpDiff=0   \ScaleRndCifarOneZeroSgdSZeroArgmaxFlips=2
\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff=32   \ScaleRndCifarOneZeroSgdSZeroNImages=10,000
\ScaleRndRandinitModels=18   \ScaleRndTrainedMultsDiffPct=99.1
\StaticRamRpOnnxTwocCifarMobilenet=203   \StaticRamRpOnnxTwocMnistCnn=95
\StaticRamRpTflmMnistCnnTightArena=28   \TrainCifarOneZeroResnetSgdSZeroBestVal=86.11
```

Non-macro tokens the check skipped: `\Delta` (math), and `\\` line breaks followed by
RP2040/ESP32-S3/SSA/NHWC/TFLM inside the TikZ node text.

