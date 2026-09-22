# Literature notes: memory planner (Topic A) and int8 PTQ (Topic B)

Scope: Sec. Memory Planner, Int8 Quantization, Graph IR, Related Work, Results/planner,
Results/quant, Ablations, Limitations of `paper/main.tex`. Every reference below was checked
against arXiv / ACM DL / proceedings pages on 2026-09-22 unless marked UNVERIFIED. Nothing in
`main.tex` or `refs.bib` was edited.

Verification method: arXiv abstract pages, ACM DL / MLR / NeurIPS / CVF proceedings pages,
dblp, and `pdftotext` on the arXiv PDFs of Pisarchyk-Lee, Krishnamoorthi, MCUNet, TFLM and
MLPerf Tiny (quoted lines below come from those extractions).

---

## Topic A: static memory planning

### What the literature actually says

**The problem.** Assigning offsets to buffers with fixed lifetimes in one arena is offline
dynamic storage allocation (DSA), equivalently strip packing with fixed x-intervals. It is
NP-complete (Garey and Johnson, problem SR2; see also Chrobak-Slusarek 1988, which links the
packing view to DSA). *Note: the Garey-Johnson SR2 citation was not re-verified from a copy of
the book; it is standard but marked UNVERIFIED here.*

**The lower bound.** The quantity the paper calls "the maximum over time of the sum of live,
alignment-rounded sizes" is exactly the *LOAD* of Buchsbaum et al. (STOC 2003) and exactly
Pisarchyk-Lee Sec. 5.1: "the lower bound for Offset Calculation is equal to the maximum among
all operator breadths. The lower bound cannot be always achieved, but our methods achieve the
lower bound in most cases." So the bound is not new; the paper should say so and cite both.

**When is the bound attainable, and does greedy hit it?**
- Buchsbaum et al. 2003: OPT = LOAD + O((h_max/LOAD)^{1/7}) LOAD, i.e. OPT/LOAD -> 1 only when
  every buffer is small relative to the load. When a single buffer is a large fraction of the
  load (the MCU case: two or three tensors alive at once), the bound is *not* guaranteed
  achievable in general, but it is trivially achievable for the specific structure below.
- Gergov 1999 (SODA): 3-approximation for offline DSA; Buchsbaum et al. improve to 2+eps.
  These are the best known worst-case guarantees for *any* polynomial heuristic; first-fit and
  best-fit-decreasing carry no better guarantee.
- First-fit on interval graphs: Kierstead 1988 proved FF uses <= 40 omega colours (implying a
  constant-ratio DSA algorithm via Chrobak-Slusarek); Kierstead-Smith-Trotter 2016 show the
  ratio is >= 5. So size-descending first-fit can be a constant factor above LOAD on
  adversarial lifetimes; its optimality on the two graphs here is a property of the graphs.
- Pisarchyk-Lee 2020 (Table 2, six fp32 mobile CNNs): Greedy-by-Size for Offset Calculation
  "achieves the theoretical lower bound on all selected neural networks, except DeepLab, where
  it still falls within 8%". This is the closest published analogue to the paper's finding and
  is the honest positioning: on straight-line CNNs, greedy-by-size reaches the bound; branchy
  graphs (DeepLab, Inception, MobileNet-v2 in the Shared-Objects setting, "within 16%") open a
  gap.
- Ahn et al. MLSys 2020 (SERENITY): on irregularly wired NAS/random-wired graphs the *schedule*
  (topological order) dominates; dynamic programming over orderings gives 1.68x lower peak
  than TFLite. mcugrad fixes the topological order before planning, so this is the dimension
  it does not explore. HMCOS (DAC 2022) scales the same idea hierarchically. Liberis-Lane 2019
  is the MCU-specific instance (operator reordering of TFLite models to fit 512 KB).
- Exact methods: MODeL / OLLA (Steiner et al., ICML 2023 / arXiv 2022) solve joint
  scheduling+placement as an ILP in seconds for training graphs; TelaMalloc (ASPLOS 2023)
  and MiniMalloc (ASPLOS 2023, Moffitt) are production allocators that fall back to solvers or
  canonical-form DFS when heuristics fail; idealloc (Lamprakos et al., arXiv 2025) targets
  million-buffer instances. None of these is needed when the heuristic already meets LOAD,
  which is what the paper should say.
- Beyond placement: MCUNet's TinyEngine (NeurIPS 2020) in-place depthwise convolution
  ("reduces the measured memory usage by 1.6x"), MCUNetV2 patch-based inference ("4-8x" peak
  reduction), fused depthwise tiling (Stahl et al. 2023), vMCU (Zheng et al. 2024, segment-level
  overlap of input/output). All of these lower the *bound itself* by changing the operator
  semantics; a placement planner cannot. This is the correct framing of "nothing for best-fit or
  hill-climbing to improve here".
- Hill-climb over placement order is not novel: TVM USMP ships `tir.usmp.algo.hill_climb`
  (merged 2022-01-14, PR #9704). Cite as a software artefact or drop the implication of
  novelty.

**TFLM's planner.** The TFLM paper (David et al. 2021, Sec. 4.4.2) describes its planner as
"a first-fit decreasing algorithm (Garey et al., 1972) ... sorting the list in descending order
by size; and placing each allocation in the first sufficiently large gap, or at the end of the
buffer". Pisarchyk-Lee's *Greedy by Size for Offset Calculation* (Algorithm 3, lines 13-17)
picks the *smallest* gap that fits, i.e. best-fit decreasing, not first-fit. So:

> **Correction needed.** `main.tex` Related Work says TFLM's GreedyMemoryPlanner "follows the
> greedy-by-size strategy analysed by Pisarchyk and Lee". Strictly, TFLM = size-descending
> first-fit (its own paper cites Garey 1972), while Pisarchyk-Lee's Algorithm 3 = size-descending
> best-fit. mcugrad's "greedy" matches TFLM; mcugrad's "best-fit" matches Pisarchyk-Lee. Both
> are size-descending, which is what the acknowledgement in Pisarchyk-Lee ("the TFLite team for
> adopting our strategies") refers to. Reword to: "TFLM's planner is size-descending first-fit
> [david2021tflm]; Pisarchyk and Lee [pisarchyk2020efficient] analyse the size-descending family
> (first-fit, best-fit, breadth-first) against the same lower bound."

### Sentence-level audit of `main.tex` (Topic A)

| Sentence (Sec.) | Status | Action |
|---|---|---|
| "Liveness analysis assigns each intermediate tensor an interval ... Buffers whose intervals overlap must not share addresses." (Planner) | Supported, standard | cite pisarchyk2020efficient ("Tensor Usage Record") |
| "greedy: size-descending first-fit, the heuristic of TFLM's greedy planner" (Planner) | Supported | cite david2021tflm Sec. 4.4.2 directly, not Pisarchyk |
| "best-fit: ... the free gap with the least slack" (Planner) | Supported; this *is* Pisarchyk-Lee Alg. 3 | cite pisarchyk2020efficient |
| "hill-climb: random swaps of the placement order ..." (Planner) | Supported as a method; not novel | cite tvm USMP hill_climb (software) or say "as in TVM's USMP" |
| "The lower bound is the maximum over time of the sum of live, alignment-rounded sizes." (Planner) | Supported; needs citation | cite buchsbaum2003opt (LOAD) and pisarchyk2020efficient Sec. 5.1 |
| "All three strategies reach the liveness lower bound on both models" (Results/planner) | Supported by results/planner.csv; consistent with Pisarchyk Table 2 | add "as Pisarchyk and Lee observe for straight-line mobile CNNs [..]" |
| "the bound is attained by any sane placement" (Results/planner) | Overstated. Only true when at most two buffers are live at once and the largest adjacent pair sets the bound (MILESTONE_4.md says exactly this). Size-descending first-fit is provably up to 5x omega on adversarial interval graphs. | Replace "any sane placement" with "any size-descending placement, since at most two tensors are live at any op (MILESTONE_4)". Cite kierstead1988 / kierstead2016 for the general failure. |
| "The planner section therefore serves as a correctness check ... rather than as an optimization result" (Results/planner) | Good, honest. | Add one sentence: gaps appear on branchy graphs (Pisarchyk DeepLab 8%; SERENITY 1.68x on NAS graphs) and are closed by scheduling or ILP, both out of scope. |
| Related Work: "its GreedyMemoryPlanner follows the greedy-by-size strategy analysed by Pisarchyk and Lee" | Slightly wrong (first-fit vs best-fit; see above) | reword as proposed |
| Related Work: TinyEngine/MCUNet "co-design the network and a code-generating runtime" | Supported; but the memory-relevant contributions (in-place depthwise, patch inference) are not mentioned | add half a sentence; these lower the bound, the planner cannot |
| Ablations: "Planner off places every tensor in its own 16-byte-aligned slot" | Supported (ABLATIONS.md) | none |
| Limitations | Add: fixed topological order; no operator reordering (SERENITY/HMCOS/Liberis-Lane) and no in-place/patch tricks; on graphs with skip connections the greedy/LOAD gap is nonzero in the literature. | cite ahn2020ordering, liberis2019reordering |

---

## Topic B: post-training int8 quantization

### What the literature actually says

**Scheme.** Asymmetric per-tensor int8 activations + symmetric per-channel int8 weights (zp 0,
range [-127,127]) + int32 bias at s_x*s_w,c is exactly the TFLite/LiteRT 8-bit spec (Google,
`quantization_spec`), which descends from gemmlowp/Jacob et al. 2018 and Krishnamoorthi 2018's
recommendation #1/#7 ("per-channel quantization of weights and per-layer quantization of
activations"). Supported; the paper's citations are right.

**Requantization.** Jacob 2018 Sec. 2.2: the real multiplier M = s_x s_w / s_y is in (0,1) and
is written M = 2^-n M_0 with M_0 in [0.5,1) as an int32 fixed-point value; gemmlowp
`fixedpoint.h` names the two primitives `SaturatingRoundingDoublingHighMul` ("(a*b)/2^31
rounded to nearest; -1*-1 saturated"; "equivalent to VQRDMULH") and `RoundingDivideByPOT`
("correctly-rounded-to-nearest division by a power-of-two"). QUANT.md's SRDHM/RDBPOT are
these. Cite jacob2018quantization + gemmlowp (misc).

**BatchNorm folding.** Ioffe-Szegedy 2015 defines BN; the *folding* formulas
w' = w*gamma/sqrt(sigma^2+eps), b' = beta + (b-mu)*gamma/sqrt(...) are Jacob 2018 Sec. 3.2
(Eq. 8-9 style) and Krishnamoorthi 2018 Sec. 3.2.2 Eq. 20-21 ("we fold the batch
normalization into the weights"). The IR section cites only Ioffe; add Jacob/Krishnamoorthi.

**Per-channel vs per-tensor evidence.** Krishnamoorthi Table 3 (ImageNet top-1, 8-bit PTQ,
per-layer activations): MobileNet-v1 1.0-224 asymmetric per-layer **0.001**, symmetric
per-channel **0.591**, asymmetric per-channel **0.703**, float 0.709; MobileNet-v2 per-layer
0.001 vs per-channel 0.698; ResNet-v1-50 0.75/0.751/0.751/0.752. His explanation (Sec. 3.1,
obs. 5): "Weight quantization at the granularity of a layer causes large accuracy drops
primarily due to batch normalization, which causes extreme variation in dynamic range across
convolution kernels in a single layer" (Appendix A). Sheng et al. 2018 independently diagnose
the depthwise layers: "the min and max values used for weights quantization are taken
collectively from all channels. An outlier in one channel may cause a huge quantization loss
for the whole model due to an enlarged data range", and fix it architecturally (remove BN/ReLU6
between depthwise and pointwise). Nagel et al. 2019 (DFQ) fix it by cross-layer range
equalization plus bias correction.

**Why mcugrad's per-tensor result does not reproduce the collapse.** Every published collapse
is on ImageNet-scale MobileNets (1.0x width, 1024 channels, BN gamma spread over orders of
magnitude, ReLU6). The paper's cifar_mobilenet is 16-128 channels, ReLU, 40 epochs on CIFAR-10,
1000 test images with binomial SE 1.2 pp (MILESTONE_5.md). Krishnamoorthi's own Table 3 shows
per-layer is *lossless* on ResNets and Inception, i.e. the effect is architecture- and
scale-dependent, not universal. The paper's sentence "the expectation that per-channel scales
would matter for the depthwise convolutions is not borne out at this size" is supported and
should cite Krishnamoorthi Table 3 + Sheng 2018 for the expectation and state the width /
sample-size caveat explicitly. Do **not** claim per-tensor "loses nothing" as a general result;
say "on this checkpoint, within single-seed noise".

**Calibration.** Global min/max on 512 training images is the baseline in Krishnamoorthi
(Sec. 3.1) and Jacob 2018. Alternatives with published gains: KL/entropy (Migacz, GTC 2017,
TensorRT), percentile and MSE (Wu et al. 2020 NVIDIA evaluate max/entropy/percentile/MSE
across many nets), ACIQ analytic clipping and bias correction (Banner et al., NeurIPS 2019),
AdaRound (Nagel et al., ICML 2020: rounding-to-nearest is suboptimal; 4-bit ResNet within 1%),
and the Nagel 2021 white paper's standard PTQ pipeline (CLE -> bias correction -> range
setting -> AdaRound). mcugrad uses none of these; the Limitations section should say so and
cite them as the obvious next step if a larger model ever shows a drop.

**Softmax.** The paper uses a 16-bit exp LUT. TFLite's int8 reference softmax uses gemmlowp
fixed-point `exp_on_negative_values` (Jacob 2018 lineage), not a LUT; I-BERT (Kim et al.,
ICML 2021) uses a second-order polynomial. I found no citable paper that introduces the
256-entry-LUT-of-exp trick for int8 softmax; CMSIS-NN's `arm_softmax_s8` is the closest
artefact but I did not verify its internals. Mark the LUT as an implementation choice with no
citation, or cite CMSIS-NN as "a lookup/fixed-point variant" (UNVERIFIED which).

**Small-CNN int8 baselines on MCUs.**
- CMSIS-NN (Lai et al. 2018): 3-conv+1-FC CIFAR-10 CNN, 8-bit, **79.9%** top-1 on Cortex-M7
  at 216 MHz, 99.1 ms/image. Closest published number to mcugrad's cifar_mobilenet 82.9%
  (1000 images) / 83.34% fp32; different architecture, so compare only qualitatively.
- MLPerf Tiny (Banbury et al., NeurIPS 2021 D&B): image classification = ResNet-8 (96 KB)
  on CIFAR-10, quality target **85%** top-1; KWS = DS-CNN (52.5 KB), 90%.
- I found **no** peer-reviewed int8-on-MCU MNIST accuracy number worth citing; MNIST numbers in
  the TFLM repo are tutorials, not papers. Keep MNIST as an internal sanity check (98.69% vs
  98.70% is consistent with Krishnamoorthi's "activations can be quantized to 8-bits with
  almost no loss").
- Survey covering MCU quantization practice 2020-2025: Abushahla et al., arXiv 2508.15008
  (2025); useful as a single related-work pointer, no new numbers verified from it.

### Sentence-level audit of `main.tex` (Topic B)

| Sentence (Sec.) | Status | Action |
|---|---|---|
| "asymmetric per-tensor int8 affine quantization for activations (TFLite's int8 scheme) and symmetric per-channel ... weights [krishnamoorthi, jacob]" (Quant) | Supported | add tflite quantization spec (misc) |
| "Scales come from a calibration set of n training images" (Quant) | Supported; global min/max is the baseline method | say "global min/max" explicitly; cite krishnamoorthi2018 Sec. 3.1; mention KL/MSE/percentile alternatives exist (migacz2017, wu2020) |
| "Biases are int32 at scale s_x s_{w,c}" (Quant) | Supported | jacob2018 Sec. 2.4 |
| "requantization uses a fixed-point multiply and rounding shift" (Quant) | Supported | jacob2018 Sec. 2.2 + gemmlowp; name SRDHM/RDBPOT once |
| "softmax uses a 16-bit exponential lookup table" (Quant) | Implementation choice; no source | leave uncited or cite CMSIS-NN as related (UNVERIFIED) |
| "BatchNorm folding [ioffe2015]" with formulas (IR) | Formula is from Jacob/Krishnamoorthi, not Ioffe | cite ioffe2015 for BN and jacob2018 / krishnamoorthi2018 Sec. 3.2.2 for folding |
| "per-channel weights give X vs Y in fp32; per-tensor Z. Both differ from fp32 by a single test image" (Results/quant, MNIST) | Supported by results/quant.csv | consistent with krishnamoorthi obs. 2; cite |
| "the expectation that per-channel scales would matter for the depthwise convolutions is not borne out at this size" (Results/quant) | Supported, but the *expectation* needs its citations | cite krishnamoorthi2018 Table 3 (MobileNet-v1 0.001 vs 0.703) and sheng2018 |
| "on this checkpoint per-tensor weights lose nothing" (Results/quant) | Borderline: 0 images on n=1000, SE 1.2 pp | keep "on this checkpoint"; add "n=1000, single seed" inline, as MILESTONE_5 does |
| "Fig. quant attributes the drop per layer by rounding only that layer's weights" (Results/quant) | Supported; method is the weight-only ablation of Krishnamoorthi Table 2 / Nagel 2021 "per-layer sensitivity" | cite krishnamoorthi2018 (weight-only PTQ) |
| Limitations: "every accuracy is from a single seed" | Good | add "no clipping-based calibration, bias correction or AdaRound [banner2019, nagel2019dfq, nagel2020adaround]; these are the standard remedies if a larger model shows a drop" |
| Related Work: "quantization [jacob, krishnamoorthi]" | Fine | optionally add gholami2021survey / nagel2021whitepaper as surveys |

---

## Citation table

| Key | Reference | Key result (verified) | Cite at |
|---|---|---|---|
| pisarchyk2020efficient (exists) | Pisarchyk & Lee, arXiv 2001.03288, MLSys 2020 workshop on Resource-Constrained ML | LB = max operator breadth (Sec. 5.1); Greedy-by-Size (best-fit) hits LB on 5/6 mobile CNNs, within 8% on DeepLab; up to 11% better than prior work | Planner (LB, best-fit), Results/planner, Related Work (reworded) |
| david2021tflm (exists) | David et al., MLSys 3, 2021 | Planner = "first-fit decreasing ... first sufficiently large gap"; offline-planned allocation option | Planner (greedy), Related Work |
| buchsbaum2003opt | Buchsbaum, Karloff, Kenyon, Reingold, Thorup, STOC 2003, pp. 556-564; SICOMP 2004 | LOAD lower bound; OPT = LOAD + O((h_max/LOAD)^{1/7}) LOAD; 2+eps approx for DSA | Planner (LB definition) |
| gergov1999dsa | Gergov, SODA 1999, pp. 907-908 | first O(n log n) 3-approx for offline DSA | Planner or Limitations (NP-hardness / no better guarantee for greedy) |
| kierstead1988firstfit | Kierstead, SIAM J. Discrete Math 1(4):526-530, 1988 | First-fit on interval graphs <= 40 omega (constant-ratio DSA) | Results/planner: greedy is not optimal in general |
| kierstead2016firstfit | Kierstead, Smith, Trotter, Eur. J. Comb. 51:236-254, 2016 | First-fit ratio on interval graphs >= 5 | same |
| chrobak1988packing | Chrobak & Slusarek, RAIRO ITA 22(4):487-499, 1988 | packing-with-fixed-x view of DSA; first-fit ratio >= 4.4 | optional, with kierstead |
| ahn2020ordering | Ahn, Lee, Lin, Cheng, Hou, Esmaeilzadeh, MLSys 2, pp. 44-57, 2020 (arXiv 2003.02369) | SERENITY: DP over schedules, 1.68x (1.86x with rewriting) lower peak vs TFLite on irregular graphs | Related Work, Limitations (fixed order) |
| wang2022hmcos | Wang, Wan, Chen, Lin, Jiang, Qiao, DAC 2022, DOI 10.1145/3489517.3530472 | hierarchical memory-constrained operator scheduling of NAS nets | Related Work (one clause) |
| liberis2019reordering | Liberis & Lane, arXiv 1910.05110, 2019 | operator reordering of TFLite models fits a CNN into 512 KB SRAM | Limitations |
| lin2020mcunet (exists) | MCUNet NeurIPS 2020 | in-place depthwise conv "reduces the measured memory usage by 1.6x"; code generation vs interpretation | Related Work (memory-lowering tricks planner cannot do) |
| lin2021mcunetv2 (exists) | MCUNetV2 NeurIPS 2021 | patch-based inference 4-8x peak reduction | same |
| stahl2023fdt | Stahl, Mueller-Gritschneder, Schlichtmann, tinyML Research Symp. 2023, arXiv 2303.17878 | fused depthwise tiling, 76.2% / 18.1% memory reduction | optional |
| zheng2024vmcu | Zheng, Chen, Li, Ye, Ceze, Liang, arXiv 2406.06542, 2024 (MLSys 2024 UNVERIFIED venue) | segment-level in/out overlap, 12-49.5% RAM reduction per layer on Cortex-M4/M7 | optional |
| jain2020checkmate | Jain, Jain, Nrusimha, Gholami, Abbeel, Keutzer, Stoica, Gonzalez, MLSys 2020 (arXiv 1910.02653) | optimal rematerialization via MILP (training) | Related Work only if rematerialization is mentioned; otherwise omit |
| steiner2023model | Steiner, Elhoushi, Kahn, Hegarty, ICML 2023 (PMLR 202); precursor OLLA arXiv 2210.12924 | joint ILP for lifetime + location, ~30% less memory, seconds | Related Work: exact methods exist; unnecessary when LB is met |
| maas2023telamalloc | Maas, Beaugnon, Chauhan, Ilbeyi, ASPLOS 2023, DOI 10.1145/3567955.3567961 | heuristic + solver fallback for on-chip buffer allocation (Pixel 6 TPU) | same |
| moffitt2023minimalloc | Moffitt, ASPLOS 2023 (vol. 4), DOI 10.1145/3623278.3624752 | canonical-solution DFS exact allocator | same |
| lamprakos2025idealloc | Lamprakos, Xanthopoulos, Katsaragakis, Xydis, Soudris, Catthoor, arXiv 2504.04874, 2025 (submitted to TOPLAS) | DSA at million-buffer scale; heuristics vs exact framing | optional |
| tvm-usmp-hillclimb | Apache TVM PR #9704, merged 2022-01-14 | `tir.usmp.algo.hill_climb` | Planner (hill-climb precedent) |
| jacob2018quantization (exists) | CVPR 2018 pp. 2704-2713, arXiv 1712.05877 | integer-only inference; M = 2^-n M_0 requant; BN folding; int32 bias | Quant, IR (folding) |
| krishnamoorthi2018quantizing (exists) | arXiv 1806.08342 | Table 3 per-layer vs per-channel; BN causes per-layer collapse; folding Eq. 20-21 | Quant, Results/quant, IR |
| tflite-quant-spec | Google, "LiteRT 8-bit quantization specification" (web) | int8 weights [-127,127] zp 0 per-axis; activations [-128,127] per-tensor | Quant |
| gemmlowp | Google gemmlowp `doc/quantization.md`, `fixedpoint/fixedpoint.h` | SRDHM / RDBPOT semantics | Quant (requant) |
| nagel2021whitepaper | Nagel, Fournarakis, Amjad, Bondarenko, van Baalen, Blankevoort, arXiv 2106.08295 | standard PTQ pipeline; per-layer sensitivity method | Related Work / Limitations |
| gholami2021survey | Gholami, Kim, Dong, Yao, Mahoney, Keutzer, arXiv 2103.13630 | survey | Related Work |
| nagel2020adaround | Nagel, Amjad, van Baalen, Louizos, Blankevoort, ICML 2020, PMLR 119 (arXiv 2004.10568) | rounding-to-nearest suboptimal; 4-bit within 1% | Limitations |
| nagel2019dfq | Nagel, van Baalen, Blankevoort, Welling, ICCV 2019 pp. 1325-1334 | cross-layer equalization + bias correction rescue per-tensor MobileNet | Results/quant (why per-tensor fails elsewhere), Limitations |
| banner2019post | Banner, Nahshan, Soudry, NeurIPS 2019 | ACIQ clipping, per-channel bit allocation, bias correction | Limitations |
| migacz2017tensorrt | Migacz, "8-bit Inference with TensorRT", GTC 2017 (slides) | KL-divergence calibration | Quant (calibration alternatives) |
| wu2020integer | Wu, Judd, Zhang, Isaev, Micikevicius, arXiv 2004.09602 | max/entropy/percentile/MSE calibration compared; int8 within 1% on all nets incl. MobileNet | Quant (calibration) |
| sheng2018quantfriendly | Sheng, Feng, Zhuo, Zhang, Shen, Aleksic, EMC2 2018, arXiv 1803.08607 | depthwise per-tensor range collapse; outlier channel explanation | Results/quant |
| kim2021ibert | Kim, Gholami, Yao, Mahoney, Keutzer, ICML 2021 (arXiv 2101.01321) | integer-only softmax via polynomial | Quant (softmax, as contrast) optional |
| lai2018cmsisnn (exists) | arXiv 1801.06601 | CIFAR-10 8-bit CNN 79.9% on Cortex-M7 | Results/quant baseline |
| banbury2021mlperftiny | Banbury et al. (22 authors), NeurIPS 2021 Datasets & Benchmarks, arXiv 2106.07597 | IC = ResNet-8 on CIFAR-10, 85% target | Setup / Results/quant baseline |
| abushahla2025survey | Abushahla, Varam, Panopio, AlHajri, arXiv 2508.15008, 2025 | MCU quantization survey | Related Work optional |

Omitted as unverifiable or not on point: "Memory Planning for DNNs" (Levental 2022) is about
allocator latency, not offset planning; Sekiyama 2018 (arXiv 1804.10001, strip-packing
best-fit) is cited by Pisarchyk and could be added if best-fit needs a second source;
Garey-Johnson SR2 UNVERIFIED (book, not fetched).

---

## BibTeX (style of refs.bib)

```bibtex
@inproceedings{buchsbaum2003opt,
  title     = {{OPT} versus {LOAD} in Dynamic Storage Allocation},
  author    = {Buchsbaum, Adam L. and Karloff, Howard and Kenyon, Claire and Reingold, Nick and Thorup, Mikkel},
  booktitle = {Proceedings of the 35th Annual ACM Symposium on Theory of Computing (STOC)},
  pages     = {556--564},
  year      = {2003},
  doi       = {10.1145/780542.780624}
}
@inproceedings{gergov1999dsa,
  title     = {Algorithms for Compile-Time Memory Optimization},
  author    = {Gergov, Jordan},
  booktitle = {Proceedings of the 10th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)},
  pages     = {907--908},
  year      = {1999}
}
@article{kierstead1988firstfit,
  title   = {The Linearity of First-Fit Coloring of Interval Graphs},
  author  = {Kierstead, Henry A.},
  journal = {SIAM Journal on Discrete Mathematics},
  volume  = {1},
  number  = {4},
  pages   = {526--530},
  year    = {1988}
}
@article{kierstead2016firstfit,
  title   = {First-Fit Coloring on Interval Graphs Has Performance Ratio at Least 5},
  author  = {Kierstead, Henry A. and Smith, David A. and Trotter, William T.},
  journal = {European Journal of Combinatorics},
  volume  = {51},
  pages   = {236--254},
  year    = {2016}
}
@article{chrobak1988packing,
  title   = {On Some Packing Problem Related to Dynamic Storage Allocation},
  author  = {Chrobak, Marek and {\'S}lusarek, Maciej},
  journal = {RAIRO -- Theoretical Informatics and Applications},
  volume  = {22},
  number  = {4},
  pages   = {487--499},
  year    = {1988}
}
@inproceedings{ahn2020ordering,
  title     = {Ordering Chaos: Memory-Aware Scheduling of Irregularly Wired Neural Networks for Edge Devices},
  author    = {Ahn, Byung Hoon and Lee, Jinwon and Lin, Jamie Menjay and Cheng, Hsin-Pai and Hou, Jilei and Esmaeilzadeh, Hadi},
  booktitle = {Proceedings of Machine Learning and Systems},
  volume    = {2},
  pages     = {44--57},
  year      = {2020}
}
@inproceedings{wang2022hmcos,
  title     = {Hierarchical Memory-Constrained Operator Scheduling of Neural Architecture Search Networks},
  author    = {Wang, Zihan and Wan, Chengcheng and Chen, Yuting and Lin, Ziyi and Jiang, He and Qiao, Lei},
  booktitle = {Proceedings of the 59th ACM/IEEE Design Automation Conference (DAC)},
  year      = {2022},
  doi       = {10.1145/3489517.3530472}
}
@article{liberis2019reordering,
  title   = {Neural Networks on Microcontrollers: Saving Memory at Inference via Operator Reordering},
  author  = {Liberis, Edgar and Lane, Nicholas D.},
  journal = {arXiv preprint arXiv:1910.05110},
  year    = {2019}
}
@inproceedings{jain2020checkmate,
  title     = {Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization},
  author    = {Jain, Paras and Jain, Ajay and Nrusimha, Aniruddha and Gholami, Amir and Abbeel, Pieter and Keutzer, Kurt and Stoica, Ion and Gonzalez, Joseph E.},
  booktitle = {Proceedings of Machine Learning and Systems},
  volume    = {2},
  year      = {2020}
}
@inproceedings{steiner2023model,
  title     = {{MODeL}: Memory Optimizations for Deep Learning},
  author    = {Steiner, Benoit and Elhoushi, Mostafa and Kahn, Jacob and Hegarty, James},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {202},
  year      = {2023}
}
@inproceedings{maas2023telamalloc,
  title     = {{TelaMalloc}: Efficient On-Chip Memory Allocation for Production Machine Learning Accelerators},
  author    = {Maas, Martin and Beaugnon, Ulysse and Chauhan, Arun and Ilbeyi, Berkin},
  booktitle = {Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), Volume 1},
  year      = {2023},
  doi       = {10.1145/3567955.3567961}
}
@inproceedings{moffitt2023minimalloc,
  title     = {{MiniMalloc}: A Lightweight Memory Allocator for Hardware-Accelerated Machine Learning},
  author    = {Moffitt, Michael D.},
  booktitle = {Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), Volume 4},
  year      = {2023},
  doi       = {10.1145/3623278.3624752}
}
@article{lamprakos2025idealloc,
  title   = {Futureproof Static Memory Planning},
  author  = {Lamprakos, Christos and Xanthopoulos, Panagiotis and Katsaragakis, Manolis and Xydis, Sotirios and Soudris, Dimitrios and Catthoor, Francky},
  journal = {arXiv preprint arXiv:2504.04874},
  year    = {2025}
}
@article{stahl2023fdt,
  title   = {Fused Depthwise Tiling for Memory Optimization in {TinyML} Deep Neural Network Inference},
  author  = {Stahl, Rafael and Mueller-Gritschneder, Daniel and Schlichtmann, Ulf},
  journal = {arXiv preprint arXiv:2303.17878},
  note    = {tinyML Research Symposium 2023},
  year    = {2023}
}
@article{zheng2024vmcu,
  title   = {{vMCU}: Coordinated Memory Management and Kernel Optimization for {DNN} Inference on {MCUs}},
  author  = {Zheng, Size and Chen, Renze and Li, Meng and Ye, Zihao and Ceze, Luis and Liang, Yun},
  journal = {arXiv preprint arXiv:2406.06542},
  year    = {2024}
}
@misc{tvmusmp,
  author       = {{Apache TVM Community}},
  title        = {{USMP} Hill Climb allocator (\texttt{tir.usmp.algo.hill\_climb})},
  howpublished = {\url{https://github.com/apache/tvm/pull/9704}},
  note         = {Merged 2022-01-14},
  year         = {2022}
}
@misc{tflitequantspec,
  author       = {{Google LLC}},
  title        = {{LiteRT} 8-bit Quantization Specification},
  howpublished = {\url{https://ai.google.dev/edge/litert/models/quantization_spec}},
  note         = {Accessed 2026-09},
  year         = {2026}
}
@misc{gemmlowp,
  author       = {{Google LLC}},
  title        = {gemmlowp: a small self-contained low-precision {GEMM} library},
  howpublished = {\url{https://github.com/google/gemmlowp}},
  note         = {\texttt{doc/quantization.md}, \texttt{fixedpoint/fixedpoint.h}},
  year         = {2017}
}
@article{nagel2021whitepaper,
  title   = {A White Paper on Neural Network Quantization},
  author  = {Nagel, Markus and Fournarakis, Marios and Amjad, Rana Ali and Bondarenko, Yelysei and van Baalen, Mart and Blankevoort, Tijmen},
  journal = {arXiv preprint arXiv:2106.08295},
  year    = {2021}
}
@article{gholami2021survey,
  title   = {A Survey of Quantization Methods for Efficient Neural Network Inference},
  author  = {Gholami, Amir and Kim, Sehoon and Dong, Zhen and Yao, Zhewei and Mahoney, Michael W. and Keutzer, Kurt},
  journal = {arXiv preprint arXiv:2103.13630},
  year    = {2021}
}
@inproceedings{nagel2020adaround,
  title     = {Up or Down? {Adaptive} Rounding for Post-Training Quantization},
  author    = {Nagel, Markus and Amjad, Rana Ali and van Baalen, Mart and Louizos, Christos and Blankevoort, Tijmen},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {119},
  year      = {2020}
}
@inproceedings{nagel2019dfq,
  title     = {Data-Free Quantization Through Weight Equalization and Bias Correction},
  author    = {Nagel, Markus and van Baalen, Mart and Blankevoort, Tijmen and Welling, Max},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {1325--1334},
  year      = {2019}
}
@inproceedings{banner2019post,
  title     = {Post Training 4-bit Quantization of Convolutional Networks for Rapid-Deployment},
  author    = {Banner, Ron and Nahshan, Yury and Soudry, Daniel},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {32},
  year      = {2019}
}
@misc{migacz2017tensorrt,
  author       = {Migacz, Szymon},
  title        = {8-bit Inference with {TensorRT}},
  howpublished = {NVIDIA GPU Technology Conference (GTC) talk},
  year         = {2017}
}
@article{wu2020integer,
  title   = {Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation},
  author  = {Wu, Hao and Judd, Patrick and Zhang, Xiaojie and Isaev, Mikhail and Micikevicius, Paulius},
  journal = {arXiv preprint arXiv:2004.09602},
  year    = {2020}
}
@article{sheng2018quantfriendly,
  title   = {A Quantization-Friendly Separable Convolution for {MobileNets}},
  author  = {Sheng, Tao and Feng, Chen and Zhuo, Shaojie and Zhang, Xiaopeng and Shen, Liang and Aleksic, Mickey},
  journal = {arXiv preprint arXiv:1803.08607},
  note    = {1st Workshop on Energy Efficient Machine Learning and Cognitive Computing for Embedded Applications (EMC2)},
  year    = {2018}
}
@inproceedings{kim2021ibert,
  title     = {{I-BERT}: Integer-only {BERT} Quantization},
  author    = {Kim, Sehoon and Gholami, Amir and Yao, Zhewei and Mahoney, Michael W. and Keutzer, Kurt},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {139},
  year      = {2021}
}
@inproceedings{banbury2021mlperftiny,
  title     = {{MLPerf} Tiny Benchmark},
  author    = {Banbury, Colby and Janapa Reddi, Vijay and Torelli, Peter and Holleman, Jeremy and Jeffries, Nat and Kiraly, Csaba and Montino, Pietro and Kanter, David and Ahmed, Sebastian and Pau, Danilo and others},
  booktitle = {Proceedings of the NeurIPS Track on Datasets and Benchmarks},
  year      = {2021},
  note      = {arXiv:2106.07597}
}
@article{abushahla2025survey,
  title   = {Neural Network Quantization for Microcontrollers: A Comprehensive Survey of Methods, Platforms, and Applications},
  author  = {Abushahla, Hamza A. and Varam, Dara and Panopio, Ariel Justine N. and AlHajri, Mohamed I.},
  journal = {arXiv preprint arXiv:2508.15008},
  year    = {2025}
}
```

Notes on the BibTeX: `steiner2023model` pages and `wang2022hmcos` pages not captured
(ACM DL returned 403); `banbury2021mlperftiny` author list truncated with `others` after the
first ten (22 authors total; full list on arXiv 2106.07597); `migacz2017tensorrt` is slides,
no DOI; `zheng2024vmcu` venue beyond arXiv UNVERIFIED.
