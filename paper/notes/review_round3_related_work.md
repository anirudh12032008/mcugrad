# Review round 3: bibliography and related work (2026-10-21)

Scope: `paper/refs.bib` (edited), `paper/main.tex` and `paper/journal/main.tex` (read only, no edits; proposed
text changes are below). Nothing committed. Every external fact below was fetched on 2026-10-21 (WebFetch of the
arXiv/Crossref/PMLR/MLSys/GitHub/vendor page, or a local `pdftotext` of the PDF that WebFetch saved) unless a row says
"not re-fetched". Verdict words: confirmed / not confirmed / could not check.

Build check (task 6): `tectonic -X compile --keep-logs --outdir build main.tex` ran inside the sandbox (71 s). `build/main.blg`
ends "Done." with no BibTeX warning or error; `build/main.log` has no undefined citation or reference; 10 pages before and after
the edit (page count unchanged). A scratch document with `\nocite{*}` also typeset all 96 entries under IEEEtran without error
(scratchpad only, repo untouched). `paper/build/main.{pdf,log,blg}` were rewritten by the requested build.

## (A) Fixes applied to refs.bib (key: what changed)

Not yet applied before this pass, now applied (from `citations.md` Part 1):

- `kraiskil_onnx2c`: `author = {Raiskila, Kalle and others}`. `LICENSE.txt` says "copyright is held by its authors listed below" and lists
  8 holders, Kalle Raiskila first; `and others` is more accurate than the single author in the audit's corrected BibTeX.
- `hymel2022edgeimpulse`: `@article` (arXiv) -> `@inproceedings`, Proc. MLSys vol. 5, 2023, pp. 254--268, `note = {arXiv:2212.03332}`,
  url = MLSys abstract page (HTTP 200). Key unchanged. Pages come from the proceedings' own BibTeX file; the 15-page PDF is consistent
  with that span. citations.md said the proceedings list no page numbers; the proceedings' BibTeX file does. Authors kept as in the PDF byline (see B).
- `maas2023telamalloc` pages 123--137 and `moffitt2023minimalloc` pages 238--252 (Crossref, re-fetched).
- `nagel2020adaround` pages 7197--7206 (PMLR v119) and `steiner2023model` pages 32618--32632 (PMLR v202), both re-fetched.
- `bouthillier2021variance` pages 747--769: now verified from the proceedings.mlsys.org BibTeX (the audit had only a search snippet).
- `tflitequantspec`: the page moved again. `ai.google.dev/.../models/quantization_spec` and the `developers.google.com/.../models/...` URL
  from the audit both redirect (HTTP 200) to
  `https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec`; `url` and `howpublished` now use that
  canonical URL; note "Accessed 2026-10". Page title "LiteRT 8-bit quantization specification" matches the entry title.
- `microtvm`: the replacement URL recommended by citations.md (`tvm.apache.org/docs/v0.8.0/topic/microtvm/index.html`) returns HTTP 404
  today (curl, as did `docs/topic/microtvm/`, `docs/microtvm/` and `docs/v0.9.0` ... `v0.19.0/topic/microtvm/`; PRIOR_ART.md saw the same
  404 on 2026-10-10). Only the 2020 blog resolves, so the entry is now that blog: Weber and Reusch (OctoML), "TinyML - How TVM is Taming
  Tiny", Apache TVM blog, 4 Jun 2020 (title/authors/date read from the page). Side effect: see F-22.
- `tf104605`: note now "Opened 17 Nov 2025; closed 17 Jun 2026. Accessed 2026-10" (the audit had only "closed as of Oct 2026"; the page shows
  closed as completed on 17 Jun 2026 with a request to re-file against LiteRT, no root cause).

Already applied before this pass (checked present, no change): burrello2021dory number 8; scherer2024deeploy vol. 43 no. 11 pp. 4009--4020;
carnelos2024microflow doi; liu2022tinyiree number 5; kahn2022flashlight pp. 10557--10574; lin2023deepdiffer doi; hasanpour2025edgemark
vol. 167, art. 103488; gemmlowp year 2015; kierstead1988firstfit and kierstead2016firstfit DOIs; picotflmicro year 2024 (commit dfea53b,
27 Dec 2024); pisarchyk2020efficient ReCoML note; banbury2021mlperftiny NeurIPS D&B booktitle. Their seven stale `% UNVERIFIED` comments are deleted
along with the two above (kraiskil_onnx2c, hymel2022edgeimpulse); no `UNVERIFIED` marker remains in the file.

Deliberately not applied: `scherer2024deeploy` `month = nov` (Crossref confirms November 2024, but no other entry carries a month and the
audit's own corrected BibTeX omits it).

Extra corrections found while verifying (not in citations.md):

- `heliacoretester215`: the title was a paraphrase. It is now the issue's real title, "Per-channel effective scales computed in float32 in
  convolve, transpose_conv and fully_connected"; `howpublished` names `AmbiqAI/helia-core-tester`; note "Issue #215, fixed by PR #219,
  26--27 Sep 2026" (opened 26 Sep, closed 27 Sep 2026, as read from the issue).
- `edgeimpulse_eon`: author Jongboom, Jan and `year = {2020}` (post dated 20 Sep 2020, by Jan Jongboom). The entry was missing a year.
- Six new entries appended (section E). File now has 96 entries, no duplicate keys, braces balanced.

Not changed but worth knowing: 31 entries print their URL twice in the IEEEtran reference list (`howpublished = {\url{X}}` plus `url = {X}`
gives "..., X, 2026. [Online]. Available: X"). Keys: picosdk, picotflmicro, tflitemicro, espidf, esptflitemicro, utensor, kraiskil_onnx2c,
nnom, tinymaix, espnn, karpathy2020micrograd, karpathy2024llmc, tinygrad, tvmusmp, tflitequantspec, gemmlowp, mlperftinyrules, rpi2024tflm,
tflmc, tf104605, heliacoretester215, rp2040datasheet, esp32s3trm, espidf_cpu, espidf_esptimer, keil_dwt, cmsisnn_gh, tinyenginegh,
edgeimpulse_eon, eembc_energyrunner, mlperftinyrulesadoc. Deleting the redundant `url` line from those would shorten the list (useful
under a page limit) and is safe; I did not do it because it reflows the PDF and the paper text is owned by another session. Say the word and I will.

## (B) Unverifiable or open items

- `hymel2022edgeimpulse`: the MLSys website metadata (abstract page and BibTeX) lists a different author order and set (Banbury first, Jessica
  Quaye present, Mateusz Majchrzycki absent) from the camera-ready PDF byline (Hymel*, Banbury*, ..., Majchrzycki, ..., Janapa Reddi). The
  bib follows the PDF byline. Pages 254--268 come from the website metadata only.
- `banbury2021mlperftiny`: resolved. The NeurIPS camera-ready PDF byline has 22 authors in the bib's order (the NeurIPS web page lists only 19).
  One cosmetic difference: bib "Warden, Peter" vs PDF "Pete Warden" (prints as "P. Warden" either way).
- `david2021tflm`: bib has the 12 MLSys authors and pp. 800--811, both re-confirmed against the proceedings BibTeX; arXiv 2010.08678 adds a 13th
  author (Shlomi Regev) and a slightly different title ("...on TinyML Systems").
- `kraiskil_onnx2c`: year 2020 (repo creation date) and the 8-holder list were not re-derived beyond LICENSE.txt.
- Not re-fetched this pass (taken from citations.md / PRIOR_ART.md): picosdk "Version 2.1.1", tflitemicro commit 9f638f1, picotflmicro commit
  dfea53b, espidf "v5.x", krizhevsky2009cifar, paszke2019pytorch venue (arXiv title re-checked), migacz2017tensorrt (no retrievable copy
  exists; entry has no URL), acmbadging (HTTP 403 to bots), mlperftinyrules/MLPerf Tiny "median of five runs" statement.
- Entries with no year (not captured when added): `keil_dwt`, `mlperftinyrulesadoc`.
- New entries: `provost2026mixedrounding` and `tvmbitexact2020` are attributed to forum handles (no real name is shown on the page).
  `provost...` rests on one poster's own probe script (TensorFlow 2.21.0, Python interpreter, `BUILTIN_REF`), with no maintainer reply;
  `tvmbitexact2020` records no resolution. `romero2026dispatch` and `urbann2020nncg` were checked against the abstract page only.
  `tfliteschema` points at a moving file: pinned to tensorflow/tensorflow commit 5442ef5 (25 Sep 2026); a mirror of the schema exists in
  google-ai-edge/LiteRT (`tflite/converter/schema/schema.fbs`, last commit 8eb5f30, 24 Sep 2026, same commit message); I did not diff the two.
- Whether MicroAI (`novac2021microai`) owns its training stack or wraps Keras/PyTorch is not in the abstract; I did not establish it. Do not
  extend "each consumes a model from an external framework" to MicroAI until someone reads the paper body.
- Not checkable quickly (F): DORY "tiles over PULP-NN", Deeploy "fully static layout" (abstract silent on both); MLPerf Tiny and PRIOR_ART
  statements about the EEMBC runner.

## (C) Citation-key consistency

- Both papers cite the same 80 unique keys (conference 129 key-uses, journal 165). Two independent extractions (a `\cite*` regex and a
  bare-key word search, comment lines stripped, `\input` tables included) agree. Missing from refs.bib: none. `paper/lbr/main.tex` cites 8
  keys, all present; `paper/poster/main.tex` cites none.
- 96 entries in the file, 80 cited by the papers. Unused by both papers (not deleted):

| key | where a citation would fit (conference L, journal L) |
|---|---|
| edgeimpulse_eon | EON numbers: conf L73-75, jour L87-88 (these currently cite hymel2022edgeimpulse, see F-2) |
| tinyenginegh | TinyEngine mentions: conf L78, L133; jour L92, L282 |
| cmsisnn_gh | "CMSIS-NN on Cortex-M": conf L129-130, jour L272-273 (README states bit-exactness with TFLite reference kernels, F-24) |
| mlperftinyrulesadoc | next to mlperftinyrules: conf L266-267, jour L1082 |
| eembc_energyrunner | "energy instrument" GPIO sentence: conf L271, jour L1094 |
| rp2040datasheet | 264 KB SRAM and 1 MHz timer: conf L243, L263; jour L1029, L1086 |
| keil_dwt | "no DWT": conf L244, L264, L559; jour L1030, L1085, L1638 |
| esp32s3trm | 512 KB SRAM: conf L245; jour L1032 |
| espidf_cpu, espidf_esptimer | "esp_timer plus cycle counter": conf L264; jour ~L1085 |

  Each is referenced only by `docs/PRIOR_ART.md` and `citations.md`, never by a `.tex`. The six new entries (E) are uncited until you apply
  the sentences below, so 16 entries are uncited today.

## (D) 2026 arXiv entries (task 3): all resolve, titles and authors match

| key | arXiv | page says | verdict |
|---|---|---|---|
| shin2026int8portable | 2609.16085 | "Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators", Yuyeong Shin (sole author), v1 14 Sep 2026, cs.AR | matches |
| chen2026deterministic | 2609.00363 | "Deterministic LLM Inference Across GPU Kernels: Power-of-Two INT8 Quantization Scales and the Limits of Tolerance-Based Conformance" (130 chars, read in two pieces), Teng-Ruei Chen, v1 25 Aug 2026, cs.LG/cs.SE | matches |
| chen2026integeralibi | 2608.13756 | "The Integer Alibi: Localizing Cross-Kernel Divergence in INT8-Quantized LLM Inference", Teng-Ruei Chen, v1 13 Aug, v2 18 Aug 2026, cs.LG | matches |
| chhetri2026rp2040 | 2603.19340 | "Benchmarking NIST-Standardised ML-KEM and ML-DSA on ARM Cortex-M0+: Latency, Rejection-Sampling Variance, and Memory on the RP2040", Chhetri, Dhakal, Gautam, v1 19 Mar ... v6 11 Aug 2026, cs.CR | matches |

No blocker. Notes: (1) 2609.00363 carries a 2609 ID but a 25 Aug v1 date, with a very low serial (00363); this is consistent with a submission held
and announced in early September (my inference, not stated on the page). The page is a normal abstract page with one version. (2) Abstract-level
support for how the papers use them: Shin ("INT8 predictions match across targets only when they share the same integer kernel"), Chen 2608.13756
("the divergence comes from scale application and output rounding"; bit-identical under power-of-two scales), Chen 2609.00363 (power-of-two weight
scales make CUTLASS and Triton agree bitwise), Chhetri ("build configuration, not silicon, dominates measurement variance"; second RP2040 within 0.075%).
All four statements in conf L163-166 and L585-586 are supported. One nuance: Chhetri's abstract says "measurement variance", the paper says "latency".

## (E) New references added (6, all appended to refs.bib, none cited yet)

Search record: WebSearch (standard) then WebFetch of the abstract/issue/schema page. Topics searched: int8 requantization numerics and
bit-exactness, MCU code generation and static planning, MCU benchmarking. Nothing verifiable turned up for: a peer-reviewed MLPerf Tiny
v1.x results analysis (only MLCommons press releases for v1.2/v1.3), 2025-26 TinyEngine/MCUNet follow-ups, CMSIS-NN requantization
documentation beyond the README (already in the bib as `cmsisnn_gh`), or a 2025-26 paper on float32-vs-float64 scale precision or
fake-quantization/runtime mismatch ("A Target-Centric Survey of QAT", arXiv 2608.29667, was fetched: its abstract does not address it).
Conference page budget: E1 costs nothing (a citation swap), E2 and E5 cost one clause or sentence each; E3, E4, E6 can be journal-only.

**E1 `tfliteschema`** (int8 numerics). TFLite flatbuffer schema, table `QuantizationParameters`, tensorflow/tensorflow commit 5442ef5. Verified:
`scale:[float];  // For dequantizing the tensor's values.` and `zero_point:[long];` at that commit (raw file and blob URL both HTTP 200). The
LiteRT quantization-spec page, which both papers cite for "the TFLite format fixes that precision at float32", never states a scale type, so the
schema is the real source of the paper's central premise.
- Conf L91-93: `... fixes that precision at float32~\cite{tfliteschema}. The TFLite specification disclaims cross-implementation
  bit-exactness~\cite{tflitequantspec}, and a TensorFlow issue shows the symptom without naming the cause~\cite{tf104605}.`
- Journal L116-117: same swap; L121-123: add `~\cite{tflitequantspec}` after "disclaims cross-implementation bit-exactness"; L237: `... stores every
  scale as a float32 vector in the tensor's quantization parameters~\cite{tfliteschema}`.

**E2 `provost2026mixedrounding`** (int8 numerics). Google AI Developers Forum, user Brian_Provost, 8 Apr 2026, TensorFlow 2.21.0, `BUILTIN_REF`
interpreter: the poster's probe classifies MUL, ADD, SUB and DEPTHWISE_CONV_2D as double rounding and CONV_2D, FULLY_CONNECTED and MEAN as
single rounding; the poster later says they patched CMSIS-NN per layer type to match. No maintainer replied (two replies in total).
- Conf L357: `... Single-rounding and float requantization diverge for other reasons, and a forum report finds that TensorFlow 2.21's
  reference kernels already mix the two roundings by operator~\cite{provost2026mixedrounding}.`
- Journal L974-977 (scope paragraph, after "diverge from TFLM for other reasons that this rule does not address"): `; a forum report finds
  double rounding in TensorFlow 2.21's \texttt{ADD}, \texttt{SUB}, \texttt{MUL} and \texttt{DEPTHWISE\_CONV\_2D} reference kernels but single
  rounding in \texttt{CONV\_2D}, \texttt{FULLY\_CONNECTED} and \texttt{MEAN}~\cite{provost2026mixedrounding}`. Also one clause after the tf104605
  sentence in Related Work (journal L339-341).
- Keep the hedge "reports": one poster's own probe, Python interpreter rather than tflite-micro.

**E3 `tvmbitexact2020`** (cross-runtime bit-exactness, compilers). Apache TVM Discuss, user mbaret, 28 Jan 2020: asks for a TFLite mode so TVM
QNN output matches TFLite exactly instead of within +-1; a reply attributes the likely difference to rounding in Relay's FixedPointMultiply;
no resolution recorded (fetched, 3 replies).
- Conf "Quantization and its portability" (after the Shin/Chen sentences, i.e. after L166) and journal (before "Neither measures...", L332):
  `A 2020 TVM forum thread already asks for QNN inference that matches TFLite exactly rather than within one LSB, and a reply points to the
  rounding of Relay's fixed-point multiply as the likely difference~\cite{tvmbitexact2020}; the thread records no resolution.`

**E4 `romero2026dispatch`** (cross-hardware bit-exactness). arXiv 2607.23227, Cruz Romero and Maldonado Guerra, v1 25 Jul 2026, cs.ET. Abstract:
FP32 outputs differ across Cortex-A53/A72/A76 and execution providers; INT8 QDQ outputs form one equivalence class; under TFLite with XNNPACK,
INT32 accumulators and outputs are byte-identical across the A76 (SDOT) and A72 (NEON) microkernels on 500 ImageNet images per model
(MobileNetV2, ResNet50V2). Same runtime, different CPUs: it says nothing about different runtimes.
- Conf L163-166 and journal L328-332, right after the Shin sentence: `Cruz Romero and Maldonado Guerra, in contrast, find byte-identical int8
  accumulators and outputs across two ARM microkernels of one TFLite/XNNPACK build~\cite{romero2026dispatch}; neither study varies the
  quantizer's scale precision.` (The journal already says "Neither measures the float64/float32 scale choice".)

**E5 `novac2021microai`** (end-to-end pipeline; closest prior art for the paper's framing). Sensors 21(9):2984, April 2021 (Crossref; five
authors in order), arXiv 2105.13331. Abstract: MicroAI, "a new framework for end-to-end deep neural networks training, quantization and
deployment", float32 plus 8/16-bit fixed point, three datasets, two Cortex-M4F boards, benchmarked against embedded inference engines (the abstract names TFLM and STM32CubeAI).
- Conf L141-143 and journal L291-293, after "...reach bare metal from general compilers.": `MicroAI is the closest published pipeline, bundling
  training, quantization and deployment for Cortex-M4F targets as an alternative to TFLM and STM32Cube.AI~\cite{novac2021microai}; what
  mcugrad adds is a differential oracle at each stage, not the end-to-end idea.`
- Hedge the universal in conf L80 / journal L96: "Each consumes a model from an external framework" -> "Most consume a model from an external
  framework" (see B: MicroAI's training stack unchecked).

**E6 `urbann2020nncg`** (C code generation). arXiv 2001.05572, Urbann et al., 14 Jan 2020, no venue listed. Abstract: converts a trained CNN into a
single inference function in plain ANSI C, few dependencies so cross-compilation is usually possible, speed-ups up to 11.81x over TensorFlow XLA
and Glow on small CNNs; the abstract does not mention quantization.
- Conf L141-143 and journal L291-293 (next to E5): `NNCG emits a single plain-ANSI-C inference function per trained CNN with few
  dependencies~\cite{urbann2020nncg}; its abstract reports speed-ups over XLA and Glow but does not mention quantization.`

Verified but not added (cap of six; ask if you want any): `jain2020qnn` (arXiv 2006.10226, TVM QNN dialect; abstract silent on bit-exactness),
`liberis2022pex` (arXiv 2211.17246, partial execution, 4x memory; would sit with Serenity and MCUNetV2 in the "below LOAD" sentence),
`banbury2020benchmarking` (arXiv 2003.04821, TinyMLPerf working-group challenges paper, v4 Jan 2021), `osman2021tinyml` (arXiv 2112.01319,
TFLM vs STM32Cube.AI on two boards; Springer LNEE 866 pp. 139-148 per search only), TFLM issue #3271 "Fouble" (fetched today: now **closed**, fix
in PR #3274, page shows 13 Oct 2026; the audit recorded it as open; documents float-before-double hazards in 9 TFLM kernels, none of them
conv/depthwise), HAWQ-V3 (arXiv 2011.10680, ICML 2021, dyadic requantization; search-verified only), Ambiq heliaAOT (vendor page: LiteRT to
standalone C, "up to 10x smaller code size" vs TFLM, Ambiq SoCs only, no date, no bit-exactness claim; too weak to cite beyond a footnote).

## (F) Mischaracterization checks (related-work and introduction claims against the sources)

Line numbers: c = `paper/main.tex`, j = `paper/journal/main.tex`.

| # | claim (where) | verdict | evidence and proposed fix |
|---|---|---|---|
| 1 | MCUNet authors attribute up to 65% of peak memory and 22% of latency to the TFLM interpreter (c72-73, j86-87) | confirmed, with a qualification | arXiv 2007.10319 Sec. 2: "Most frameworks rely on an interpreter ... (up to 65% of peak memory) and increase latency by 22%", said of interpreter-based frameworks in general (TFLM, CMSIS-NN, CMix-NN, MicroTVM are listed), with no measurement in that sentence. Reword to "interpreter-based frameworks". The paper's own measured gains are 2.1x memory and 22% speed over CMSIS-NN from code generation. |
| 2 | EON "25-55% SRAM and about 35% flash" against TFLM, cited to hymel2022edgeimpulse (c73-75, j87-88) | numbers confirmed in the vendor blog; wrong source key; wording | The numbers are the 20 Sep 2020 launch post's headline ("25-55% less RAM", "up to 35% less flash", baseline TFLM, vendor-reported; its own example shows 37% ROM, above "up to 35%"). The cited MLSys paper does not contain them; its Table 4 (estimates, int8) gives RAM -5.5% (KWS), +5.0% (VWW, an increase), -15.2% (IC) and flash -33.4%, -14.3%, -33.3%. Cite `edgeimpulse_eon` for the numbers, write "up to 35%" and "RAM", keep hymel2022edgeimpulse for the platform. |
| 3 | MLonMCU: tflmc saves 15-30 kB ROM at unchanged latency (c74-75, j88-89) | confirmed against the text; table is larger | arXiv 2306.08951 Sec. III-B text: ROM "between 15 and 30 kB", RAM "at least 12%", "inference performance is equivalent". But Table IV (ETISS RV32GC) shows ROM -36, -74, -23, -15 kB and invoke instruction counts equal (e.g. 153.144M vs 153.143M), so "latency" is ISS instruction count, and the range is 15-74 kB. Reword: "saves 15-74 kB of ROM at an equal simulated instruction count". |
| 4 | CMSIS-NN reported 4.6x speed-up is on a Cortex-M7 with SIMD; none for the M0+ (j273-274) | confirmed | arXiv 1801.06601 Table 2: CIFAR-10 CNN on NUCLEO-F746ZG (Cortex-M7, 216 MHz), 456.4 -> 99.1 ms. Add "over a CMSIS-DSP-based baseline" (arm_conv, Caffe-like pooling and ReLU): the abstract names neither CPU nor baseline, and the baseline is not TFLM. |
| 5 | ESP-NN vendor-reported speed-up about 43x on a VWW model (c567-568, j1651) | confirmed | README: person detection (VWW int8) on ESP32-S3 at 240 MHz, 2300 ms "Without ESP-NN" (ANSI C) vs 54 ms with = 42.6x (47 ms with internal RAM); per-kernel ratios 1.37x-14.24x. Vendor-reported. |
| 6 | Size-descending best-fit reaches the LOAD bound on five of six mobile CNNs (c147-148, j258-259, j302) | confirmed | Pisarchyk and Lee Table 2 (offset calculation, Greedy by Size): equals the lower bound on MobileNet v1, v2, Inception v3, PoseNet, BlazeFace; DeepLab v3 4.653 vs 4.320 MB (+7.7%). Not in the abstract. Networks are fp32. |
| 7 | First-fit on interval graphs has a bounded (Kierstead 1988) but at least five-fold (Kierstead 2016) ratio (c148-149, j255-257, j302-304) | confirmed | arXiv 1506.00192: ratio of colours used by First-Fit to the clique number over interval graphs is at least 5 (previous lower bounds 4 and 4.45; upper bound 10, reduced to 8); DOI 10.1016/j.ejc.2015.05.015. Caveat: this is interval-graph colouring (unit-size items); the papers use it as an analogy for arena placement. The 1988 paper was checked by title only. |
| 8 | TFLM's own paper describes its planner as first-fit decreasing (j308-309) | confirmed | TFLM paper Sec. 4.4.2: "a first-fit decreasing algorithm (Garey et al., 1972)", list sorted "in descending order by size", placed "in the first sufficiently large gap". |
| 9 | The TFLite specification disclaims cross-implementation bit-exactness (c92-93, j121-122, j340-341) | confirmed | Spec page: different hardware may cause "deviations ... that result in implementations that are not bit-exact", with a test suite of "per-operation tolerances"; it says it "can only provide some guarantees on behaviour if the spec is followed". The conference sentence has no \cite; add tflitequantspec. |
| 10 | "The TFLite format fixes that precision at float32" cited to tflitequantspec (c91-92, j116-117, j237) | source does not say it | The spec page never names a scale type. The schema does: `scale:[float]`. Cite `tfliteschema` (E1). |
| 11 | helia-core-tester generator derived per-channel multipliers from float32 scales; 1-LSB near rounding boundaries; fix in float64 (c94-95, c166-168, j123-124, j333-337) | confirmed | Issue #215 (opened 26 Sep 2026, closed 27 Sep): effective scales `(in*w)/out` kept in float32 by NumPy, TFLite uses double; Q31 multipliers differ; on Cortex-M55, 55/81 per-channel convolve and 16/16 transpose_conv cases had a differing multiplier pre-fix; fix PR #219 (double + regression test). Nuance: fully_connected is in the issue title but a comment corrects that it was not affected (25/25 matched); depthwise was fixed earlier in #214. If kernels are named, name convolve and transpose_conv. |
| 12 | tf104605 "shows the symptom without naming the cause" (c93-94, j121-123, j339-340) | confirmed | Issue: re-implemented Conv2D differs from TF Lite by -1 on about 1% of values while DepthwiseConv2D matches exactly; no cause named; closed 17 Jun 2026 with a request to re-file against LiteRT. Observation, unverified: that pattern is what a double-rounding re-implementation would show against single-rounding CONV_2D (E2). So do not present the issue as evidence for the float32/float64 mechanism; the current wording ("symptom") is safe. |
| 13 | Shin, Chen, Chhetri characterizations (c163-166, c585-586, j328-332) | confirmed | Section D. |
| 14 | Only published RP2040 TFLM figure is a dual-core vendor number (c586-587, j274-275, j1633-1635) | confirmed | Raspberry Pi article, 31 Jan 2024: person detection "from 824ms to 588ms" (x1.4), credited to splitting CMSIS-NN Conv2D across both cores and dual-core depthwise changes together. The text I read does not say "int8". |
| 15 | MicroNets reports model flash separately from binary size (c175, j347-348) | confirmed | arXiv 2010.11267 Table 4 has separate Binary ("size of the compiled binary loaded onto the MCU") and Flash ("flash consumption of the model") columns; the abstract does not say it. |
| 16 | Flashlight's authors argue complexity keeps framework internals out of reach of systems researchers (c82-83, j102-103) | partly | Abstract: framework size and complexity make innovation hard; large frameworks "focus on ML practitioners" and give systems researchers less attention; Flashlight offers open, modular internals. "Out of reach" is an inference. Safer: "argue that large frameworks prioritize practitioners over systems researchers". |
| 17 | Jordan attributes test-set variance of CIFAR-10 training to binomial noise on the finite test set (j358-360) | not confirmed | Jordan (ICLR 2024): variance follows from independent per-example errors, `(1/n^2) sum eps_i(1-eps_i)`; the commonly used binomial assumption is "inaccurate" and, in his Fig. 14, overestimates variance by about 2.5x (p=0.9441, n=10,000); across hundreds of binary CIFAR-10 tasks his Eq. 6 is 70x closer in mean squared distance than the binomial assumption. Reword: "finite-test-set noise from independent per-example errors". The binomial 95% interval used in the papers is conservative, not wrong. |
| 18 | Bouthillier: seed and data-order variance is often larger than reported improvements (j356-357) | overstated | Paper text: variance "is on the order of magnitude of the individual increments" (Fig. 3) and "not negligible compared to typical published improvements"; abstract names data sampling, initialization and hyperparameter choice. Use "comparable to". |
| 19 | "On PULP ... CMix-NN adds mixed precision" (c136-138, j285-288) | not confirmed | CMix-NN abstract (via search snippets matching three institutional pages; Crossref has no abstract): weights and activations at 8/4/2 bits, evaluated on an STM32H7 (Cortex-M7) microcontroller, open source in EEESlab/CMix-NN. It is not a PULP library. Move CMix-NN out of the "On PULP" sentence. |
| 20 | DORY "tiles over PULP-NN"; Deeploy "emits a fully static layout" (c136-137, j285-287) | could not check | DORY abstract (arXiv 2008.07127, IEEE TC): constraint-programming tiling, DMA double-buffering, ANSI C output, GAP8 case study and STM32-F746 comparison; it says "optimized backend kernels", not PULP-NN. Deeploy abstract (arXiv 2408.04413): C output needing "minimal runtime support" on a multicore RISC-V MCU with NPU; no mention of static layout. Both claims may be true in the paper bodies. |
| 21 | Glow reaches bare metal (c141, j291) | source mismatch | The cited Glow abstract (arXiv 1805.00907) mentions no embedded target. The repo's `docs/AOT.md` does (bundles with one inference entry function, statically allocated weights, cross-compile flags for Cortex-M0/M4/M7/M33, int8 default for quantized nodes); the repository was archived in July 2025. Cite that document, or soften. |
| 22 | microTVM's AOT executor generates code from TFLite or ONNX models, cited to liu2022microtvmaot, microtvm, chen2018tvm (c139-140, j289-291) | not supported by the cited pages | Liu et al. abstract: emits C from "a pre-trained model", format unnamed, Cortex-M4F target. The 2020 blog (now the `microtvm` entry, see A) predates the AOT executor and has no ONNX; TFLite appears once, in a CMSIS-NN comparison. MLonMCU (`vankempen2023mlonmcu`) does run TVM AOT on .tflite models; add it or say "from a pre-trained model". |
| 23 | NNoM and TinyMaix are "lighter interpreters" (c131, j275-276) | contested for NNoM | NNoM README: "Onboard pre-compiling - zero interpreter performance loss at runtime", model emitted as `weights.h` by `nnom.py`. TinyMaix loads a `.tmdl`/`.h` buffer with `tm_load` and runs `tm_run`; the README never says "interpreter". Prefer "lightweight C inference libraries". |
| 24 | (new fact, bears on leg A) CMSIS-NN and bit-exactness | confirmed | README: "follows the int8 and int16 quantization specification of TensorFlow Lite for Microcontrollers", "bit-exact with Tensorflow Lite reference kernels" ("in some cases TFL and TFLM reference kernels may not be bit-exact", then it follows TFLM); `CMSIS_NN_USE_SINGLE_ROUNDING` switches to single rounding and "may affect the output". Cite `cmsisnn_gh` at c129-130/j272-273. Ask: which rounding option does the pico-tflmicro build use? Leg A on the Pico depends on it (the option text implies double rounding is the default). |
| 25 | "any ONNX initializer stored as float64 builds such a producer" (j244-246; review_round2 N5) | contradicted for ONNX quantize operators | ONNX operator page for QuantizeLinear (onnx.ai, read 2026-10-21): scale type T2 is bfloat16, float, float16, float8e8m0 or int32; `tensor(double)` is not allowed. Delete the ONNX clause or name a real tool with a reproduction. The conference text no longer has the sentence. |

Not re-checked this pass (taken from PRIOR_ART.md, which opened the sources on 2026-10-10): uTensor "emitted C++ for Mbed in 2017" (README and repo creation
date); MLPerf Tiny "median of five runs" (PRIOR_ART C1). Not checked at all: the gemmlowp primitive names in the journal's Background.

Suggested order of edits if the page budget is tight: F-10 (swap cite, free), F-2, F-17, F-19, F-25 (corrections), then E2, E5.
