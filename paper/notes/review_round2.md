# Round-2 review of the revised `paper/main.tex` (worktree at `25b3eeb`, 2026-10-04)

Persona: a fresh, skeptical area chair who has read round 1 (`paper/notes/review_internal.md`,
tree `543bc18`) and now reads the revision cold. Every number is read from
`paper/tables/numbers.tex` (macro named), `paper/tables/*.tex`, `results/*.csv`, `results/logs/`,
`results/sizes/` or `results/notes/`, with the source beside it; "(derived)" marks arithmetic on
such numbers. `Lnnn` = line in `paper/main.tex`; `J-Lnnn` = line in `paper/journal/main.tex`.
Companion: `paper/notes/response_to_reviewers.md` (point-by-point template).

---

## 1. Summary of the revision

The abstract now reports flash by linker-map attribution (model + runtime, M+R) against both
baselines (`\LinkmapRpMcugradMnistCnnModelRuntimeKb`=14 vs `\LinkmapRpTflmMnistCnnModelRuntimeKb`=93
vs `\LinkmapRpOnnxTwocMnistCnnModelRuntimeKb`=18 KB) and static RAM against both
(`\StaticRamRpMnistCnn`=23 vs `\StaticRamRpTflmMnistCnnTightArena`=28 vs
`\StaticRamRpOnnxTwocMnistCnn`=95 KB). It quotes only the ARMv6-M emulated ratio, gives the n of
the TFLM check (1,000 MNIST, 400 CIFAR-10), disclaims `ADD`/ResNet-8 and drops MLPerf claims. A
linker-map table (`tab:linkmap`) and a fuzzing paragraph (`\FuzzModels`=1,000 models,
`\FuzzBytesDiff`=0 of `\FuzzBytes`=201,104 bytes) were added. The intro now cites the AmbiqAI
helia-core-tester report (#215/PR #219) and says "We do not claim the rule as new" (L96-97). The
int8 kernels were rewritten after round 1 (commit `5f51cf3`), which moved the ARMv6-M ratio from
2.54/2.70 (`results/notes/emulation.md` table, now stale) to `\EmuArmRatioMnistCnn`=3.64 /
`\EmuArmRatioCifarMobilenet`=3.05, and the Xtensa ratio to `\EmuXtRatioMnistCnn`=8.41 /
`\EmuXtRatioCifarMobilenet`=7.49.

## 2. Round-1 weaknesses: status

R = resolved, P = partly resolved, O = open. 18 weaknesses (9 per reviewer, minors included).

| ID | Round-1 weakness | Status | Evidence in the revision |
|---|---|---|---|
| S1 | No timing on a real core; unexplained emulated ratio in abstract | **P** | Abstract quotes ARMv6-M only (L62-64). Still no board; Xtensa ratio still unexplained (L479-481) and wider than before (8.41). |
| S2 | Abstract picks the weaker baseline per metric | **R** | L57-61 give TFLM and onnx2c for both flash and RAM. |
| S3 | "Model-only flash" is mostly platform; stale limitation | **R** | `tab:linkmap`, M+R in abstract and L399-412; subtraction sentence deleted. (But see N2: the captures predate the current C.) |
| S4 | Planner adds nothing; "no planner" is a strawman | **O** | L187-192 unchanged in substance: hill-climb still "refines"; ablation still vs no reuse (L447-450). The journal has adversarial sets (J-L582-586) that the conference omits. |
| S5 | Cross-runtime bit-exactness narrower than written | **P** | Wording fixed (L54-56, L310-315 give n, exclude `add`). No new experiment: no `ADD`, no CMSIS-NN/ESP-NN TFLM vs TFLM-ref. |
| S6 | Generality: two deployed models | **O** | Unchanged; ResNet-8 still not quantized or emitted. |
| S7 | Fuzzing undersold, stale limitation | **R** | L371-382 and L504-507. (But see N2: campaign predates the kernel rewrite.) |
| S8 | Scalar vs vendor kernels conflated | **O** (inherent) | Acknowledged L496-498; needs a board. |
| S9 | Minor: "TODO Affiliation"; ratio range mixes ISAs | **P** | TODO remains (L40, J-L52). The mixed-ISA range is still printed in the body (L475-476: "the lower end of the \EmuRatioMin--\EmuRatioMax$\times$ range"). |
| M1 | Novelty thin; "Rule" oversold | **P** | Intro reframed and helia cited (L94-98, L155-160). Title still says "the Scale-Precision Rule"; the conference abstract does not mention the prior report (the journal abstract does). |
| M2 | Trained scale study small; committed checkpoints skipped | **O** | `tab:scale` still 8 graphs from 4 checkpoints (`\ScaleRndTrainedModels`=8); CIFAR s1/s2 and ResNet-8 absent; no intervals. Worse, see N1. |
| M3 | Checkpoint selection on the test split | **P** | Disclosed (L343-345), but the new clause "so this selection does not inflate the reported numbers" overreaches: `\TrainBestFinalMaxGap`=0.11 pp bounds epoch selection only. |
| M4 | Seed analysis weak and confounded | **P** | MNIST 10-epoch, 5 seeds added (`\SeedsMnistSgdEOneZeroBestValMean`=98.64 +/- `\SeedsMnistSgdEOneZeroBestValCi`=0.45); resume asymmetry in a footnote. CIFAR still an n=3 t-interval without per-seed values in the text. |
| M5 | ResNet-8 invites an MLPerf comparison | **R** | L336-338: "we make no MLPerf Tiny quality claim". |
| M6 | No QAT, one calibrator, tiny models | **O** | Limitations only (L499-501). |
| M7 | Unpaired, under-powered accuracy differences stated causally | **O** | L455-456 still: "Accuracy drops by ... from the extra rounding" (one and two of 1,000 images, derived from `\CodegenMnistCnnNofuseAccDrop`=0.10, `\CodegenCifarMobilenetNofuseAccDrop`=0.20, n=1,000). No per-image predictions, no McNemar. |
| M8 | Inconsistent denominators | **P** | Abstract and `tab:scale`/`tab:quant` captions give n; the fusion-ablation accuracy sentence still has none. |
| M9 | Minor: "no reported accuracy" beside a +0.01 pp delta | **O** | L314-315 unchanged; `tab:scale` row `cifar10-sgd-s0-nofuse` still shows +0.01. |

**Count: 4 resolved, 7 partly resolved, 7 open.** Of the 17 ranked fixes, 6 were applied
(1, 2, 3, 4, 8, 11), 3 partly (10, 13, 15) and 8 not (5, 6, 7, 9, 12, 14, 16, 17). Every fix
that needs compute (5, 6, 7, 17) is among those not applied.

## 3. New weaknesses introduced or exposed by the revision

Ranked by how much a program committee would hold them against the paper.

**N1. A false coverage claim (top 1).** Contribution 1 (L102) and the journal (J-L134, J-L148)
say the measurement is "over every checkpoint we trained". `tab:scale` covers `mnist-sgd-s{0,1,2}`
and `cifar10-sgd-s0` only (`paper/tables/scale_rounding.tex`). Not covered, though committed:
CIFAR seeds 1-2 (`\TrainCifarOneZeroSgdSOneBestVal`=84.41, `\TrainCifarOneZeroSgdSTwoBestVal`=83.90),
the trained ResNet-8 (`\TrainCifarOneZeroResnetSgdSZeroBestVal`=86.11) and the 10-epoch MNIST
seeds (`\SeedsMnistSgdEOneZeroN`=5). Limitations (L507) says the study "covers three
architectures"; trained coverage is two, and the third (`resnet8`) appears only as untrained
controls. A reviewer who checks one claim against one table and finds it false discounts the
rest. Round-1 fix 5 (one overnight run) would make the sentence true.

**N2. Artifact version skew and stale toolchain text (top 2).** The kernel rewrite `5f51cf3`
(2026-10-03) regenerated `firmware/generated/*/model.c`, `results/codegen.csv` and
`results/emulated.csv`, but not `results/sizes/` or `results/device.csv` (last changed in
`575a3e3`, 2026-09-26, and `5285b78`, 2026-09-24; `git log`). So `tab:device` and `tab:linkmap`
describe the pre-rewrite C, while Sec. V-E's instruction counts describe the post-rewrite C. The
code changed size: `mnist_cnn` `model_c_bytes` 56,048 -> 61,261 (`git show 5f51cf3 --
results/codegen.csv`); ESP `mnist_cnn` `.text` 10,702 -> 11,092 B (`results/notes/esp32s3_build.md`).
The rewrite also removed the 64-bit helpers on ARMv6-M (`MG_SRDHM_SPLIT16` in
`mcugrad/codegen/kernels/mg_int8.h`): compiling today's `model.c` with
`arm-none-eabi-gcc -std=c99 -mcpu=cortex-m0plus -mthumb -O3 -ffreestanding -c` and listing
`arm-none-eabi-nm -u` gives no undefined symbol for `mnist_cnn` and only `__aeabi_idiv` for
`cifar_mobilenet` (run for this review). L211-212 ("64-bit multiply and shift; division on the
Cortex-M0+") and L465-467 ("including the \texttt{libgcc} helpers it needs on the Cortex-M0")
are therefore stale, as are J-L683-690 and J-L1473. The 1,000-model fuzz campaign
(`results/fuzz_codegen.csv`, last changed in `20af5bf`, 2026-09-26) also predates the rewrite, so
the fuzzing evidence covers kernels that no longer ship. The host bit-exact check was re-run
(`results/codegen.csv`: 0 mismatches) and QEMU logits are identical on both ISAs, so the shipped
models are not in doubt; the problem is that the paper mixes two compiler versions without
saying so.

**N3. Abstract readability and over-hedging (top 3).** The abstract is about 210 words (counted
on the source with macros stripped) carrying 14 numeric macros, three runtimes, two ISAs and
three disclaimers ("residual addition and the ResNet-8 model are not yet covered", "instruction
counts, not latency", "onnx2c's float build"). The emulated range prints descending:
"\EmuArmRatioMnistCnn--\EmuArmRatioCifarMobilenet" renders "3.64--3.05". In the body the ResNet-8
paragraph (L331-338) spends more words on what the model is not than on what it is, for a model
that neither the scale table nor the footprint uses; "not latency" is said in the abstract,
Sec. V-E (L485) and Limitations (L494-495). The honesty is right; the placement costs a
short-paper reviewer's patience.

**N4. Title contradicts the introduction.** Title: "...and the Scale-Precision Rule for
Cross-Runtime Bit-Exactness". L96-97: "We do not claim the rule as new". After helia #215/PR #219
(`paper/notes/citations.md` item 1) the contribution is a characterization, and the title
should say so.

**N5. Unsupported generalization of the hazard's reach.** L272-273: "Any converter or runtime
that keeps float64 scales (a Python quantizer, an ONNX float64 initializer) builds the same kind
of program." No shipping converter is shown to do this; the only demonstrated producers are
mcugrad's own quantizer and helia's test generator, and whether ONNX's quantize operators accept
a float64 scale at all is not established in the paper. Name a real tool with a reproduction,
or narrow the sentence.

**N6. Page budget and two flash notions.** The build is 8 pages (`paper/build/main.log`: "Output
written on main.xdv (8 pages"). Two flash tables coexist: `tab:device` reports flash net of the
test set, which L411-412 itself says "overstates the cost of a model", next to `tab:linkmap`.
One should go (keep `tab:linkmap`, fold static RAM and arena into it). For a 2-page LBR roughly
three quarters of the text and four of the five tables must go.

**N7. Overreach on test-split selection** (see M3): "so this selection does not inflate the
reported numbers" (L345) is stronger than the evidence.

**N8. Training is not reproducible from HEAD.** The committed CIFAR logs carry git SHAs `7ffe60f`
(seed 0, 2026-09-19), `19829bd`, `77f6b7e` and `d8c511d` (header lines in
`results/logs/cifar10*-sgd-s*.jsonl`). None contains `cd436c6` (explicit `fmaf` and
`-ffp-contract=off` in `mcugrad/_kernels/`; `git merge-base` with `cd436c6` returns `dd530e2`
for the two later SHAs). That commit changed the backward kernels (`mcugrad/_kernels/kernels.c`
L5-11), so retraining at HEAD will not reproduce the committed checkpoints bit for bit, although
the Artifact paragraph (L515-517) says the `make` targets "regenerate those files". State which
SHA reproduces which checkpoint.

**N9. Anonymity.** DATE LBR and MLSys are double-blind (`paper/notes/venues.md`). The paper names
the author and e-mail (L39-40, still "TODO Affiliation") and cites repository paths
(`results/notes/...`) in the text. It needs an anonymised build and an anonymous artifact link.

**N10. Minor.** (a) ESP32-S3 "same ordering" (L417-419): mcugrad and onnx2c tie at 11 KB M+R for
`mnist_cnn` (`paper/tables/linkmap.tex`), so the ordering against onnx2c is not the same.
(b) The journal types measured numbers inline (planner peaks 2096/2272/1488 and 1520/1184,
J-L582-586, sourced to `results/MILESTONE_4.md`), against the project rule that every measured
number in the paper is a generated macro. (c) The conference lacks the journal's adversarial
planner sets, which partly answer S4 at no cost.

## 4. Fifteen new questions (not asked in round 1)

1. Contribution 1 says "every checkpoint we trained". Which of CIFAR s1/s2, the trained ResNet-8
   and the five 10-epoch MNIST seeds are in `tab:scale`? If none, which sentence changes?
2. Which compiler version do `tab:device` and `tab:linkmap` describe: the C before `5f51cf3`
   (sizes captured 2026-09-26) or the C whose instruction counts you report? Re-capture, or say so.
3. After `MG_SRDHM_SPLIT16`, today's `mnist_cnn` object references no libgcc helper on the M0+
   and `cifar_mobilenet` only `__aeabi_idiv`. What does "the wide-integer requantization path,
   including the libgcc helpers it needs on the Cortex-M0, is therefore exact" (L465-467) still
   test?
4. The rewrite cut ARMv6-M `mnist_cnn` from 3,917,679 to 2,732,632 instructions but raised Xtensa
   `cifar_mobilenet` from 18,889,200 to 19,031,475 (`git show 5f51cf3 -- results/emulated.csv`).
   Was it tuned against the ARMv6-M count that the abstract reports? Is there a held-out measure
   (another model, another ISA) that the tuning did not see?
5. The 16x16-split SRDHM rests on a hand proof in `mg_int8.h` and edge cases in
   `tests/test_int8_kernels.py`. Was the 1,000-model fuzz re-run on it, or an exhaustive check run
   over a structured subset (every limb boundary of `a` against every limb boundary of `b`)?
6. The fuzzer found 0 differing bytes. What is its sensitivity? If you inject a 1-LSB change in
   RDBPOT's tie rule into the C only, how many seeds pass before it fires?
7. The TFLM oracle reads flatbuffers from your own hand-encoded exporter. Have you loaded a
   `.tflite` produced by TensorFlow's converter into mcugrad's simulator, or compared your
   exporter's output with the converter's for one model, to exclude a misreading shared by
   exporter and simulator?
8. On CIFAR, 2 images flip and accuracy is unchanged "because the flips cancel" (L295); unfused,
   1 image flips and accuracy moves by +0.01 (`tab:scale`). Is cancellation anything but chance,
   and should the sentence say so?
9. Static RAM is 23,880 B (`results/device.csv`) against a 7,840 B arena (`\ArenaMnistCnn`), so
   16,040 B (derived) is something else. Is RAM attributed by linker map as flash now is, and
   does TFLM's 28 KB contain the same harness RAM?
10. One static arena makes `model_run` non-reentrant. On the dual-core FreeRTOS ESP32-S3, what
    stops two tasks (or both cores) from running it concurrently, and how will the latency run
    pin the task and exclude the other core?
11. The deployed MNIST recipe is the 5-epoch one that L321 calls "not seed-robust"
    (`\SeedsMnistSgdBestValStd`=0.91 pp), while a 10-epoch recipe exists
    (`\SeedsMnistSgdEOneZeroBestValStd`=0.36 pp). Why deploy the weaker one, and does
    `tab:scale`'s MNIST picture hold for 10-epoch checkpoints?
12. Can a reader retrain the deployed checkpoints bit for bit from HEAD on Linux/x86, given that
    every committed CIFAR run predates `cd436c6` (N8)? If not, what does "regenerate" mean in the
    Artifact paragraph?
13. `int8ops.check_shift` rejects any requant shift outside [-31, 31], where TFLite's
    double-rounding `QuantizeMultiplier` has no clamp. Does mcugrad refuse graphs TFLM accepts,
    and did the check ever fire in fuzzing?
14. The emulated stack high-water marks (mcugrad 560-1,528 B against TFLM 1,128/2,128 B,
    `results/emulated.csv` `stack_bytes` and `results/notes/emulation.md`) are whole-program
    figures over different harness code. How much of each is `model_run` itself?
15. On ESP32-S3 mcugrad and onnx2c tie at 11 KB M+R for `mnist_cnn` and ESP-IDF platform is
    189 KB (`tab:linkmap`). What does the ESP32-S3 footprint row tell a reader that the RP2040 row
    does not, beyond correctness on a second ISA?

## 5. Updated scores (1-5, 5 best)

| Persona | Overall | Confidence | Novelty | Soundness | Presentation | Reproducibility |
|---|---|---|---|---|---|---|
| Systems, round 1 | 2 | 4 | 2 | 3 | - | 5 |
| **Systems, round 2** | **2** full track / **3** short or WiP track | 4 | 2 | 3 | 3 | 4 |
| ML/quant, round 1 | 2 | 4 | 2 | 3 | - | 4 |
| **ML/quant, round 2** | **2** | 4 | 2 | 3 | 3 | 4 |

Justification. Soundness stays at 3: linker-map attribution, symmetric baselines and the fuzzing
paragraph fixed real problems, but N1 (a false coverage sentence) and N2 (two compiler versions
in one evaluation, stale helper claims) are new defects of about the same weight. Novelty stays
at 2 and is now capped by the paper's own admission that the mechanism was reported first
(L94-98). Presentation is 3: more honest, harder to read (N3, N4). The systems reproducibility
score drops a point because training at HEAD no longer reproduces the committed checkpoints (N8)
and the size captures predate the current C (N2); the PENDING-cell discipline is still
exemplary. Overall moves only for short tracks, where a tight, honest measurement paper is the
right genre.

## 6. Recommendations per venue

**(a) DATE 2027 Late Breaking Results (2 pp + 1 p references, double-blind, deadline 2026-11-29
per `paper/notes/venues.md`).** *Weak accept, conditional on a rewrite rather than a trim.* An LBR
rewards one crisp, checkable result; the scale-precision characterization is that, and the
point that argmax agreement hides divergence is useful to an EDA/embedded audience. Keep the
mechanism (one equation), `tab:scale` extended with the committed CIFAR s1/s2 and ResNet-8
checkpoints (fix 5, which also makes N1 true), the TFLM agreement with its n, and one footprint
sentence from `tab:linkmap`. Drop the training section, the ResNet-8 caveats, the ablations and
all emulation beyond one clause. The title must start "Late Breaking Results:" and lose "Rule";
anonymise (N9). Without the helia citation and the characterization framing it would be
rejected as known.

**(b) PerCom 2027 Work-in-Progress (4 pp per older PerCom pages, format UNVERIFIED for 2027;
deadline 2026-11-17).** *Borderline, leaning reject on fit.* A WiP tolerates PENDING device cells
and 4 pages fit the story after the N6 cuts, but PerCom's audience wants a pervasive-computing
angle (on-device latency, energy, a sensing pipeline) and this paper measures none of it; a
compiler-numerics WiP is off-centre there. Submit only if a board arrives and the paper leads
with RP2040 latency and RAM; otherwise prefer the EDGE AI Foundation symposium or an LCTES WiP
(both rated 5/5 on fit in `venues.md`).

**(c) MLSys 2027 full paper (10 pp, double-blind, deadline 2026-10-30).** *Reject.* The novel
part is a measurement of an already-reported mechanism (helia #215) on 4 trained checkpoints of
2 small architectures, with no on-device measurement, no system technique that beats a baseline
on a metric MLSys weighs (the planner is TFLM's algorithm; the RAM win over a right-sized TFLM is
23 vs 28 KB) and no regime where accuracy moves. Ten pages would expose these gaps. Not before
device latency, ResNet-8 end to end with `ADD` against TFLM, and a scale study across several
real converters.

**(d) ACM TECS (journal; `paper/journal/main.tex`, 21 pages per `paper/journal/build/main.pdf`).**
*Major revision if submitted today; do not submit yet.* The journal draft already has what a TECS
referee values: background, the planner's adversarial sets, a Discussion and a reproducibility
section. A journal referee will, however, require the on-device table (J-L1529-1546) filled
rather than deferred, and will check N1, N2 and N8 line by line; a fully PENDING latency table
in a journal article is a reject-and-resubmit. With a board (RP2040 and ESP32-S3 latency for
mcugrad, TFLM-CMSIS and TFLM-ref), ResNet-8 end to end, the extended scale table and sizes
re-captured on the current C, it is a plausible accept as a careful systems-and-methodology
article.
