# Response to reviewers: point-by-point template

Covers every weakness in round 1 (`paper/notes/review_internal.md`: S1-S9 systems, M1-M9
ML/quantization) and round 2 (`paper/notes/review_round2.md`: N1-N10). For each: the response
as it would go to a committee, then either **Changed** (the revised sentence, quoted from
`paper/main.tex` at `25b3eeb`, macros left as in the source) or **Not addressed because ...**
with the experiment that would address it and an effort estimate.

Effort scale (estimates, not measurements): **S** under an hour of editing; **M** a few hours of
work; **L** a day or more, mostly unattended compute; **XL** needs hardware we do not have.
Every number below is read from `paper/tables/numbers.tex` (macro named), `paper/tables/*.tex`,
`results/*.csv`, `results/logs/`, `results/sizes/` or `results/notes/`; "(derived)" marks
arithmetic. `Lnnn` = line in `paper/main.tex`.

Suggested text marked **Proposed** has not been applied to the paper; all edits to numbers go
through `bench/make_tables.py`.

---

## Round 1, Reviewer 1 (systems)

**S1. No timing on a real core; the abstract led with an unexplained emulated ratio.**
Response: We agree that instruction counts are not latency. The abstract now quotes ARMv6-M only,
labelled as counts against TFLM's portable kernels, and the Xtensa figure is confined to Sec. V-E
with its caveats.
Changed (L62-64): "Under ARMv6-M emulation it retires
\EmuArmRatioMnistCnn--\EmuArmRatioCifarMobilenet$\times$ fewer instructions per inference than
TFLM with reference kernels (instruction counts, not latency), with logits bit-identical to the
host build."
Not addressed because no RP2040 or ESP32-S3 board is available: on-device latency, and the
explanation of the Xtensa ratio (now `\EmuXtRatioMnistCnn`=8.41).
Experiment: flash the existing images and run the procedure in `results/MILESTONE_7.md` /
`MILESTONE_8.md` (fills `results/device.csv`); for Xtensa, rebuild the ESP-IDF app at `-O3`
(or ARM at `-O2`) and re-run `bench/run_emulated.py` for the 4 Xtensa rows (round-1 fix 17).
Effort: device XL (board) then M; Xtensa flags M.
Also fix (S): the range prints descending ("3.64--3.05"); swap the two macros.

**S2. The abstract chose the weaker baseline per metric.**
Response: Fixed; both baselines are now given for both metrics.
Changed (L57-61): "On the RP2040 the generated MNIST model needs
\LinkmapRpMcugradMnistCnnModelRuntimeKb\,KB of model and runtime flash (from the linker map)
against \LinkmapRpTflmMnistCnnModelRuntimeKb\,KB for TFLM and
\LinkmapRpOnnxTwocMnistCnnModelRuntimeKb\,KB for the onnx2c code generator, and
\StaticRamRpMnistCnn\,KB of static RAM against \StaticRamRpTflmMnistCnnTightArena\,KB for TFLM
with a right-sized arena and \StaticRamRpOnnxTwocMnistCnn\,KB for onnx2c's float build."

**S3. "Model-only flash" was mostly platform; the limitation about the linker map was stale.**
Response: Flash is now attributed per link by the GNU `ld` map, and runtimes are compared on
model plus runtime.
Changed (L232-236): "The GNU \texttt{ld} map of each link attributes every flash byte to the
\emph{model} (weights, requantization tables), the \emph{runtime} (kernels, interpreter), the
\emph{platform} (SDK, C library, harness) or the embedded \emph{test set}, which is identical
across runtimes~\cite{banbury2021micronets}; the groups sum to the ELF total to the byte.
Runtimes are compared on model plus runtime."
Remaining: the captures predate the current kernels (see N2).

**S4. The planner contributes nothing measurable; "planner off" is a strawman.**
Not addressed because the conference text still describes the hill-climb as a refinement and
compares against no reuse (L189-192, L447-450).
Proposed (S): replace L189-192 with "The emitted plan is TFLM's size-descending first-fit. A
USMP-style hill-climb is available, but first-fit already reaches the LOAD bound on every graph
here, so it never iterates; on two hand-built adversarial lifetime sets it does reach the bound
where first-fit does not (Sec. ...). The ablation therefore bounds what buffer reuse buys, not
what our planner adds over TFLM's." The adversarial sets are already in the journal (J-L582-586,
from `results/MILESTONE_4.md`); they need `make_tables.py` macros before the conference can cite
them.
Experiment for a real comparator: dump TFLM's own activation placement for both models on the
host (TFLM can print its memory plan) and report activation bytes against `\ArenaMnistCnn`=7,840
and `\ArenaCifarMobilenet`=20,480. Effort: M.

**S5. Cross-runtime bit-exactness was stated more broadly than tested.**
Response: The claim now carries its n and excludes what was not tested.
Changed (L54-56): "With scales rounded to float32 first, the generated C agrees with TFLM's
reference kernels on every logit of the \HostTflmNMnistCnn\ MNIST and \HostTflmNCifarMobilenet\
CIFAR-10 test images compiled into the firmware; residual addition and the ResNet-8 model are
not yet covered by that check."
Not addressed because no new comparison was run: `ADD` against TFLM, all 10,000 images on the
host, and CMSIS-NN/ESP-NN TFLM against TFLM-ref.
Experiments: (i) quantize, emit and export ResNet-8, run `compare_tflm_host.py` (round-1 fix 6),
effort L; (ii) run the host TFLM comparison over all 10,000 test images (host only, no firmware
limit), effort M; (iii) run the existing RP2040 CMSIS-NN TFLM image under the Cortex-M0 QEMU
machine and diff its logits with TFLM-ref (round-1 fix 7), effort M-L.

**S6. Generality: two deployed models, CNN ops only.**
Not addressed because ResNet-8 has not been quantized or emitted.
Experiment: round-1 fix 6 (ResNet-8 end to end: quantize, emit, host bit-exact, TFLM, both
boards' sizes). Gives a third device row and the first `ADD` check. Effort: L.

**S7. The fuzzing story was undersold.**
Response: The campaign is now reported with its scope and its blind spot.
Changed (L376-378): "All \FuzzModels\ models compiled cleanly, and \FuzzBytesDiff\ of
\FuzzBytes\ output bytes over \FuzzInputs\ inputs differed from the simulator." and (L504-507):
"The random-model fuzzer (Sec.~\ref{sec:fuzz}) is narrower than NNSmith~\cite{liu2023nnsmith}:
it draws only operators the compiler supports, runs no sanitizer or cross-compiler, and compares
against the same simulator, so a bug shared by the simulator and the C kernels would escape it."
Remaining: re-run on the current kernels (N2).

**S8. Scalar kernels against vendor kernels conflate kernel quality with interpreter overhead.**
Response: Acknowledged; the reference-kernel TFLM builds exist to separate the two once a board
is available.
Changed (L496-498): "The kernels are scalar C, so against CMSIS-NN or ESP-NN TFLM builds a
latency gap would mix kernel quality with interpreter overhead; the reference-kernel TFLM builds
exist to separate them."
Not addressed beyond that because it needs a board. Experiment: on-device latency for `mcugrad`,
`tflm_ref` and `tflm` (interpreter share = `tflm_ref` vs `mcugrad`; kernel share = `tflm` vs
`tflm_ref`). Effort: XL then M.

**S9. Minor: "TODO Affiliation"; the abstract range mixed two ISAs.**
Partly addressed: the abstract range is ARMv6-M only.
Not addressed: the author block (L40) still reads "TODO Affiliation", and Sec. V-E still prints
the mixed range (L475-476: "the lower end of the \EmuRatioMin--\EmuRatioMax$\times$ range").
Proposed (S): fill the affiliation (or anonymise, N9); delete "the lower end of the ... range"
and "the upper end".

## Round 1, Reviewer 2 (ML / quantization)

**M1. The novelty of the main finding is thin; "Rule" oversells a conformance requirement.**
Response: We agree and have repositioned the contribution as a characterization, citing the
prior report of the same mechanism.
Changed (L94-98): "A CMSIS-NN kernel-test generator recently hit and fixed the same multiplier
mismatch~\cite{heliacoretester215}. We do not claim the rule as new; we characterize
systematically how often it changes multipliers, activations, logits and classes, and show its
end-to-end effect in a compiler that adopts it."
Not addressed: the title still ends "and the Scale-Precision Rule for Cross-Runtime
Bit-Exactness" (see N4).

**M2. The trained part of the scale study is small and skips committed checkpoints.**
Not addressed because the overnight run was not done; `tab:scale` still has 8 graphs from 4
checkpoints (`\ScaleRndTrainedModels`=8) and gives no interval.
Experiment (round-1 fix 5): `python3 bench/bench_scale_rounding.py --weights
results/weights/cifar10-sgd-s1.mcg results/weights/cifar10-sgd-s2.mcg
results/weights/cifar10_resnet-sgd-s0.mcg --fusion both`, plus the 10-epoch MNIST seeds; then
add Clopper-Pearson intervals per row in `make_tables.py`. Moves trained coverage from 2 to 3
architectures and puts a trained residual `ADD` in the table. Effort: L (compute), S (intervals).

**M3. Checkpoints are selected on the test split.**
Partly addressed: the selection is disclosed, with the epoch-selection bound.
Changed (L343-345): "Every run keeps the checkpoint with the best accuracy on the test split,
which also serves as the validation set; on every completed run, best and final-epoch accuracy
differ by at most \TrainBestFinalMaxGap\,pp, so this selection does not inflate the reported
numbers."
Not addressed: the last clause overreaches (N7), and final-epoch accuracy is not reported as
primary. Proposed (S): "...differ by at most \TrainBestFinalMaxGap\,pp, which bounds the effect
of epoch selection; recipes were not tuned on a held-out split." Final-epoch accuracies are in
`results/train_curves.csv` and the logs (zero compute).

**M4. The seed analysis is weak and confounded by resumes.**
Partly addressed: five 10-epoch MNIST seeds were added, and the resume procedure is disclosed.
Changed (L324-326): "With ten epochs, \SeedsMnistSgdEOneZeroN\ seeds give
\SeedsMnistSgdEOneZeroBestValMean\,$\pm$\,\SeedsMnistSgdEOneZeroBestValCi\% (95\% t-interval;
std \SeedsMnistSgdEOneZeroBestValStd\,pp; worst seed \SeedsMnistSgdEOneZeroBestValMin\%), so the
short schedule, not seed~1 itself, caused most of the spread." Footnote: "SGD momentum was reset
to zero at each resume. Every resume is recorded in the run logs."
Not addressed: CIFAR per-seed values are not in the text, and the n=3 t-interval remains.
Proposed (S): append "(seeds 0-2: \TrainCifarOneZeroSgdSZeroBestVal, \TrainCifarOneZeroSgdSOneBestVal,
\TrainCifarOneZeroSgdSTwoBestVal\%; seeds 1-2 were resumed once, seed 0 was not)". Separating seed
from resume needs two un-interrupted CIFAR reruns. Effort: L (about two 40-epoch runs; seed 0 took
`\TrainCifarOneZeroSgdSZeroWallHours`=42.3 h).

**M5. ResNet-8 at 86.11% invites an unsupported MLPerf Tiny comparison.**
Response: Fixed.
Changed (L336-338): "Being retrained in mcugrad, with BatchNorm in place of convolution biases,
and selected on the test split from a single seed, it is not a closed-division model; we make no
MLPerf Tiny quality claim and do not report its int8 accuracy."

**M6. No QAT, one calibrator, tiny models.**
Not addressed because it is outside the paper's claim: the study is about multiplier derivation
given a set of scales, not about calibration quality. Disclosed (L499-501): "mcugrad supports
small static-shape CNNs only, with host-side training and global min/max calibration".
Experiment: re-run `bench_scale_rounding.py` with a percentile and an MSE calibrator on the
same checkpoints to show the incidence is calibrator-independent (different scales, same
mechanism). Effort: M to implement two calibrators, L compute. QAT: not planned.

**M7. Unpaired, under-powered accuracy differences stated causally.**
Not addressed. L455-456 still reads "Accuracy drops by \CodegenMnistCnnNofuseAccDrop\ and
\CodegenCifarMobilenetNofuseAccDrop\,pp from the extra rounding" (one and two of 1,000 images,
derived).
Proposed (S): "Accuracy differs by one and two of 1,000 images, below what this n resolves."
Experiment (round-1 fix 12): record per-image argmax in `bench_quant.py`/`bench_codegen.py` and
report McNemar for fp32 vs int8, per-channel vs per-tensor and fused vs unfused. Effort: M.

**M8. Inconsistent denominators.**
Partly addressed: the abstract, `tab:scale` ("Full 10,000-image test sets") and `tab:quant`
("on the full 10,000-image test sets") state n.
Not addressed: the fusion-ablation accuracy sentence (L455) has no n. Covered by the M7 proposal.

**M9. Minor: "no reported accuracy" next to a +0.01 pp delta.**
Not addressed. L314-315: "Re-running every bench after the fix changed emitted constants and no
reported accuracy." `tab:scale` shows +0.01 for `cifar10-sgd-s0-nofuse`.
Proposed (S): "...and no accuracy reported for the emitted models."

## Round 2 (area chair)

**N1. False coverage claim: "over every checkpoint we trained" (L102; J-L134, J-L148), and
"three architectures" (L507).**
Not addressed yet; this is the highest-priority fix.
Option A (S, now): change L102 to "A measurement, over four trained checkpoints of two
architectures and \ScaleRndRandinitModels\ untrained controls of three, of how often ..." and
L507 to "covers two trained architectures (three including untrained controls)".
Option B (L, preferred): run M2's experiment so the original sentence becomes true.

**N2. Version skew: size tables from the C before `5f51cf3`, instruction counts from the C
after it; stale libgcc-helper text; fuzzing predates the rewrite.**
Not addressed because the rewrite landed after the size capture.
Experiments: (i) rebuild every firmware image and re-run `bench/collect_static.py` and the
linker-map attribution so `results/sizes/` and `results/device.csv` match the current
`model.c`, effort M; (ii) re-run `make fuzz` at the committed seed count, effort L (unattended);
(iii) re-derive the helper list with `arm-none-eabi-nm -u` and update L211-212 and L465-467.
Proposed (S, for iii): L211-212 "...and on the Cortex-M0+ references at most \texttt{libgcc}'s
integer division helper (the requantization multiply is split into 16-bit products there)";
L465-467 "The requantization path, including its 16-bit split on ARMv6-M, is therefore exact on
both targets." (`arm-none-eabi-nm -u` on today's objects: no helper for `mnist_cnn`,
`__aeabi_idiv` for `cifar_mobilenet`; recompute before submission.)

**N3. Abstract readability and over-hedging.**
Not addressed. Proposed (S): a five-sentence abstract that leads with the result and keeps two
numbers per claim: (1) the gap a single codebase closes; (2) the finding with 32 of 10,000 images
and 2 flips; (3) the rule and the TFLM agreement with its n; (4) one footprint sentence
(14 vs 93 KB M+R flash; 23 vs 28 KB RAM vs right-sized TFLM); (5) "On-device latency is pending
a board." Move the onnx2c figures, the emulated ratio and the `ADD` caveat to the body. Cut the
ResNet-8 paragraph (L331-338) to one sentence or drop ResNet-8 training from the conference
version, keeping it in the journal.

**N4. Title contradicts the introduction ("Rule" vs "We do not claim the rule as new").**
Not addressed. Proposed (S): "mcugrad: A Differentially Tested Train-to-C99 Pipeline for Int8
CNNs on Microcontrollers, and How Often Scale Precision Breaks Cross-Runtime Bit-Exactness".
(Also answers QA E8 on "verifiable".)

**N5. Unsupported generalization: "an ONNX float64 initializer".**
Not addressed. Proposed (S): "Any converter or runtime that derives multipliers from
higher-precision scales than the ones it stores, as mcugrad's own quantizer did and as a CMSIS-NN
test generator did~\cite{heliacoretester215}, builds the same kind of program."
Experiment to restore the broad claim: survey three converters (e.g. a Python PTQ tool, an ONNX
quantizer, a vendor compiler) for where multipliers are derived, and reproduce one mismatch
against TFLM. Effort: M-L.

**N6. Page budget; two flash tables.**
Not addressed. Proposed (M, needs `make_tables.py`): drop `tab:device`, add static RAM and arena
columns to `tab:linkmap`, and remove L411-412's justification sentence. For the DATE LBR, keep
`tab:scale` only and put footprint in one sentence.

**N7. Overreach on test-split selection.** See M3 (same proposed sentence). Effort: S.

**N8. Training not reproducible from HEAD (all committed CIFAR runs predate `cd436c6`).**
Not addressed. Proposed (S): in the Artifact paragraph, "Training logs record the git SHA of the
code that produced each checkpoint; the fp32 kernels changed after the CIFAR-10 runs (explicit
\texttt{fmaf}, \texttt{-ffp-contract=off}), so bit-identical retraining requires checking out
that SHA. Everything downstream of the committed weights regenerates bit-identically at HEAD."
Experiment: retrain MNIST seed 0 at HEAD and at its logged SHA; report whether weights match
and how far accuracy moves. Effort: M (`\TrainMnistSgdSZeroWallHours`=1.1 h per run).

**N9. Anonymity for double-blind venues.**
Not addressed. Proposed (S): an `\anon` switch in `main.tex` that replaces the author block and
the system name, and an anonymised artifact mirror. Repository paths in the text become
"(artifact: notes/tflm_mismatch)".

**N10. Minor.**
(a) ESP32-S3 "same ordering": Proposed (S): "The ESP32-S3 rows show the same ordering against
TFLM (\LinkmapEspMcugradMnistCnnModelRuntimeKb\ against \LinkmapEspTflmMnistCnnModelRuntimeKb\,KB
...); against onnx2c the two tie." (b) Journal inline numbers: add macros for the adversarial
planner sets in `make_tables.py` from `results/planner.csv` or a new CSV, effort M. (c) Port the
adversarial planner sentence from the journal to the conference once (b) exists (see S4).

---

## Summary table

| ID | Status | Action | Effort |
|---|---|---|---|
| S1 | partly | device latency; Xtensa `-O3`; fix range order | XL / M / S |
| S2 | done | - | - |
| S3 | done | re-capture (N2) | M |
| S4 | open | rewrite L189-192; TFLM placement dump | S / M |
| S5 | partly | ResNet-8 vs TFLM; 10,000 images; CMSIS-NN under QEMU | L / M / M-L |
| S6 | open | ResNet-8 end to end | L |
| S7 | done | re-run fuzz (N2) | L |
| S8 | open (inherent) | board | XL |
| S9 | partly | affiliation; drop mixed range | S |
| M1 | partly | retitle (N4) | S |
| M2 | open | extend `tab:scale`; intervals | L / S |
| M3 | partly | fix clause; final-epoch primary | S |
| M4 | partly | list per-seed values; un-interrupted reruns | S / L |
| M5 | done | - | - |
| M6 | open (scoped out) | two extra calibrators | M + L |
| M7 | open | rewording; per-image McNemar | S / M |
| M8 | partly | n in ablation sentence | S |
| M9 | open | rewording | S |
| N1 | open | Option A now, Option B later | S / L |
| N2 | open | re-capture sizes, re-run fuzz, fix helper text | M / L / S |
| N3 | open | abstract rewrite | S |
| N4 | open | retitle | S |
| N5 | open | narrow sentence; converter survey | S / M-L |
| N6 | open | merge tables | M |
| N7 | open | see M3 | S |
| N8 | open | artifact sentence; MNIST retrain check | S / M |
| N9 | open | anonymised build | S |
| N10 | open | three small edits | S / M |
