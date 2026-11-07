# REVIEW_LOG.md: simulated program-committee rounds on the CODAI 2027 abstract

Protocol (from the author's brief): after a full draft exists, spawn fresh reviewer subagents
(one on "fable", two on "opus"), give them only the anonymised PDF and the call text, ask for a
skeptical PC review (score, top 3 reasons to reject, poster questions), revise, repeat. Stop when
no reviewer raises a reject-level issue or after 3 rounds. Reviewer texts are kept verbatim in
`reviews/`. Before round 1, an opus consistency pass (`_consistency_check.md`) and a sonnet
compliance pass (`_compliance_check.md`) ran on the draft; their fixes are folded into the
pre-round-1 text.

## Round 1 (2026-11-05), PDF = anonymised build before the rewrite

| Reviewer | Model | Score | Verdict in one line |
|---|---|---|---|
| A (`reviews/r1_A.md`) | fable | 3 | Honest measurements, but the headline rests on the one board where the baseline has no SIMD, and no accuracy number on the page. |
| B (`reviews/r1_B.md`) | opus (runtimes) | 3 | Careful and honest, but the finding is already known and the speedup is over a weak CMSIS-NN target. |
| C (`reviews/r1_C.md`) | opus (testing) | 3 | Honest, but the rule is underspecified and the bit-exactness evidence thinner than the title. |

Reject-level issues raised (deduplicated), and what changed in the text:

| # | Issue (who) | Change made | Status |
|---|---|---|---|
| 1 | Bit-identity unquantified: how many images, what is hashed, who wrote the `.tflite` (A, B, C) | Added: "TFLM runs the same int8 graph, exported to `.tflite` by our own flatbuffer writer (the TFLite converter is not in the loop)"; "the same FNV-1a hash over every output byte"; image counts and accuracy in the table caption (1,000 MNIST, 400 CIFAR-10; 98.20% / 83.25%). | fixed |
| 2 | "the differential oracle at every stage is [new]" overclaims (A, B, C) | Reworded: "None of its components is new; what one codebase buys is a check between every pair of stages, and one of those checks produced the finding". | fixed |
| 3 | CMSIS-NN on an M0+ has no SIMD path; the headline is a SIMD-free artefact and the ESP32-S3 loss appears only as ratios (A, B) | Abstract now says "(Cortex-M0+, no SIMD)" and "on an ESP32-S3, TFLM's SIMD kernels stay faster"; body says "its CMSIS-NN build has no SIMD path on the M0+ and runs part of the work on the second core". | fixed (the title kept "Faster on a Cortex-M0+" until the author's decision after round 3) |
| 4 | Registered claim differs from the headline claim; registry not checkable (A) | Body: "committed three days before the first board capture" and "Beating the CMSIS-NN build is reported, not registered". The commit hash is omitted in the anonymised version and is in CLAIMS_LEDGER.md (34bd0a7, 2026-10-10). | fixed as far as a blind one-pager allows |
| 5 | Fuzz oracle is the authors' own simulator; inputs per model unstated; 11 compile failures unexplained (A, B, C) | Added "(989 compiled, 7,912 inputs)" and "The simulator shares the quantizer with the emitter, so TFLM is the independent oracle below". The 11 are generator-side rejections (`results/notes/fuzz_codegen.md`: "ok 989, rejected 11"), explained in DEFENSE_BRIEF.md; no room on the page. | partly fixed |
| 6 | The rule is not reproducible as stated: what precision is the derivation itself in? (C) | Now: "round every scale to float32, then derive the multiplier in double, as TFLM does"; and "TFLM derives $M_c$ from them in double". | fixed |
| 7 | "tflmc [11]" mis-cites MLonMCU (B, C) | Now cites both `tflmc` (the repository) and MLonMCU (the study). | fixed |
| 8 | onnx2c in soft float is a strawman (A, B, C) | Now "a float32 reference point in soft float"; not presented as an int8 competitor. | fixed |
| 9 | No clock, -O level, run count, spread (A, B, C) | Caption: "RP2040 at 125 MHz, -O3; median over five passes". Run-to-run spread (0.0%) is in the ledger, not on the page. | mostly fixed |
| 10 | "LOAD lower bound" undefined (A, C) | Now "the peak-liveness lower bound". | fixed |
| 11 | "2 change class at unchanged accuracy" is ambiguous and small; "silently disagrees ... on the class" oversells (A, C) | Abstract no longer says "silently disagrees on the class"; body says "small, but invisible to argmax-based acceptance tests". Whether the two flips are one each way or both wrong-to-wrong is not recorded in `results/scale_rounding.csv` (only `acc_f64 = acc_f32 = 0.8308`); DEFENSE_BRIEF.md says so. | fixed in wording; data gap noted |
| 12 | Missing artifact link (A, B, C) | Cannot be added to the anonymised version; the named version can carry a repository URL once the author decides to publish one. Not added. | open, author's call |
| 13 | ResNet-8 appears with no TFLM comparison (A, B) | Kept and stated as a limit; it is in the scale study because the study needs a residual graph. | unchanged, by design |

Not changed, with reason: reviewer A's question 3 (why onnx2c's float32 CIFAR-10 flash is only 65 KB
against our 61 KB). The linker map attributes 46,336 B of model constants to onnx2c against our
46,712 B (`results/sizes/linkmap.csv`), consistent with int8 weight initializers in the QDQ graph
that are dequantized at run time; that goes in DEFENSE_BRIEF.md, not on the page.

## Round 2 (2026-11-05), PDF = anonymised build after the round-1 rewrite

| Reviewer | Model | Score | Verdict in one line |
|---|---|---|---|
| D (`reviews/r2_D.md`) | fable | 3 | Honest, well-measured; headline comes from the one board/kernel pairing where it wins; acceptable as a poster if the title and Table 1 stop overselling. |
| E (`reviews/r2_E.md`) | opus (runtimes) | 3, leaning accept | "None is serious enough to reject a one-page workshop abstract"; title leads with its weakest claim. |
| F (`reviews/r2_F.md`) | opus (testing) | 4 | "Nothing rises to reject level"; "independent oracle" claims too much; float64 is not a "cost". |

Issues raised and what changed:

| # | Issue (who) | Change made | Status |
|---|---|---|---|
| 1 | Table 1 RAM is against the shipped arena; the fair figure exists only in prose (D, F) | Table 1 now prints the tightened-arena RAM in parentheses beside the shipped figure for both TFLM rows (29.4 / 59.2 KB and 28.9 / 58.7 KB); caption says it is arithmetic on the logs. | fixed |
| 2 | Title's "Faster on a Cortex-M0+" rests on the reported-not-registered CMSIS-NN comparison (D, E) | Left to the author during the rounds; decided after round 3: the title now leads with bit-identity and the float32-scale finding ("Train-to-C99 Int8 Inference Bit-Identical to TFLM, and the Float32 Scales It Depends On"). | fixed (author's decision, 2026-11-05) |
| 3 | "TFLM is the independent oracle" overstates: TFLM consumes our own scales (E, F) | Now "Simulator and emitter share the quantizer, so TFLM below checks the integer program, not the quantizer". | fixed |
| 4 | "we measure what that omission costs" treats float64 as wrong (F) | Now "we measure how far the two choices diverge". | fixed |
| 5 | 1,000 CIFAR-10 images in Sec. 2 vs 400 in Table 1 looks inconsistent (E, F) | Sec. 2 now says "On the host it agrees with the simulator on ..."; the table caption says "embedded test images". | fixed |
| 6 | "a differential check between every pair of stages" means adjacent pairs (F) | Now "between adjacent stages". | fixed |
| 7 | Single-core CMSIS-NN number; what tflmc would show; why onnx2c's accuracy equals int8's; whether unfused captures match (D, E, F) | Answered in DEFENSE_BRIEF.md Q13, Q17, Q18, Q21; no room on the page. | brief |
| 8 | No ESP32-S3 table, no absolute ESP32-S3 latencies (D, E) | Not added: no space on one page; the ratios are stated with the direction made explicit. Full-paper item. | unchanged |
| 9 | Thin novelty (D) | Unchanged: the abstract claims a measurement, not a mechanism, and says so. | unchanged, by design |

Stopping rule: two of three round-2 reviewers found no reject-level issue; one (D) listed the title
and the table. The table is fixed; the title is left to the author. A third round was run on the
revised page to confirm no new reject-level issue appeared.

## Round 3 (2026-11-05), PDF = anonymised build after the round-2 fixes

| Reviewer | Model | Score | Verdict in one line |
|---|---|---|---|
| G (`reviews/r3_G.md`) | fable | 3 | The float32-scale finding earns a poster; the speed headline is against an interpreter on a core without vendor SIMD. Its most serious point is marked "not reject-level for a one-pager"; the rest are weaknesses. |
| H (`reviews/r3_H.md`) | opus (runtimes) | 4 | "An honest abstract with real hardware results"; no code-generator baseline is "a serious weakness, but not reject-level". |
| I (`reviews/r3_I.md`) | opus (testing) | 4 | "Honestly scoped"; "nothing here is reject-level for a one-page workshop abstract". |

Issues raised and what changed:

| # | Issue (who) | Change made | Status |
|---|---|---|---|
| 1 | "a fraction of the flash and RAM" overstates RAM once the arena is tightened (24 vs 29.4 KB) (H, I, G) | Abstract now says "in less flash and RAM". | fixed |
| 2 | No int8 code-generator baseline (tflmc, microTVM AOT, TinyEngine) (G, H) | Not possible on this page or without new measurements; recorded as the first control to run for the full paper (NEXT_PAPER_NOTE.md, GATE_STATUS.md). DEFENSE_BRIEF.md Q17 answers it honestly. | open, full paper |
| 3 | Models never described; MACs/params absent (G, H) | Caption names "MNIST CNN" and "CIFAR-10 MobileNet"; parameter counts (9,122 and 38,602) did not fit. DEFENSE_BRIEF.md Part 1. | partly |
| 4 | Pre-registered latency bar (reference kernels) is low (G) | Unchanged: the claim was registered before the data and the body says the CMSIS-NN comparison is reported, not registered. | by design |
| 5 | Title covers kernels only, since TFLM consumes our quantized graph (H) | Body states "the TFLite converter is not in the loop". The retitled abstract still says "Bit-Identical to TFLM", with that scoping in the body. | scoped in body |
| 6 | Rule still leaves out operation order, tie handling, bias scales (I) | One page cannot hold it; DEFENSE_BRIEF.md Q9 and Q10 give the exact derivation and point to `mcugrad/quant/quantize.py`. | brief |
| 7 | Reference formatting: ref [1] repeats its URL; a URL breaks across the page (I) | Cosmetic; BibTeX entry `heliacoretester215` has the URL in two fields. Fix in `../refs.bib` before camera-ready. | cosmetic, open |

## Stopping decision

After round 3 no reviewer raises a reject-level issue (two explicitly say so; the third marks its
strongest point "not reject-level"). Scores moved from 3/3/3 (round 1) to 3/3/4 (round 2) to
3/4/4 (round 3). The remaining objections are the ones a one-page abstract cannot answer and the
full paper must: an int8 code-generator control (tflmc), model descriptions with MACs, an ESP32-S3
table. The title was changed after round 3, on the author's decision, to lead with bit-identity
and the float32-scale finding; the retitled PDFs were not re-reviewed (the body is unchanged).

## Round 4 (2026-11-07): one fresh opus reviewer, PDF + call only (`reviews/r4_J.md`)
Score: accept (confidence 4/5). Reject-level issues: none, so no second round. Fixed in body.tex: M2 (named the MobileNet and its full test set), M3 (TFLM re-derives multipliers, so it is the independent check, not 'only the integer program'), M4 ('reported, not registered' -> 'not among the pre-committed legs'), M5 (CMSIS-NN build runs on two cores). M1 (co-author placeholder) is the author's. Minor items left as is: ratios come from unrounded medians; ESP32-S3 numbers stay in prose for space.
