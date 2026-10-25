# Revision round 3, conference paper (`paper/main.tex`), 2026-10-21

Build: `tectonic -X compile --keep-logs --outdir build main.tex` -> 9 pages (was 10); body ends at the top of
the right column of p.7 (about 6.6 pp; was 6.7 pp with two more tables); 0 Overfull (was 0); no undefined
reference or citation. Abstract 210 words, 7 numeric macros. Every macro used (171) exists in `tables/numbers.tex`.

FINALIZE markers: `% FINALIZE-SCALE:` at main.tex line 309 (scale-study coverage sentence, Sec. V-A);
`% FINALIZE-EMU:` at line 536 (the one Xtensa-emulation sentence, Sec. V-F).

## Changes, section by section

1. Front matter: title per D1 with `\hypersetup{pdftitle=...}` (D1; writing 2 T1; claims A1; N4). Affiliation
   "Independent researcher", e-mail kept (D16; A2; N9). Keywords per writing 7.2 (D16).
2. Abstract: rewritten from writing 1.2 (D2): CMSIS-NN build runs part of CIFAR-10 on both cores (D2a; A4);
   RAM leg decided on shipped arena, holds in `\DevClaimRTightHolds` of 4 tightened (D2b); no ESP32-S3
   reference-kernel ratio (D2c; B1); "dependency-free" dropped (A3); flash pair dropped (writing 1.2 six-macro variant).
3. Introduction: Fig. 1 moved here (writing 3.2); MCUNet "interpreter-based frameworks" (F1, A7); EON numbers
   cited to `edgeimpulse_eon`, "up to 35%", vendor-reported (F2); MLonMCU 15-74 kB at equal simulated instruction
   count (F3); "Most consume" (E5 hedge); Flashlight wording (F16; C-26); generator list moved out (writing 3.5a);
   standard-library-only core, numpy for datasets (A3); float32 scale claim cited to `tfliteschema` (E1, F10),
   spec disclaimer cited (F9); helia described as same derivation, not same mismatch (M4); "finding of Sec. V-A"
   (C-18); contributions inline: characterization of a reported mechanism with macro-driven coverage (D8, A8, N1),
   graph-level planner ablation (A9, C-7), claim with protocol departures. Claim paragraph moved to IV-A
   (writing 3.5c/d, cut 13).
4. Related work: CMSIS-NN cited to `cmsisnn_gh` for bit-exactness (F24); NNoM/TinyMaix "lightweight C inference
   libraries" (F23); CMix-NN out of the PULP sentence (F19); microTVM "from a pre-trained model" (F22); Glow/TinyIREE
   softened (F21); MicroAI added (E5); Cruz Romero added (E4); helia = arithmetic half, mcugrad = input half (M4, m9);
   PTQ-remedies sentence moved out (writing 3.5l); memory-planning and benchmarking paragraphs compressed;
   on-device-training clause and its citation dropped (budget).
5. Sec. III: planner paragraph after quantization, "The emitter plans the int8 activations" (C-28); run-on after
   figure removed (C-27); IR check states n (A11); reassociation wording (C-39); multipliers derived in double from
   float32 scales "as TFLM derives per-channel multipliers" (M4); simulator-accuracy claim pointed to its check
   (m17); libgcc text per audit: no external symbol on Xtensa or for mnist_cnn, `__aeabi_idiv` for cifar_mobilenet
   on the M0+, routed to the hardware divider (D7, A12, M9).
6. Setup: ResNet-8 role stated once (writing 3.5m, m13, A27); seed-0 mnist_cnn/cifar_mobilenet deployed (m13);
   boards: "no divide instruction but a hardware divider" (C-9, m1, A13), versions, chip revision, PSRAM unused
   (A13, m15), ESP32 (LX6) introduced: outside the claim, onnx2c cifar does not link, hence three [MEASURE] cells
   (D19, C-10, A31); KB defined; embedded test set defined; size from flashed ELF, ESP32 from firmware-printed values
   (A13, A46); M+R defined (C-17).
7. IV-A "Registered claim and device protocol" (new): claim paraphrase with commit 34bd0a7, dates, right-sizing
   clause (C15 of staleness; writing 3.5d; A10 scope sentence; C-24); acceptance-test framing (M2.1). Capture path
   via the two runners, rep2 capture, collect_static/make_tables, `make measure` not used, harness_version=2 =
   c97ca91 + 38b9d35, no fin-m2 tag, ESP8266 edit compiled out, no capture discarded (D5, A15, A16, A22, B2b/c).
   Harness details kept (timers, BENCH_RUNS=5, warm-up, hash with runs-equal flag equals host, GPIO) (D5, A17,
   C-35); stack = whole-run mark used for R (A18, B2d). Like-for-like: ESP32-S3 kept assertions, ratios are upper
   bounds, evidence note cited (D3, A20, B1); ESP-NN -O2 (m18); arena not right-sized, shipped capacities via macros
   (D4, A21, B2a); CMSIS-NN dual-core worker, ESP task pinned to core 0, ESP-NN dual-core off (D6, A4, M1, m3).
   Baselines: four builds (A23); TFLM-ref = interpreter plus portable kernels (D13, M7).
8. V-A scale: tflite schema cite; method "variant whose C output is bit-identical to TFLM's" (C-19); coverage
   sentence with ScaleRndTrained*/Randinit* macros, no seed enumeration, FINALIZE-SCALE marker (D8, A24); weight
   diffs via `\ScaleRndTrainedWeightsDiff` instead of a fixed parenthetical (A24); trained max-rel macro (A25);
   arithmetic explanation of the 99% (M5); "flips cancel" replaced (D8, A26, C-21, M5); unfused multiplier counts
   as macros instead of "three times"; rule restated as inputs-and-arithmetic condition (M4, D8); scope sentence
   (C-22, A27).
9. V-B training: deployed best epoch = last via macros (M6); seeds 1-2 resume noted (M6); ResNet-8 one clause
   (writing 3.5m); "favorable" (C-25).
10. V-C quantization: binomial CI kept, noise attributed per Jordan (D14, F17); seed-spread comparison and
    Bouthillier/Picard cites removed (M6 category error); C-40 wording; "every image compared" (A28, C-29, m17).
    Fuzzing per D9 (989/1000, 0 bytes, 11 pad-value refusals, re-run 2026-10-21) with bug list (C-30, A29).
11. V-D footprint: tab:device dropped (D10, writing 6.5, C-5, C-6, A30, A31); tab:linkmap caption of flashed
    images (D10, A14, writing 6.2); constants wording (A32); runtime-code gap sentence (C-31); TFLM-ref gap =
    interpreter plus portable kernels (M7); ESP32-S3 tie with onnx2c via macros, broken \ref removed (D10, D19,
    N10a, A33, m7, m14); host tight-arena figure labelled as host, never flashed (D4, C11 claims); onnx2c QDQ
    defined (C-32). tab:ablations dropped, ablations in prose (D10, A35, C-33): planner graph-level (C-7), fusion
    latency as the reason to fuse, paired McNemar result for both models (D11, A36, M6).
12. V-E on-device: CMSIS-NN ratios with dual-core qualifier (D6, A43); ESP32-S3 ref ratios as upper bounds, LX6
    and RP2040 as like-for-like, leg L holds either way, evidence note cited (D3, A5); LX6 ESP-NN portable-C
    ratios; "beats every scalar int8 kernel set, loses only to ESP-NN SIMD" (D13, M7); onnx2c LX7 cause = MAC loop,
    not requantization (D12, M8); peak RAM with shipped arena and used arena, tightened R via macros labelled as
    arithmetic (D4, A44, C-1); hash identity across 3 boards x 3 runtimes, RP2040 rests on 32-bit hash, S3 dumps
    (D20, A17); onnx2c cross-board hash/accuracy difference (D12, A34, M8); verdict counts without "reads holds"
    (C-15, C-16); departures summary (A6). Fig. 2 caption: dual-core, inflated S3 ref bars, LX6 outside claim, no
    repo path (A42, writing 6.2); width 0.88\textwidth (budget). tab:latency caption: run-median, whole-run stack,
    tflm/tflm_ref meaning, LX6 outside claim, [MEASURE] = does not link (D19, A45, m11, C-13, C-14).
13. V-F emulation (moved after device results): "no board available" and false re-run sentence deleted, ORCHESTRATOR
    comment deleted (D7, A37, A40, C-2, C-34); bit-identity on both ISAs; libgcc division wording (D7, A38);
    ARMv6-M counts at -O3/NDEBUG, emulated ratio within `\EmuDevRatioMaxAbsDiffPctArm`% of RP2040 (D7, A41);
    Xtensa provenance and gap in one sentence with FINALIZE-EMU (D7); mixed-ISA range dropped (A39); absolute counts,
    calibration and Xtensa fusion counts dropped (writing cut 1; M9). "instruction counts, not latency" once.
14. Limitations: ESP-NN 43x prediction deleted (D13, C-3, M7); dual-core statement and rpi2024tflm rephrased (D6,
    A4, F14); variance paragraph (D14, M2.4-6, Chhetri "measurement variance"); interrupts as proportional bias
    (C-12, m2); peak RAM lower bound (m5); stale re-capture sentence dropped (D10, A46, C10); scale scope copy
    removed (writing 3.5j, A47). Artifact: `make -C paper tables figures`, regenerated sizes/maps, evidence note,
    deployed-checkpoint commits b777998/7ffe60f, retraining only statistical, dirty trees (D18, M10, A48); literal
    \todo{MEASURE} removed (D19, C-13).
15. Conclusion: non sequitur removed, ESP-NN result stated, no S3 ref ratio, RAM leg tightened (A48, C-4, m19, D2c).

## Report items deliberately not applied

- Verdict table and macro-built latency table (writing 3.5g): project rule "every table is \input from
  paper/tables"; verdicts given in prose instead.
- Regenerated two-panel Fig. 2, board-major tab:latency, n/l marker, linkmap header, quant/planner table labels,
  stack max over reboots, us_max column (writing 6.3/6.4/6.6a-e, C-13 generator part, m4, m16): need
  bench/make_tables.py or make_figures.py, not in scope.
- Fig. 1 node order and check wording (writing 6.6): paper/figures/pipeline.tex is not mine to edit; text now
  describes planning after quantization while the figure still shows the old order.
- Appendices (writing 3.5f/g): IEEE conference has none (D17); emulation shortened instead.
- New macros \DevRunSpreadPctMax, \DevRebootDeltaPctMax, \DevEspStallPct*, ESP32-S3 dump counts (M2, M8, M7):
  do not exist; variance paragraph uses per-cell spread macros, frequency sweep and reboot delta not quantified.
- Fifth leg state "deviation", committing sdkconfigs (B1 remedies 3-4): generator/evidence work.
- F4 (CMSIS-NN 4.6x on M7): no such sentence in the conference. F18 (Bouthillier "comparable to"): sentence
  removed per M6, citation dropped. F20 (DORY/Deeploy): unverifiable, wording kept. E2, E3, E6: journal-only (D15).
- M6 per-seed CIFAR table, cycles-per-MAC table (M7), FMA root cause detail beyond one clause (M8): budget.
- Writing 7.4 acknowledgment rewording: D16 keeps the acknowledgment as is.
- A22 note that ESP32 logs print the ESP32-S3 board string: cut for budget (provenance detail).

## Unresolved

- Body is about 6.6 pp, slightly over the 6.5 pp target; total is 9 pages. Further cuts would start removing
  disclaimers or decision items.
- tab:scale will grow when the background scale run merges its last rows; recheck the page count then.
