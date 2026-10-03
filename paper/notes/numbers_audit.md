# Numbers audit (reproducibility)

Date 2026-10-04. Scope: `paper/main.tex` (119 distinct macros), `paper/journal/main.tex` (363 macros, superset); `paper/lbr/` does not exist.

## Verdict

**Pass with one real bug (fixed) and two disclosed gaps.**
Regenerating from `results/` (`python3 bench/make_tables.py`) reproduces `paper/tables/*.tex` byte-for-byte, and an independent stdlib recomputation agrees with `numbers.tex` at printed precision on every audited quantity except `EmuRatioMin` (3.0 printed, 3.1 correct). Every macro used in either paper is defined; no PENDING value is in effect; no macro derives from a `PENDING DEVICE` cell. The open items are (1) hand-typed measured literals in the journal prose and (2) a few macros that do not come from a CSV.

## Mismatches

| Macro | numbers.tex | Independent | Cause | Status |
|---|---|---|---|---|
| `EmuRatioMin` | 3.0 | 3.1 | `emulated_numbers()` took min/max over the already 2-dp-rounded ratio strings: 49151339/16101414 = 3.0525 -> "3.05" -> `f"{3.05:.1f}"` = "3.0". Max (8.41 -> 8.4) unaffected. | Fixed in `bench/make_tables.py` (min/max from the unrounded ratio); regression test `tests/test_make_tables_emu.py`. **`paper/tables/numbers.tex` is not regenerated here (outside this task's edit scope): run `make -C paper tables`.** Prose `\EmuRatioMin--\EmuRatioMax$\times$` (main.tex:476, journal:1505) then reads 3.1--8.4. |

No other mismatch.

## Independent recomputation (all agree)

| Quantity | Recomputed | numbers.tex |
|---|---|---|
| CIFAR-10, 3 seeds (`cifar10-sgd-s0..2`), best val | mean 83.88, std 0.54, 95% t CI 1.33, min 83.34, max 84.41 | same (`SeedsCifarOneZeroSgd*`) |
| MNIST, 5 seeds (`mnist-sgd-e10-s0..4`), 10 epochs | mean 98.64, std 0.36, CI 0.45, min 98.01, max 98.88 | same (`SeedsMnistSgdEOneZero*`) |
| MNIST, 3 seeds, 5 epochs (`mnist-sgd-s0..2`) | 98.21 / 0.91 / 2.26, 97.16-98.77 | same (`SeedsMnistSgd*`) |
| ResNet-8 (`cifar10_resnet-sgd-s0`) | best val 86.11 at epoch 38, 40 epochs, final train acc 88.05, wall 101.7 h | same (`TrainCifarOneZeroResnetSgdSZero*`) |
| `TrainBestFinalMaxGap` | 0.11 (ResNet-8; 12 complete runs; jsonl and train_curves.csv agree) | 0.11 |
| RP2040 flash/RAM, every device.csv row with a size file | flash = .boot2+.text+.rodata+.binary_info+.data; RAM = .ram_vector_table+.data+.bss; ESP32: `idf.py size` total image size and .dram0.data+.dram0.bss+.noinit | 0 mismatches over 20 of 22 rows (the 2 `tflm_ref` ESP32 rows have no .idfsize in the repo) |
| linkmap.csv group sums vs device.csv | 22 builds | 0 mismatches (flash and RAM) |
| `EmuArmRatio*`, `EmuXtRatio*` | ARM 3.05 (cifar), 3.64 (mnist); Xtensa 7.49, 8.41 | same |
| `ScaleRnd{All,Trained,Randinit}*` | All: 26 graphs, 17,564 mults, 13,860 differ = 78.9%, 98,000 images, 236 differ = 0.24%, 634 logits, 4 flips, max 2 LSB; Trained 99.1% / 0.22%; Randinit 73.7% / 0.35% | same |
| `Bitexact*` | 1000/0, 200/0 (randinit), 1000/0 x3 | same |
| `Fuzz*` | 1000 models, 1000 ok, 1000 compile, 8000 inputs, 201,104 bytes, 0 differ, fp argmax 3143/3183 | same |

Notes. Resume headers: `cifar10_resnet-sgd-s0.jsonl` has 3 header lines (two resumes) and 40 epoch rows; `wall_s` is monotone and cumulative across resumes, so last `wall_s`/3600 equals the sum of per-epoch deltas (101.70 h). `cifar10_resnet-sgd-s0.interrupted.jsonl` (3 rows, epochs 11-13) is not read by make_tables. The Student-t quantile table in make_tables is a literature constant.

## Other checks

- **Undefined macros:** none (main and journal).
- **`\providecommand` PENDING fallbacks:** 9 per paper (`SeedsCifarOneZeroSgd{N,BestValMean,BestValStd,BestValCi}`, `SeedsMnistSgdEOneZero{N,BestValMean,BestValStd,BestValCi}`, `TrainCifarOneZeroResnetSgdSZeroBestVal`, lines 19-27). They sit after `\input{tables/numbers}` and all nine names are defined there, so none is in effect. Dead code, harmless.
- **PENDING DEVICE:** `device.csv` rows carry `PENDING DEVICE` in the acc/cycles/us/n/stack/clock cells. No macro reads those: make_tables only emits Flash/StaticRam/Arena macros, guarded by `isdigit()`, from static columns. `paper/tables/device_latency.tex` and `device_memory.tex` (journal only) do contain PENDING cells, by design.
- **Hard-coded values in make_tables (not CSV cells):** `QuantTestN` = literal "10,000"; `Quant*AccCi` assumes n=10,000 for every model. True today (full test sets, MILESTONE_5) but would be silently wrong for a subset run. `Params*` come from `mcugrad.models.param_count()`, `HostTflm*` from `results/logs/host/*.log`, `Text*`/`...TightArena` from `results/sizes/**/*.size`; none from a CSV.
- **Numeric literals in prose** (digits outside years, `\ref`/`\label`/`\cite`/`\texttt`, math mode, preamble, bibliography; paragraphs containing a `\cite` excluded):
  - `paper/main.tex`: 16 uncited digit tokens, of which 1-2 are measured (`400 emitted images`, `10,000-image` test-set size); the rest are structural (`4-D`, `64-bit`, `CIFAR-10`, `ResNet-8`, `seeds 0--2`, `Seeds~1 and~2`).
  - `paper/journal/main.tex`: 122 uncited digit tokens. About 45 are structural or design constants (`4-D`, `64-bit`, `NHWC`, `shift of 20 bits`, 256-entry softmax LUT, `16 KiB`, `32-bit`, GCC 14.2/16.1, `5-epoch`/`10-epoch`). **About 70 are measured results typed by hand, not macros**, each pointing at a `results/notes/*.md` or `results/ABLATIONS.md`: arena buffer counts 6/14/13; planner peaks 2272/1488/1520/1184/16384; TFLite export 10/22/13,296 and 23/60/68,000 bytes; TFLM bug 1000/106/829; logit-diff counts 0 of 10,000 and 4000; requant example 1,092,331,821 vs ...835, 6463.499949/6463.500032, 6463/6464, 50/51; channel counts 810/803/34/159; 873/1000, 144/10,000, 395/400, 3 LSB; operator counts 7->12, 15->42; table sizes 408->1104, 9720->29,040; set sizes 100/200/400/1000. This is the main open item: none is generated from `results/*.csv`. Either add a results file plus macros, or keep them in the notes and cite.
- **Schema (`results/schema.md`):** every column of all 12 CSVs (11 in `results/`, plus `sizes/linkmap.csv`) is documented under its own section; 0 undocumented columns.
- **Producers exist:** train_curves <- `train.py`; quant <- `bench_quant.py`; planner <- `bench_planner.py`; device <- `collect_static.py`; host_bitexact and codegen <- `bench_codegen.py`; ir <- `bench_ir.py`; scale_rounding <- `bench_scale_rounding.py`; fuzz_codegen <- `fuzz_codegen.py`; emulated <- `run_emulated.py`; linkmap <- `collect_linkmap.py`. All present in `bench/`.
- **Hand-edit scan (`git log -- results/*.csv`, 26 commits):** no message suggests manual edits or hand-corrected numbers. Commits are feature/chore commits that regenerate the files plus merges. train_curves.csv rows were cross-checked against the jsonl logs: every epoch and val_acc equal.

## Provenance table (macros used by either paper)

M = main.tex, J = journal/main.tex. Value is the current `paper/tables/numbers.tex` (`EmuRatioMin` pending regeneration, see above). Function is in `bench/make_tables.py`; source is under `results/`; producer is under `bench/`.

| Macro | Value | Used in | make_tables.py function | Source (results/) and column | Producer (bench/) |
|---|---|---|---|---|---|
| `ArenaCifarMobilenet` | 20,480 | J | numbers() | planner.csv: peak_bytes (strategy=hill_climb) | bench_planner.py |
| `ArenaCifarResnetTiny` | 49,152 | J | numbers() | planner.csv: peak_bytes (strategy=hill_climb) | bench_planner.py |
| `ArenaMnistCnn` | 7,840 | J+M | numbers() | planner.csv: peak_bytes (strategy=hill_climb) | bench_planner.py |
| `ArenaNoPlannerCifarMobilenet` | 66,688 | J+M | numbers() | planner.csv: peak_bytes (strategy=no_planner) | bench_planner.py |
| `ArenaNoPlannerCifarResnetTiny` | 114,752 | J | numbers() | planner.csv: peak_bytes (strategy=no_planner) | bench_planner.py |
| `ArenaNoPlannerMnistCnn` | 13,328 | J+M | numbers() | planner.csv: peak_bytes (strategy=no_planner) | bench_planner.py |
| `BitexactCifarMobilenetMismatch` | 0 | J+M | numbers() | host_bitexact.csv: n_images / mismatches | bench_codegen.py |
| `BitexactCifarMobilenetN` | 1,000 | J+M | numbers() | host_bitexact.csv: n_images / mismatches | bench_codegen.py |
| `BitexactCifarMobilenetNofuseMismatch` | 0 | J | numbers() | host_bitexact.csv: n_images / mismatches | bench_codegen.py |
| `BitexactCifarMobilenetRandinitMismatch` | 0 | J | numbers() | host_bitexact.csv: n_images / mismatches | bench_codegen.py |
| `BitexactCifarMobilenetRandinitN` | 200 | J | numbers() | host_bitexact.csv: n_images / mismatches | bench_codegen.py |
| `BitexactMnistCnnMismatch` | 0 | J+M | numbers() | host_bitexact.csv: n_images / mismatches | bench_codegen.py |
| `BitexactMnistCnnN` | 1,000 | J+M | numbers() | host_bitexact.csv: n_images / mismatches | bench_codegen.py |
| `BitexactMnistCnnNofuseMismatch` | 0 | J | numbers() | host_bitexact.csv: n_images / mismatches | bench_codegen.py |
| `CodegenCifarMobilenetIntAcc` | 82.90 | J | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenCifarMobilenetNofuseAccDrop` | 0.20 | J+M | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenCifarMobilenetNofuseArena` | 32,768 | J | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenCifarMobilenetNofuseArenaPct` | 60.0 | J+M | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenCifarMobilenetNofuseIntAcc` | 82.70 | J | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenMnistCnnIntAcc` | 98.20 | J | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenMnistCnnNofuseAccDrop` | 0.10 | J+M | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenMnistCnnNofuseArena` | 12,544 | J | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenMnistCnnNofuseArenaPct` | 60.0 | J+M | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `CodegenMnistCnnNofuseIntAcc` | 98.10 | J | codegen_numbers() | codegen.csv: arena / int8_acc / n / fusion | bench_codegen.py |
| `EmuArmMcugradCifarMobilenetIdentical` | 400 of 400 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmMcugradCifarMobilenetMInstr` | 16.1 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmMcugradCifarMobilenetNofuseMInstr` | 24.5 | J | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmMcugradMnistCnnIdentical` | 1000 of 1000 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmMcugradMnistCnnMInstr` | 2.7 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmMcugradMnistCnnNofuseMInstr` | 4.0 | J | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmNofuseRatioCifarMobilenet` | 1.52 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmNofuseRatioMnistCnn` | 1.48 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmRatioCifarMobilenet` | 3.05 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmRatioMnistCnn` | 3.64 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmTflmCifarMobilenetMInstr` | 49.2 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuArmTflmMnistCnnMInstr` | 10.0 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuRatioMax` | 8.4 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuRatioMin` | 3.0 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuRuns` | 12 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuXtInstrPerTick` | 25 | J+M | emu_tick() | emulated.csv: instr_unit (insn=NxCCOUNT) | run_emulated.py |
| `EmuXtMcugradCifarMobilenetMInstr` | 19.0 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuXtMcugradMnistCnnMInstr` | 2.9 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuXtNofuseRatioCifarMobilenet` | 1.28 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuXtNofuseRatioMnistCnn` | 1.26 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuXtRatioCifarMobilenet` | 7.49 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuXtRatioMnistCnn` | 8.41 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuXtTflmCifarMobilenetMInstr` | 142.6 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `EmuXtTflmMnistCnnMInstr` | 24.3 | J+M | emulated_numbers() | emulated.csv: instr_median / logits_identical_vs_host / ratio tflm:mcugrad | run_emulated.py |
| `FuzzBytes` | 201,104 | J+M | fuzz_numbers() | fuzz_codegen.csv: stage/compile_ok/n_inputs/n_logits/n_mismatched_logits/fp32_argmax_agree | fuzz_codegen.py |
| `FuzzBytesDiff` | 0 | J+M | fuzz_numbers() | fuzz_codegen.csv: stage/compile_ok/n_inputs/n_logits/n_mismatched_logits/fp32_argmax_agree | fuzz_codegen.py |
| `FuzzCompileOk` | 1,000 | J | fuzz_numbers() | fuzz_codegen.csv: stage/compile_ok/n_inputs/n_logits/n_mismatched_logits/fp32_argmax_agree | fuzz_codegen.py |
| `FuzzFpArgmaxAgree` | 3,143 | J | fuzz_numbers() | fuzz_codegen.csv: stage/compile_ok/n_inputs/n_logits/n_mismatched_logits/fp32_argmax_agree | fuzz_codegen.py |
| `FuzzFpArgmaxN` | 3,183 | J | fuzz_numbers() | fuzz_codegen.csv: stage/compile_ok/n_inputs/n_logits/n_mismatched_logits/fp32_argmax_agree | fuzz_codegen.py |
| `FuzzInputs` | 8,000 | J+M | fuzz_numbers() | fuzz_codegen.csv: stage/compile_ok/n_inputs/n_logits/n_mismatched_logits/fp32_argmax_agree | fuzz_codegen.py |
| `FuzzModels` | 1,000 | J+M | fuzz_numbers() | fuzz_codegen.csv: stage/compile_ok/n_inputs/n_logits/n_mismatched_logits/fp32_argmax_agree | fuzz_codegen.py |
| `FuzzOk` | 1,000 | J | fuzz_numbers() | fuzz_codegen.csv: stage/compile_ok/n_inputs/n_logits/n_mismatched_logits/fp32_argmax_agree | fuzz_codegen.py |
| `HostTflmAccCifarMobilenet` | 83.25 | J+M | extra_numbers() | results/logs/host/tflm_host_*.log (no CSV): arena_bytes / accuracy | compare_tflm_host.py |
| `HostTflmAccMnistCnn` | 98.20 | J+M | extra_numbers() | results/logs/host/tflm_host_*.log (no CSV): arena_bytes / accuracy | compare_tflm_host.py |
| `HostTflmArenaMnistCnn` | 10,368 | J+M | extra_numbers() | results/logs/host/tflm_host_*.log (no CSV): arena_bytes / accuracy | compare_tflm_host.py |
| `HostTflmNCifarMobilenet` | 400 | J+M | host_tflm_n() | results/logs/host/tflm_host_*.log (no CSV): n_images | compare_tflm_host.py |
| `HostTflmNMnistCnn` | 1,000 | J+M | host_tflm_n() | results/logs/host/tflm_host_*.log (no CSV): n_images | compare_tflm_host.py |
| `IrCifarMobilenetConstsDce` | 28 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetConstsTraced` | 68 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetDceMaxRelErr` | $1.4\times10^{-4}$ | J+M | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetFoldBnMaxRelErr` | $7.6\times10^{-5}$ | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetFoldBnMismatch` | 896 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetFuseMismatch` | 909 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetN` | 100 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetNodesDce` | 16 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetNodesTraced` | 43 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetRandinitFoldBnMismatch` | 812 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrCifarMobilenetTracedMismatch` | 0 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnConstsDce` | 6 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnConstsTraced` | 13 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnDceMaxRelErr` | $7.2\times10^{-4}$ | J+M | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnFoldBnMaxRelErr` | $5.7\times10^{-4}$ | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnFoldBnMismatch` | 7,544 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnN` | 1,000 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnNodesDce` | 8 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnNodesTraced` | 11 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `IrMnistCnnTracedMismatch` | 0 | J | extra_numbers() | ir.csv: n_images/n_nodes/n_consts/bitexact_mismatches/max_rel_err | bench_ir.py |
| `LinkmapEspMcugradMnistCnnModelRuntimeKb` | 11 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapEspTflmMnistCnnModelRuntimeKb` | 84 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpMcugradCifarMobilenetModelRuntimeKb` | 64 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpMcugradMnistCnnModel` | 9,472 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpMcugradMnistCnnModelRuntimeKb` | 14 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpMcugradMnistCnnPlatform` | 38,708 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpMcugradMnistCnnRuntime` | 4,932 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpOnnxTwocCifarMobilenetModelRuntimeKb` | 65 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpOnnxTwocMnistCnnModelRuntimeKb` | 18 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpTflmCifarMobilenetModelRuntimeKb` | 143 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpTflmMnistCnnModel` | 13,308 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpTflmMnistCnnModelRuntimeKb` | 93 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpTflmMnistCnnRuntime` | 81,816 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpTflmRefCifarMobilenetModelRuntimeKb` | 110 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `LinkmapRpTflmRefMnistCnnModelRuntimeKb` | 72 | J+M | linkmap() | sizes/linkmap.csv: flash_bytes per group | collect_linkmap.py |
| `ParamsCifarMobilenet` | 38,602 | J+M | numbers() | mcugrad.models param_count() (no CSV): - | code |
| `ParamsCifarResnetTiny` | 78,042 | J+M | numbers() | mcugrad.models param_count() (no CSV): - | code |
| `ParamsMnistCnn` | 9,122 | J+M | numbers() | mcugrad.models param_count() (no CSV): - | code |
| `PlannerSavingPctCifarMobilenet` | 69.3 | J+M | extra_numbers() | planner.csv: 100*(no_planner-hill_climb)/no_planner peak_bytes | bench_planner.py |
| `PlannerSavingPctCifarResnetTiny` | 57.2 | J+M | extra_numbers() | planner.csv: 100*(no_planner-hill_climb)/no_planner peak_bytes | bench_planner.py |
| `PlannerSavingPctMnistCnn` | 41.2 | J+M | extra_numbers() | planner.csv: 100*(no_planner-hill_climb)/no_planner peak_bytes | bench_planner.py |
| `QuantCalibN` | 512 | J+M | numbers() | quant.csv: calib_n (layer=all) | bench_quant.py |
| `QuantCifarMobilenetFpAcc` | 83.34 | J | numbers() | quant.csv: fp32_acc / int8_acc (layer=all) | bench_quant.py |
| `QuantCifarMobilenetIntPerChannelAcc` | 83.08 | J | numbers() | quant.csv: fp32_acc / int8_acc (layer=all) | bench_quant.py |
| `QuantCifarMobilenetIntPerChannelAccCi` | 0.73 | J+M | scale_rounding() | quant.csv: fp32_acc/int8_acc, 1.96*sqrt(p(1-p)/10000) [n=10000 hard-coded] | bench_quant.py |
| `QuantCifarMobilenetIntPerTensorAcc` | 83.21 | J | numbers() | quant.csv: fp32_acc / int8_acc (layer=all) | bench_quant.py |
| `QuantCifarMobilenetLayerPerChannelReluOneZeroDrop` | 0.15 | J | numbers() | quant.csv: per_layer_acc_drop (layer!=all) | bench_quant.py |
| `QuantFpAcc` | 98.70 | J | numbers() | quant.csv: fp32_acc / int8_acc (layer=all) | bench_quant.py |
| `QuantIntPerChannelAcc` | 98.69 | J | numbers() | quant.csv: fp32_acc / int8_acc (layer=all) | bench_quant.py |
| `QuantIntPerChannelAccCi` | 0.22 | J+M | scale_rounding() | quant.csv: fp32_acc/int8_acc, 1.96*sqrt(p(1-p)/10000) [n=10000 hard-coded] | bench_quant.py |
| `QuantIntPerTensorAcc` | 98.71 | J | numbers() | quant.csv: fp32_acc / int8_acc (layer=all) | bench_quant.py |
| `QuantLayerPerChannelBiasaddDrop` | 0.05 | J | numbers() | quant.csv: per_layer_acc_drop (layer!=all) | bench_quant.py |
| `QuantTestN` | 10,000 | J | numbers() | LITERAL "10,000" in make_tables.py (not a CSV cell): - | results/MILESTONE_5.md |
| `ScaleRndAllArgmaxFlips` | 4 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllBiasDiff` | 0 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllImagesDiffPct` | 0.24 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllImagesLogitDiff` | 236 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllLogitsDiff` | 634 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllMaxAbsLogitDiff` | 2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllMaxRelMult` | $1.3\times10^{-7}$ | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllModels` | 26 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllNImages` | 98,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllWeightsDiff` | 2 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndAllZpDiff` | 0 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneActsDiffPpm` | 31.6 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneImagesLogitDiff` | 3 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneLogitsDiff` | 16 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneMaxAbsLogitDiff` | 2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneMultsDiff` | 800 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNMults` | 810 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNofuseActsDiffPpm` | 65.8 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNofuseArgmaxFlips` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNofuseImagesLogitDiff` | 2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNofuseLogitsDiff` | 11 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNofuseMaxAbsLogitDiff` | 2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNofuseMultsDiff` | 1,614 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSOneNofuseNMults` | 2,420 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoActsDiffPpm` | 0.0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoImagesLogitDiff` | 4 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoLogitsDiff` | 10 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoMaxAbsLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoMultsDiff` | 805 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNMults` | 810 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNofuseActsDiffPpm` | 63.2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNofuseArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNofuseImagesLogitDiff` | 5 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNofuseLogitsDiff` | 17 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNofuseMaxAbsLogitDiff` | 2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNofuseMultsDiff` | 1,619 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSTwoNofuseNMults` | 2,420 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroActsDiffPpm` | 179.9 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroImagesLogitDiff` | 14 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroLogitsDiff` | 59 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroMaxAbsLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroMultsDiff` | 807 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNMults` | 810 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNofuseActsDiffPpm` | 0.3 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNofuseArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNofuseImagesLogitDiff` | 6 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNofuseLogitsDiff` | 28 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNofuseMaxAbsLogitDiff` | 2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNofuseMultsDiff` | 1,490 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarMobilenetRandinitSZeroNofuseNMults` | 2,420 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroActsDiffPpm` | 23.2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroArgmaxFlips` | 2 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff` | 32 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroLogitsDiff` | 52 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroNImages` | 10,000 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroNofuseActsDiffPpm` | 169.2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroNofuseImagesLogitDiff` | 133 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroNofuseMaxAbsLogitDiff` | 2 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroNofuseMultsDiff` | 2,403 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarOneZeroSgdSZeroNofuseNMults` | 2,420 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneActsDiffPpm` | 3.8 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneImagesLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneLogitsDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneMaxAbsLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneMultsDiff` | 351 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNMults` | 355 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNofuseActsDiffPpm` | 6.6 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNofuseArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNofuseImagesLogitDiff` | 6 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNofuseLogitsDiff` | 20 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNofuseMaxAbsLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNofuseMultsDiff` | 602 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSOneNofuseNMults` | 941 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoActsDiffPpm` | 3.1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoImagesLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoLogitsDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoMaxAbsLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoMultsDiff` | 348 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNMults` | 355 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNofuseActsDiffPpm` | 20.8 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNofuseArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNofuseImagesLogitDiff` | 8 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNofuseLogitsDiff` | 16 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNofuseMaxAbsLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNofuseMultsDiff` | 598 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSTwoNofuseNMults` | 941 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroActsDiffPpm` | 0.0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroImagesLogitDiff` | 7 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroLogitsDiff` | 27 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroMaxAbsLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroMultsDiff` | 349 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNMults` | 355 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNofuseActsDiffPpm` | 8.1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNofuseArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNofuseImagesLogitDiff` | 3 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNofuseLogitsDiff` | 10 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNofuseMaxAbsLogitDiff` | 2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNofuseMultsDiff` | 599 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndCifarResnetTinyRandinitSZeroNofuseNMults` | 941 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneActsDiffPpm` | 0.0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneImagesLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneLogitsDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneMaxAbsLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneMultsDiff` | 34 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNMults` | 34 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNofuseActsDiffPpm` | 0.6 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNofuseArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNofuseImagesLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNofuseLogitsDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNofuseMaxAbsLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNofuseMultsDiff` | 67 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSOneNofuseNMults` | 92 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoActsDiffPpm` | 0.0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoImagesLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoLogitsDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoMaxAbsLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoMultsDiff` | 34 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNMults` | 34 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNofuseActsDiffPpm` | 0.0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNofuseArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNofuseImagesLogitDiff` | 3 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNofuseLogitsDiff` | 4 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNofuseMaxAbsLogitDiff` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNofuseMultsDiff` | 67 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSTwoNofuseNMults` | 92 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroActsDiffPpm` | 0.0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroImagesLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroLogitsDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroMaxAbsLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroMultsDiff` | 34 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNMults` | 34 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNofuseActsDiffPpm` | 0.0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNofuseArgmaxFlips` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNofuseImagesLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNofuseLogitsDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNofuseMaxAbsLogitDiff` | 0 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNofuseMultsDiff` | 68 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNofuseNImages` | 1,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistCnnRandinitSZeroNofuseNMults` | 92 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistSgdSOneImagesLogitDiff` | 3 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistSgdSTwoImagesLogitDiff` | 1 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistSgdSZeroNImages` | 10,000 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistSgdSZeroNMults` | 34 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndMnistSgdSZeroNofuseImagesLogitDiff` | 3 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitArgmaxFlips` | 1 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitGraphsWithDiff` | 13 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitImagesDiffPct` | 0.35 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitImagesLogitDiff` | 63 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitMaxAbsLogitDiff` | 2 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitModels` | 18 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitMultsDiff` | 10,286 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitMultsDiffPct` | 73.7 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitNImages` | 18,000 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndRandinitNMults` | 13,956 | J | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndTrainedGraphsWithDiff` | 6 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndTrainedModels` | 8 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndTrainedMultsDiff` | 3,574 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndTrainedMultsDiffPct` | 99.1 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `ScaleRndTrainedNMults` | 3,608 | J+M | scale_rounding() | scale_rounding.csv: per-label columns or sums over rows (All/Trained/Randinit) | bench_scale_rounding.py |
| `SeedsCifarOneZeroSgdBestValCi` | 1.33 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsCifarOneZeroSgdBestValMean` | 83.88 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsCifarOneZeroSgdBestValMin` | 83.34 | J | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsCifarOneZeroSgdBestValStd` | 0.54 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsCifarOneZeroSgdN` | 3 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdBestValCi` | 2.26 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdBestValMean` | 98.21 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdBestValStd` | 0.91 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdEOneZeroBestValCi` | 0.45 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdEOneZeroBestValMean` | 98.64 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdEOneZeroBestValMin` | 98.01 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdEOneZeroBestValStd` | 0.36 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdEOneZeroN` | 5 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `SeedsMnistSgdN` | 3 | J+M | numbers() | train_curves.csv: val_acc max per seed, grouped by run=<recipe>-s<seed>; t-interval table is a literature constant | train.py |
| `StaticRamRpMnistCnn` | 23 | J+M | extra_numbers() | device.csv (+firmware/generated testset.h): flash_bytes / static_ram_bytes (rp2040 rows; size files) | collect_static.py |
| `StaticRamRpOnnxTwocCifarMobilenet` | 203 | J+M | extra_numbers() | device.csv (+firmware/generated testset.h): flash_bytes / static_ram_bytes (rp2040 rows; size files) | collect_static.py |
| `StaticRamRpOnnxTwocMnistCnn` | 95 | J+M | extra_numbers() | device.csv (+firmware/generated testset.h): flash_bytes / static_ram_bytes (rp2040 rows; size files) | collect_static.py |
| `StaticRamRpTflmMnistCnn` | 65 | J+M | extra_numbers() | device.csv (+firmware/generated testset.h): flash_bytes / static_ram_bytes (rp2040 rows; size files) | collect_static.py |
| `StaticRamRpTflmMnistCnnTightArena` | 28 | J+M | extra_numbers() | device.csv (+firmware/generated testset.h): flash_bytes / static_ram_bytes (rp2040 rows; size files) | collect_static.py |
| `TestsetFlashRpCifarMobilenet` | 1,200 | J | extra_numbers() | device.csv (+firmware/generated testset.h): flash_bytes / static_ram_bytes (rp2040 rows; size files) | collect_static.py |
| `TestsetFlashRpMnistCnn` | 767 | J | extra_numbers() | device.csv (+firmware/generated testset.h): flash_bytes / static_ram_bytes (rp2040 rows; size files) | collect_static.py |
| `TrainBestFinalMaxGap` | 0.11 | J+M | numbers() | train_curves.csv: max over complete runs of best val_acc minus last-epoch val_acc | train.py |
| `TrainCifarOneZeroResnetSgdSZeroBestEpoch` | 38 | J+M | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainCifarOneZeroResnetSgdSZeroBestVal` | 86.11 | J+M | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainCifarOneZeroResnetSgdSZeroEpochs` | 40 | J+M | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainCifarOneZeroResnetSgdSZeroFinalTrainAcc` | 88.05 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainCifarOneZeroResnetSgdSZeroWallHours` | 101.7 | J+M | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainCifarOneZeroSgdSZeroBestVal` | 83.34 | J+M | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainCifarOneZeroSgdSZeroEpochs` | 40 | J+M | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainCifarOneZeroSgdSZeroFinalTrainAcc` | 84.47 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainCifarOneZeroSgdSZeroWallHours` | 42.3 | J+M | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSFourBestEpoch` | 9 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSFourBestVal` | 98.75 | J | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdEOneZeroSFourFinalTrainAcc` | 99.24 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSFourWallHours` | 3.3 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSOneBestEpoch` | 8 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSOneBestVal` | 98.01 | J | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdEOneZeroSOneFinalTrainAcc` | 98.15 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSOneWallHours` | 3.3 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSThreeBestEpoch` | 8 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSThreeBestVal` | 98.72 | J | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdEOneZeroSThreeFinalTrainAcc` | 99.02 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSThreeWallHours` | 3.4 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSTwoBestEpoch` | 8 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSTwoBestVal` | 98.86 | J | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdEOneZeroSTwoFinalTrainAcc` | 99.12 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSTwoWallHours` | 3.3 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSZeroBestEpoch` | 8 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSZeroBestVal` | 98.88 | J | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdEOneZeroSZeroFinalTrainAcc` | 99.47 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdEOneZeroSZeroWallHours` | 3.4 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSOneBestEpoch` | 5 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSOneBestVal` | 97.16 | J | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdSOneFinalTrainAcc` | 96.83 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSOneWallHours` | 2.2 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSTwoBestEpoch` | 5 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSTwoBestVal` | 98.77 | J | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdSTwoFinalTrainAcc` | 98.78 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSTwoWallHours` | 2.2 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSZeroBestEpoch` | 5 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSZeroBestVal` | 98.70 | J+M | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdSZeroEpochs` | 5 | J+M | numbers() | train_curves.csv: max val_acc / max epoch (run complete per logs header) | train.py |
| `TrainMnistSgdSZeroFinalTrainAcc` | 99.09 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
| `TrainMnistSgdSZeroWallHours` | 1.1 | J | extra_numbers() | train_curves.csv: epoch of best val_acc / train_acc / wall_s (last epoch) | train.py |
