# M1 audit: cells and sentences that lack measured data

Read-only inventory of `paper/main.tex`, `paper/tables/*.tex`, `README.md` and the docs, taken at
commit `e9f6283`. Line numbers are from `grep -n` at that commit. Nothing was fixed, no value is
predicted. "Source" is the file and column that would hold the number; "Script" is what writes it.

State of the evidence, checked directly:

- `results/device.csv`: 22 data rows (18 with fusion=on, 4 with fusion=off). 140 cells are the literal
  `PENDING DEVICE`: per row `n`, `acc`, `cycles_median`, `us_median`, `stack_bytes`, `clock_hz` (22 x 6 = 132)
  plus `arena_bytes` for the 8 `tflm`/`tflm_ref` rows (8). `arena_bytes`, `static_ram_bytes` and
  `flash_bytes` are real for the other cells (`size -A` of linked ELFs, `MODEL_ARENA_BYTES` from the
  generated header).
- `bench/measure.py` and `make measure` do not exist (no match in `Makefile` or `bench/`). The only
  path today is board log -> `bench/collect_static.py` -> `results/device.csv`
  (`docs/DEVICE_RUNBOOK.md`). `results/energy.csv` does not exist.
- The words energy / joule / mW / current draw appear nowhere in `paper/main.tex`, `paper/journal/main.tex`,
  `paper/lbr/main.tex`, `README.md`, `docs/*.md` or `results/*.md`. No existing sentence or cell needs
  the energy bench; the energy bench would add new content, not fill existing cells.
- `results/emulated.csv`: 12 QEMU rows, `instr_median` is instructions, not time. It also has a
  `stack_bytes` column (QEMU stack paint, 560-604 B on ARMv6-M `mcugrad`); that is not an on-device stack figure.
- Only `paper/tables/device.tex`, `device_latency.tex` and `device_memory.tex` contain pending cells
  (8, 72 and 26). `ablations.tex` and `linkmap.tex` contain none. `paper/main.tex` includes only
  `device.tex`, `ablations.tex`, `linkmap.tex`, `scale_rounding.tex` and `quant.tex`; `device_latency.tex` and
  `device_memory.tex` are used only by `paper/journal/main.tex` (L1355, L1535).
- `numbers.tex` contains no `PENDING` or `---` value (707 macros). Every macro used in `paper/main.tex`
  is defined there.

Classes: DEVICE-LATENCY (`cycles_median`, `us_median`, `clock_hz`, and prose that waits on them),
DEVICE-ACCURACY (`n`, `acc`), DEVICE-STACK (`stack_bytes`), ENERGY, STATIC-OK (real, from size files),
TODO-TEXT (prose edit, no measurement), OTHER (not a device number: dead code, host checks, a
caption/table mismatch, an unverified literature claim).

## 1. Inventory

### 1a. `paper/main.tex` sentences and macros

| id | location | current text / value | what fills it | source (file, column) | script | class |
|---|---|---|---|---|---|---|
| A01 | main.tex:17-18 | comment "Runs still in progress ... these print PENDING rather than a partial number." | nothing; stale. All 9 macros below are defined in `numbers.tex`, so the comment is false | n/a | edit by paper writer | TODO-TEXT |
| A02 | main.tex:19 | `\providecommand{\SeedsCifarOneZeroSgdN}{PENDING}` | dead: `numbers.tex:72` defines it (3), loaded at L16, so `\providecommand` is a no-op | `results/train_curves.csv` | make_tables.py | OTHER (delete) |
| A03 | main.tex:20 | `\providecommand{\SeedsCifarOneZeroSgdBestValMean}{PENDING}` | dead: `numbers.tex:69` (83.88) | same | make_tables.py | OTHER (delete) |
| A04 | main.tex:21 | `...SgdBestValStd{PENDING}` | dead: `numbers.tex:71` (0.54) | same | make_tables.py | OTHER (delete) |
| A05 | main.tex:22 | `...SgdBestValCi{PENDING}` | dead: `numbers.tex:67` (1.33) | same | make_tables.py | OTHER (delete) |
| A06 | main.tex:23 | `\SeedsMnistSgdEOneZeroN{PENDING}` | dead: `numbers.tex:83` (5) | same | make_tables.py | OTHER (delete) |
| A07 | main.tex:24 | `\SeedsMnistSgdEOneZeroBestValMean{PENDING}` | dead: `numbers.tex:80` (98.64) | same | make_tables.py | OTHER (delete) |
| A08 | main.tex:25 | `\SeedsMnistSgdEOneZeroBestValStd{PENDING}` | dead: `numbers.tex:82` (0.36) | same | make_tables.py | OTHER (delete) |
| A09 | main.tex:26 | `\SeedsMnistSgdEOneZeroBestValCi{PENDING}` | dead: `numbers.tex:78` (0.45) | same | make_tables.py | OTHER (delete) |
| A10 | main.tex:27 | `\TrainCifarOneZeroResnetSgdSZeroBestVal{PENDING}` | dead: `numbers.tex:86` (86.11) | same | make_tables.py | OTHER (delete) |
| A11 | main.tex:40 | `\IEEEauthorblockA{TODO Affiliation\\ renudilip19@gmail.com}` | author's affiliation | n/a | paper writer | TODO-TEXT |
| A12 | main.tex:56 | "residual addition and the ResNet-8 model are not yet covered by that check" (abstract) | a host TFLM run of the residual graph; not a board job | `results/` host TFLM logs | `bench/compare_tflm_host.py` | OTHER |
| A13 | main.tex:236-239 | "The firmware harness (`bench_main.c`) times `model_run` under MLPerf Tiny's median-of-runs protocol ... and checks on-device accuracy against labels compiled into flash." Describes a protocol no board has executed; the harness itself is real code (`BENCH_RUNS 5`) | the first real run | `device.csv` `us_median`, `cycles_median`, `acc`, `n` | bench/measure.py (planned) + collect_static.py | DEVICE-LATENCY (also DEVICE-ACCURACY) |
| A14 | main.tex:239-240 | "No board was available, so every latency and on-device accuracy cell is pending." | replace by the measured statement | `device.csv` all 6 pending columns | measure.py + collect_static.py + make_tables.py | DEVICE-LATENCY (also DEVICE-ACCURACY) |
| A15 | main.tex:249-250 | "reference kernels on both boards [so that] a later latency comparison can separate interpreter overhead from kernel quality" | the `tflm_ref` and `tflm` rows | `device.csv` `us_median` where runtime in {tflm, tflm_ref} | measure.py | DEVICE-LATENCY |
| A16 | main.tex:314 | "The residual `add` has no TFLM check yet, and the trained ResNet-8 has not been quantized." | host TFLM check of ResNet-8; quantize ResNet-8 | `results/host_bitexact.csv`, `results/quant.csv` | `bench/compare_tflm_host.py`, `bench/bench_quant.py` | OTHER |
| A17 | main.tex:336-338 | "we ... do not report its [ResNet-8] int8 accuracy" | same as A16 | `results/quant.csv` | `bench/bench_quant.py` | OTHER |
| A18 | main.tex:386-388 (caption of `tab:device`) vs `tables/device.tex:9-16` | caption "TFLM's arena is the shipped capacity", but all 8 TFLM Arena cells print `---` | either print the shipped `TFLM_ARENA_BYTES` (a compile-time define, not read by `collect_static.py`) or reword the caption; see D01-D08 | `device.csv` `arena_bytes` | collect_static.py (`row()` leaves TFLM at PENDING, L142-146), make_tables.py `device()` | OTHER |
| A19 | main.tex:443 | caption of `tab:ablations`: "Latency is pending a board." The table has no latency column | add a latency column (4 fusion-off rows), or drop the sentence | `device.csv` `us_median` where fusion=off | make_tables.py `ablations()` change + measure.py | DEVICE-LATENCY |
| A20 | main.tex:459 | "With no board available, we ran the cross-compiled images under QEMU" | reword once a board exists (QEMU stays valid evidence) | n/a | paper writer | TODO-TEXT |
| A21 | main.tex:479-481 | "we have not yet explained why the Xtensa ratio is larger" | an explanation or a matched `-O` rebuild under QEMU; not a board job | `results/emulated.csv` `instr_median` | `bench/run_emulated.py` | OTHER |
| A22 | main.tex:490-491 | "CMSIS-NN and ESP-NN latency still needs a board." | `tflm` (vendor-kernel) rows | `device.csv` `us_median`, runtime=tflm | measure.py | DEVICE-LATENCY |
| A23 | main.tex:494-496 | "Every latency, cycle-count, on-device accuracy and stack cell awaits a board" | all pending columns | `device.csv` `us_median`, `cycles_median`, `acc`, `n`, `stack_bytes`, `clock_hz` | measure.py + collect_static.py | DEVICE-LATENCY (also ACCURACY, STACK) |
| A24 | main.tex:496-497 | "the flash and flashing procedure is in `results/MILESTONE_7.md` and `MILESTONE_8.md`" (reads as a typo: "flash and flashing") | reword | n/a | paper writer | TODO-TEXT |
| A25 | main.tex:497-498 | "against CMSIS-NN or ESP-NN TFLM builds a latency gap would mix kernel quality with interpreter overhead" (conditional) | needs data to become a statement | `device.csv` `us_median`, 3 runtimes | measure.py | DEVICE-LATENCY |
| A26 | main.tex:517-518 | "A PENDING cell is one that no committed capture supports." | keep or delete after A14 is resolved | n/a | paper writer | TODO-TEXT |
| A27 | main.tex:527-528 | Conclusion: "On-device latency, with interpreter overhead separated from kernel quality, is the next measurement." | measured paragraph | `device.csv` `us_median` | measure.py | DEVICE-LATENCY |
| A28 | main.tex:408-410 | "we know of no published figure for a Cortex-M0+" (interpreter overhead) | literature check | n/a | paper writer | OTHER |
| A29 | main.tex:510-513 | "the only published int8 reference point for TFLM there is a vendor figure (588 ms ...)" | literature check of an absence claim | `refs.bib` | paper writer | OTHER |
| A30 | main.tex:435-436 | "on `cifar_mobilenet` its argmax differs from the generated C on a few of the 400 emitted images" | a macro: `results/notes/onnx2c_baseline.md:156` says 5 argmaxes; none in `numbers.tex` | `results/notes/onnx2c_baseline.md` table | `bench/compare_onnx2c_host.py` + new macro in make_tables.py | OTHER (hard-coded, see 2) |

Not itemised, none pending: the abstract (L44-65) and introduction contain no pending sentence; the abstract's only latency
mention is "(instruction counts, not latency)".

### 1a-bis. Comparative claims about TFLM / onnx2c latency, RAM and flash, and what each rests on

Evidence kinds: SIZE = `size -A` of a linked ELF or the GNU ld map (`results/sizes/`, `linkmap.csv`), real and device-independent;
HOST = run on the dev machine; EMU = QEMU instruction counts; LIT = cited literature; DEVICE = needs a board.

| id | location | quoted claim | rests on | verdict |
|---|---|---|---|---|
| K01 | main.tex:57-60 (abstract) | "the generated MNIST model needs ... KB of model and runtime flash (from the linker map) against ... KB for TFLM and ... KB for the onnx2c" | SIZE (`linkmap.csv`, `\LinkmapRp...ModelRuntimeKb`) | Sound; no device number. Caveat the paper itself gives at L424: TFLM runtime is a lower bound. |
| K02 | main.tex:60-61 (abstract) | "static RAM against \StaticRamRpTflmMnistCnnTightArena KB for TFLM with a right-sized arena" | SIZE of a special build (`results/sizes/tflm/rp2040_mnist_cnn.tight-arena-10368.size`) whose arena (10,368 B) is HOST-measured; `results/MILESTONE_8.md:296-301` says the device arena "may differ ... must be confirmed by the board's own `arena_bytes` line before it is used as a result" | The abstract does not say "host-measured" (the body does, L415). Unconfirmed on device. Flag. |
| K03 | main.tex:61 (abstract) | "\StaticRamRpOnnxTwocMnistCnn KB for onnx2c's float build" | SIZE | Sound. |
| K04 | main.tex:62-64 (abstract), 472-484 | "retires ...x fewer instructions per inference than TFLM with reference kernels (instruction counts, not latency)" | EMU (`emulated.csv` `instr_median`) | Sound as written; the caveat is stated in the same sentence and at L485-491. Not a latency claim and must not be turned into one. |
| K05 | main.tex:399-412 | "the generated `mnist_cnn` needs ... KB of model plus runtime flash against ... KB for TFLM, and `cifar_mobilenet` ... against ... KB" | SIZE | Sound. |
| K06 | main.tex:407-410 | "This matches the interpreter overhead reported on larger cores" | LIT (lin2020mcunet, hymel2022edgeimpulse, vankempen2023mlonmcu, carnelos2024microflow) vs SIZE | Qualitative agreement with literature on other cores; no device number involved. |
| K07 | main.tex:413-416 | "Static RAM is 23 against 65 KB with TFLM's over-provisioned arena, and 28 KB for TFLM tightened to its host-measured 10,368 B arena. That arena ... also holds per-tensor metadata, so it is not a planner comparison." | SIZE + HOST arena | Disclosed correctly in the body. The shipped TFLM figure uses a deliberately generous arena (`4 * planner_peak + 16 KiB`, MILESTONE_8:294-295); only the tight figure is like-for-like. |
| K08 | main.tex:421-424 | "TFLM on the RP2040 needs ... KB [reference kernels], so the vendor kernels account for only part of the gap and the interpreter for the rest; static RAM is unchanged" | SIZE (`tflm` vs `tflm_ref` rows) | Sound for flash. "Unchanged": `device.csv` shows 66,536 vs 66,468 B (MNIST) and 112,296 vs 112,228 B (CIFAR), equal at KB resolution only. |
| K09 | main.tex:433-439 | "[onnx2c] static RAM is ... KB, above even TFLM's ... the footprint advantage of mcugrad is therefore in RAM ..., not in flash" | SIZE | Sound. |
| K10 | main.tex:435-436 | "its argmax differs from the generated C on a few of the 400 emitted images" | HOST (`results/notes/onnx2c_baseline.md:156`: 5 argmaxes) | True but hard-coded and vague; see A30. |
| K11 | main.tex:525-526 (conclusion) | "On the RP2040 the generated code needs a fraction of the interpreter's flash and, against onnx2c, a fraction of the RAM." | SIZE | Sound for model-plus-runtime flash (14 vs 93 KB) and RAM (23 vs 95 KB). Not true of whole-image flash net of the test set (52 vs 172 KB in `device.tex`), which is still about a third. State which flash. |
| K12 | main.tex:489-490 | "it isolates interpreter and kernel-structure overhead from vendor SIMD" | EMU | Interpretation; the same count cannot split interpreter from kernel structure. Not a latency claim. |
| K13 | main.tex:497-498, 249-250, 490-491, 527-528 | statements that a future latency gap would mix or separate effects | DEVICE (none yet) | No TFLM latency claim is made anywhere in `main.tex`. These four sentences are all promissory. |
| K14 | main.tex:73-77 (introduction) | MCUNet 65% / 22%, EON 25-55% SRAM and about 35% flash, MLonMCU 15-30 kB | LIT | Cited, not our measurement. |
| K15 | main.tex:310-313 | "the host TFLM build (reference kernels) agrees with the generated C on every logit of the 1,000 MNIST and 400 CIFAR-10 images" | HOST | Reference kernels on the host only. CMSIS-NN and ESP-NN builds are never compared logit-for-logit on any target; the on-device `acc` column would test accuracy only, not logits. |

Result: no sentence in `paper/main.tex` asserts a TFLM or onnx2c latency, cycle or energy figure. Every comparative
sentence rests on SIZE, HOST, EMU or LIT. The one that needs a caveat edit is K02.

### 1b. `paper/tables/` pending cells

`device.tex` (included at main.tex:390): 8 cells, column Arena, all `---`.

| id | location | current | what fills it | source | script | class |
|---|---|---|---|---|---|---|
| D01 | device.tex:9 rp2040 tflm cifar_mobilenet, Arena | `---` | TFLM `arena_used_bytes()` (device) or the shipped capacity (static) | `device.csv` `arena_bytes` | collect_static.py (log key `arena_bytes`), make_tables.py `device()` | OTHER |
| D02 | device.tex:10 rp2040 tflm mnist_cnn, Arena | `---` | same | same | same | OTHER |
| D03 | device.tex:11 esp32s3 tflm cifar_mobilenet, Arena | `---` | same | same | same | OTHER |
| D04 | device.tex:12 esp32s3 tflm mnist_cnn, Arena | `---` | same | same | same | OTHER |
| D05 | device.tex:13 rp2040 tflm_ref cifar_mobilenet, Arena | `---` | same | same | same | OTHER |
| D06 | device.tex:14 rp2040 tflm_ref mnist_cnn, Arena | `---` | same | same | same | OTHER |
| D07 | device.tex:15 esp32s3 tflm_ref cifar_mobilenet, Arena | `---` | same | same | same | OTHER |
| D08 | device.tex:16 esp32s3 tflm_ref mnist_cnn, Arena | `---` | same | same | same | OTHER |

`device_latency.tex` (journal only, L1535): 72 `PENDING DEVICE` cells = 18 rows x 4 columns. Columns MHz = `clock_hz`
(DEVICE-LATENCY), Latency (ms) = `us_median` (DEVICE-LATENCY), Cycles = `cycles_median` (DEVICE-LATENCY), Acc. (%) = `acc`
(DEVICE-ACCURACY). Source `results/device.csv`; script `bench/measure.py` (planned) then `bench/collect_static.py` then
`bench/make_tables.py device_latency()`. All four cells of each row are pending.

| id | rows (device_latency.tex line: board, runtime, model) | cells |
|---|---|---|
| L01-L03 | 5: rp2040 mcugrad cifar_mobilenet; 6: rp2040 mcugrad cifar_mobilenet_randinit; 7: rp2040 mcugrad mnist_cnn | 12 |
| L04-L06 | 8: esp32s3 mcugrad cifar_mobilenet; 9: esp32s3 mcugrad cifar_mobilenet_randinit; 10: esp32s3 mcugrad mnist_cnn | 12 |
| L07-L10 | 11-14: rp2040/esp32s3 x tflm x {cifar_mobilenet, mnist_cnn} | 16 |
| L11-L14 | 15-18: rp2040/esp32s3 x tflm_ref x {cifar_mobilenet, mnist_cnn} | 16 |
| L15-L18 | 19-22: rp2040/esp32s3 x onnx2c (int8_qdq) x {cifar_mobilenet, mnist_cnn} | 16 |

Note on L02 and L05 (`..._randinit`): `make_tables.py device()` omits these rows from the paper table because "its accuracy is never
reported", yet `device_latency.tex` carries an Acc. cell for them. On an untrained model that cell is only meaningful as agreement
with the host, not as an accuracy.

`device_memory.tex` (journal only, L1355): 26 cells = Stack (KB) for 18 rows (`stack_bytes`, DEVICE-STACK) + Arena (KB) for the 8 TFLM rows
(same as D01-D08, `arena_bytes`). Source `results/device.csv`; script as above, `make_tables.py device_memory()`.

| id | rows (device_memory.tex line) | pending cells |
|---|---|---|
| M01-M06 | 5-10: mcugrad rp2040/esp32s3 x {cifar_mobilenet, cifar_mobilenet_randinit, mnist_cnn} | Stack x 6 |
| M07-M10 | 11-14: tflm rp2040/esp32s3 x {cifar_mobilenet, mnist_cnn} | Arena + Stack x 4 each = 8 |
| M11-M14 | 15-18: tflm_ref rp2040/esp32s3 x {cifar_mobilenet, mnist_cnn} | Arena + Stack x 4 each = 8 |
| M15-M18 | 19-22: onnx2c rp2040/esp32s3 x {cifar_mobilenet, mnist_cnn} (arena is real) | Stack x 4 |

Cells that appear in no table: the 4 `fusion=off` rows of `device.csv` (rp2040 and esp32s3 x `cifar_mobilenet` and `mnist_cnn`, mcugrad)
carry 24 pending cells (12 latency-class, 8 accuracy, 4 stack) and are filtered out of `device_latency.tex`, `device_memory.tex` and `device.tex`
(`fusion == "on"` filter) and absent from `ablations.tex` (no latency column). They are N01-N04. Class DEVICE-LATENCY
(also ACCURACY, STACK); script measure.py + collect_static.py; table change needed in `make_tables.py ablations()` (see A19).

`ablations.tex`: 0 pending or `---` cells. `linkmap.tex`: 0. `quant.tex`, `scale_rounding.tex`, `host_bitexact.tex`, `planner_peaks.tex`,
`quant_accuracy.tex`, `ir_passes.tex`: 0.

### 1c. `README.md`

| id | location | current text | what fills it | source | script | class |
|---|---|---|---|---|---|---|
| R01 | README.md:7-8 | "emits one self-contained C99 file ... that runs on an RP2040 or an ESP32-S3" | evidence of a run on a real part; today only cross-builds, QEMU and the host support it | `device.csv` `acc`, `n` | measure.py | TODO-TEXT (DEVICE-ACCURACY once run) |
| R02 | README.md:13-15 | "every number under `results/` is a real measurement or is explicitly marked `PENDING DEVICE` ... **No RP2040 or ESP32-S3 is attached to the measurement machine, so there are no on-device latency numbers yet.**" | remove or change after the first run | n/a | paper/README writer | TODO-TEXT |
| R03 | README.md:27-29 | "Firmware harness for RP2040 ... and ESP32-S3 ... running mcugrad, TFLM ... and onnx2c images through one benchmark protocol; QEMU runs ... (correctness + instruction counts only)" | the same | `device.csv` | measure.py | TODO-TEXT |
| R04 | README.md:42 | status row m7: "latency **PENDING DEVICE**" | `us_median`, `cycles_median` for mcugrad rows | `device.csv` | measure.py | DEVICE-LATENCY |
| R05 | README.md:43 | status row m8: "device rows **PENDING DEVICE**" | `tflm`, `tflm_ref` rows | `device.csv` | measure.py | DEVICE-LATENCY |
| R06 | README.md:148-153 | "`collect_static.py` (merge captured device logs and size files into `results/device.csv`) ... the targets run what they can and leave the rest `PENDING DEVICE`" | procedure text; stays valid; no `make measure` entry yet | n/a | add `measure` to Makefile and `bench/README.md` | TODO-TEXT |
| R07 | README.md:188-189 | reproducibility rule: "the cell reads `PENDING DEVICE`" | policy, correct; no change | n/a | n/a | OTHER (keep) |
| R08 | README.md:199-203 | "**No on-device measurements yet.** Every `n`, `acc`, `cycles_median`, `us_median`, `stack_bytes`, `clock_hz` cell in `results/device.csv` is `PENDING DEVICE` for all runtimes" | the six columns for 22 rows (132 cells); plus 8 TFLM `arena_bytes` not named in this list | `device.csv` | measure.py + collect_static.py | DEVICE-LATENCY (also ACCURACY, STACK) |

The README results table (L110-115, `mnist_cnn` flash / static RAM) has no pending cell: 4 rows, all STATIC-OK
(`device.csv` `flash_bytes`, `static_ram_bytes`). The README number list (L67-107) is hand-typed with `<!-- macro:X -->` comments checked by
`bench/check_doc_numbers.py`; it is not generated. A "Headline numbers" line on latency does not exist.

### 1d. `docs/QA.md` and `docs/EXPLAINER.md`: sections that discuss missing device numbers

`docs/QA.md`: preamble (L1-4); "A17. What is QEMU telling you, and what not?" (A. Professor, L131); "B16. Are all numbers really generated?" (B, L224);
"C7. Why didn't you compare instruction counts against CMSIS-NN?" (C, L273); "D1. Would you ship this instead of TFLM?" (D, L342);
"D2. What would it take to measure latency?" (L347); "D3. Is the generated code faster than TFLM?" (L352);
"### 30 seconds" and "### 2 minutes" (Pitches, L470, L478); "## Things NOT to claim" (L507); "### Chain 7: arena, stack and the RTOS on ESP32-S3" (L659);
"## Cheat sheet: 15 numbers to memorise" (L807).

`docs/EXPLAINER.md`: "## Two markers used throughout" (L14); "## 0.2 The 2-minute pitch" (L64); "## 0.3 The 10-minute pitch" (L100);
"## 2.14 The firmware harness and the MLPerf Tiny median protocol" (L684); "## 4.6 Fusion and planner ablations" (L1169); "## 4.7 QEMU emulation" (L1215);
"# 6. Limitations and honest answers (reviewer Q&A)" (L1389: Q1 L1400, Q2 L1410, Q13 L1485);
"## 7.1 The pipeline from checkpoint to paper" (L1571); "## 7.2 Make targets" (L1606); "## 7.3 What PENDING means, precisely" (L1637);
"# 8. Glossary" (L1682: entries 80-81); "# 9. Numbers cheat-sheet" (L1887).

### 1e. Appendix: `paper/journal/main.tex` and `paper/lbr/*.tex` (counts only)

| file | `\providecommand{...}{PENDING}` | lines containing "PENDING" | lines containing "pending" (case-insensitive) | "TODO" | "no board", "not yet", "once a board", "needs a board" | pending table cells reached via `\input` |
|---|---|---|---|---|---|---|
| paper/journal/main.tex (1706 lines) | 9 (L19-27, all dead, same 9 macros as A02-A10) | 13 | 21 | 1 (L52, `TODO Affiliation`) | 8 | 106 (device.tex 8 + device_memory.tex 26 + device_latency.tex 72) |
| paper/lbr/main.tex (149 lines) | 0 | 0 | 1 (L144: "latency on real RP2040 and ESP32-S3 cores is pending") | 0 | 0 | 0 (no table is `\input`) |
| paper/main.tex (reference) | 9 | 11 (L18-27, L517) | 13 (L18-27, L240, L443, L517) | 1 (L40) | 6 (L56, L239, L459, L479, L491, L494) | 8 (device.tex only) |

`paper/lbr/main.tex` also says (L142-144) "Residual `add` has no TFLM check yet", the same item as A16.

## 2. Literal numbers in running text (`paper/main.tex`)

Scanned L43-529 with comments, `\cite`, `\ref`, `\label`, capitalised generated macros and the units float32/int8/C99/RP2040/ESP32-S3
removed. Only digits that remain are listed. Digits inside table environments are generated and excluded. "flag" = a
measurement or log-derived fact typed into the prose; "ok" = a constant, definition or citation.

| line | text (shortened) | verdict |
|---|---|---|
| 73, 75, 76 | "65%", "22%", "25--55%", "about 35%", "15--30 kB" | ok (LIT, cited) |
| 173 | "rtol = 10^-3, atol = 10^-4" | ok (test constants from CLAUDE.md) |
| 171 | "4-D", "64-bit" (L212), "16-channel" (L219) | ok (definitions) |
| 216-220 | "two conv3x3-BN-ReLU-maxpool stages"; "six depthwise-separable blocks"; "three residual stages of 16, 32 and 64 channels with 1x1 projections" | ok (architecture definitions; parameter counts use macros) |
| 221-224 | "momentum 0.9, learning rate 0.05, batch 64", "weight decay 5x10^-4", "4-pixel pad", "40 epochs", "Seed 0" | ok (training recipe constants; could drift from `bench/train.py` flags) |
| 228, 230 | "264 KB SRAM, 2 MB flash", "512 KB SRAM", "ESP-IDF v5.5.5" (L231) | ok (datasheet and toolchain version; v5.5.5 should match `results/notes/esp32s3_build.md`) |
| 262, 352 | "Full 10,000-image test sets" | ok (dataset size) |
| 279, 281 | "seeds 0--2", "three seeds each" | ok (definition of the study) |
| 284 | "(one weight of one untrained checkpoint, counted in its fused and unfused graph)" | flag: explains `\ScaleRndAllWeightsDiff` (=2) with a hard-coded "one weight"; consistent today, would silently disagree if the macro changed |
| 293 | "each by one LSB" | flag: `ScaleRndCifarOneZeroSgdSZeroMaxAbsLogitDiff` = 1 exists in `numbers.tex:319` but is not used |
| 295 | "three times as many requantization steps" | flag: derived ratio (`NMults` 2,420 vs 810 is 2.99); macros exist, ratio typed |
| 299 | "Seeds 1 and 2" | ok (labels) |
| 321, 323 | "five-epoch recipe", "five epochs", "ten epochs" (L323) | ok (recipe definitions; `TrainMnistSgdSOneEpochs` = 5) |
| 323 | "seed 1 has not converged in five epochs" | flag: qualitative claim about a run; backing value `TrainMnistSgdSOneBestVal` = 97.16 exists, no macro in the sentence |
| 330 | "the deployed seed is the lowest of the three" | flag: comparative claim hard-coded; true today (`TrainCifarOneZeroSgdSZeroBestVal` 83.34 = `SeedsCifarOneZeroSgdBestValMin` 83.34) |
| 334 | "above the 85% top-1 quality target that the MLPerf Tiny rules set" | ok (LIT, cited) |
| 338-342 | "seeds 1 and 2 ... after epoch 29", "resnet8 twice, after epochs 13 and 32", "resumed ... epoch 29 ... epochs 10 and 32", "epochs 11--13 were discarded" | flag: run-provenance facts typed from `results/logs/*.jsonl` (headers with the second `"header": true` line); no macro. Not device data. |
| 358, 359 | "95% binomial half-width at n = 10,000" | ok (definition) |
| 364 | "16--128-channel CIFAR models" | ok (architecture; verify against model definition) |
| 436 | "a few of the 400 emitted images" | flag: hard-coded count and vague quantity; `onnx2c_baseline.md:156` says 5. Add a macro (A30) |
| 512 | "588 ms for 96x96 person detection on both cores with CMSIS-NN" | ok (LIT, vendor figure, cited `rpi2024tflm`) |
| 453-454 | "RP2040 static RAM by exactly that delta" (no digits; checked) | ok: `device.csv` static_ram off minus on = 12,288 B (CIFAR) and 4,704 B (MNIST), equal to the arena deltas |
| 475-479 | "the lower end of the 3.1--8.4x range", "the upper end" (macros) | ok, but the sentence prints `3.05` and then calls the same value the lower end of a range whose macro is `3.1`; see the `EmuRatioMin` rounding fix (`cf626dc`, `d6b01ee`) |
| 507 | "three architectures" | ok (mnist_cnn, cifar_mobilenet, resnet8) |

No hard-coded latency, cycle, energy or accuracy-on-device figure appears in the prose.

## 3. Summary

Counts of inventory items (rows in sections 1a-1c, composite items counted once under their primary class; K-rows, section 1d and 1e are not counted):

| class | items | cells / sentences |
|---|---|---|
| DEVICE-LATENCY (33 items) | A13, A14, A15, A19, A22, A23, A25, A27, R04, R05, R08, L01-L18 (18 rows), N01-N04 | `device.csv`: 66 cells (`cycles_median`, `us_median`, `clock_hz` x 22 rows); `device_latency.tex`: 54 of the 72 cells (MHz, Latency, Cycles); 8 sentences in `main.tex` plus 2 README status rows and the README limitations bullet |
| DEVICE-ACCURACY | secondary on A13, A14, A23, R01, R08, N01-N04; primary: the Acc. column of L01-L18 | `device.csv`: 44 cells (`n`, `acc`); `device_latency.tex`: 18 cells (Acc.) |
| DEVICE-STACK | secondary on A23, R08, N01-N04; primary: the Stack column of M01-M18 | `device.csv`: 22 cells (`stack_bytes`); `device_memory.tex`: 18 cells |
| ENERGY | none | 0 existing cells or sentences; no `results/energy.csv` |
| STATIC-OK | K01, K03, K05, K08, K09, K11 and the README table (4 rows) | already real; not counted in the pending total |
| TODO-TEXT | A01, A11, A20, A24, A26, R01, R02, R03, R06 | 9 items |
| OTHER | A02-A10 (9 dead `\providecommand`), A12, A16, A17, A18, A21, A28, A29, A30, D01-D08 (TFLM arena), R07 | 26 items; D01-D08 are the 8 `arena_bytes` cells in `device.csv` |

Totals: `device.csv` 140 pending cells = 66 latency-class + 44 accuracy + 22 stack + 8 TFLM arena. `paper/tables`: 106 pending
cells (8 + 72 + 26), of which `main.tex` shows 8 (`device.tex`).

What a single `make measure` run (one RP2040 and one ESP32-S3, all three runtimes) would fill:

- All 22 x 6 = 132 cells of `n`, `acc`, `cycles_median`, `us_median`, `stack_bytes`, `clock_hz` in `device.csv`, plus the 8 TFLM
  `arena_bytes` cells, if `measure.py` also prints `arena_bytes` (the harness already does, see `docs/DEVICE_RUNBOOK.md` section 1).
  That clears D01-D08, L01-L18, M01-M18, N01-N04 and the table cells in `device.tex`, `device_latency.tex`, `device_memory.tex`.
- It makes A13, A14, A15, A22, A23, A25, A27, R04, R05, R08 writable as measured statements. It does not fill A19 by itself:
  `make_tables.py ablations()` has no latency column, so that needs a code change as well as the 4 `fusion=off` rows.
- One caveat for `acc` on the `..._randinit` rows (L02, L05): there the cell is only an agreement check against the host.

What needs the energy bench: nothing that exists now. It is net-new content (a new `results/energy.csv`, a new table and a
paragraph, a `make_tables.py` reader and `make_tables.py` macros).

What is a text edit for the paper writer, with no new measurement: A01, A02-A10 (delete the 9 dead `\providecommand` lines and the L17-18
comment), A11 (affiliation), A20, A24, A26, R01-R03, R06, the caption/table mismatch A18, K02 (add "host-measured" to the abstract's
"right-sized arena", or confirm it on the board), and the hard-coded prose in section 2 (284, 293, 295, 323, 330, 338-342, 436).

Host-side gaps unrelated to the board (OTHER): A12/A16/A17 (residual `add` and ResNet-8 against TFLM, ResNet-8 int8
accuracy), A21 (Xtensa ratio unexplained), A30 (onnx2c argmax count into a macro), A28/A29 (literature absence claims).

Observation to verify, not asserted as an error: `device.csv` gives `esp32s3` `mcugrad` `mnist_cnn` and `esp32s3` `onnx2c` `mnist_cnn`
the identical `flash_bytes` 989,967, and `linkmap.csv` splits them into groups whose sums are identical
(9,432 + 2,221 + 193,314 + 785,000 and 9,432 + 2,114 + 193,421 + 785,000), while their `.size` totals differ (5,960,691 vs 6,031,071).
