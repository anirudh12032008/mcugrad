# Audit of paper/build/main.pdf against the repository

Audited: `paper/build/main.pdf` (10 pp, built from `main.tex` at 1d16b06). Read-only; every
number in prose, tables and captions was traced to `results/*.csv`, `results/MILESTONE_*.md`,
`results/ABLATIONS.md`, `results/notes/*.md`, `results/logs/*.jsonl`, `results/sizes/*`,
`firmware/generated/*/{model,testset}.h`, `mcugrad/models.py`, firmware config, or a citation.

Verdicts: MATCH (verbatim in a source), DERIVED (arithmetic re-done here), CONFIG (a build
constant, verified in source), LIT (literature figure; cite adjacency checked), UNSUPPORTED,
INCONSISTENT.

## 1. Number-by-number table

KB throughout the paper = KiB (B/1024), consistent with `Table III` (837,952 B -> 818).

### Abstract / Intro / Conclusion (p.1, p.8)

| # | Number | Where | Source | Verdict |
|---|---|---|---|---|
| 1 | 9,122 params (mnist_cnn) | Abs, IV | `models.py` param_count; `logs/mnist-sgd-s0.jsonl` header `param_count` | MATCH |
| 2 | 38,602 params (cifar_mobilenet) | Abs, IV | `models.py`; `logs/cifar10-sgd-s0.jsonl` header | MATCH |
| 3 | "loses one image in 10,000 (98.70% vs 98.69%)" | Abs, VIII | `quant.csv` mnist per_channel fp32 0.9870 / int8 0.9869 | MATCH; 1 image = 0.01 pp x 10,000 DERIVED ok |
| 4 | 25–55% SRAM, ~35% flash (EON) | I | `refs.bib` hymel2022edgeimpulse, cite [2] adjacent | LIT (cite present; bib entry carries `% UNVERIFIED` note) |
| 5 | "MicroFlow smaller footprint than TFLM" | I, V.F | carnelos2024microflow [3] adjacent | LIT (bib entry `% UNVERIFIED`) |
| 6 | "five of six mobile CNNs, within 8% on the sixth" | II | Pisarchyk & Lee [29] adjacent | LIT |
| 7 | first-fit ratio "at least five" | II | [30],[31] adjacent | LIT |
| 8 | uTensor "in 2017" | II | [4] adjacent | LIT |

### III Method (p.2–3)

| # | Number | Where | Source | Verdict |
|---|---|---|---|---|
| 9 | rtol 1e-3, atol 1e-4 | III-A | CLAUDE.md convention; tests | CONFIG |
| 10 | 16-bit exp LUT | III-D | `MILESTONE_5.md` "softmax via 16-bit exp LUT" | CONFIG |
| 11 | "on both reported models it [hill-climb] never moves" | III-C | `planner.csv`: greedy == bound for mnist_cnn, cifar_mobilenet (and cifar_resnet_tiny) | MATCH (see I-7: Table V has three models) |

### IV Experimental Setup (p.3–4)

| # | Number | Where | Source | Verdict |
|---|---|---|---|---|
| 12 | 8 and 16 channels (mnist_cnn) | IV Models | `MILESTONE_5.md` "conv2d_fused 1->8", "8->16" | MATCH |
| 13 | six depthwise-separable blocks | IV | `models.py` cifar_mobilenet loop, 6 tuples | MATCH |
| 14 | momentum 0.9, lr 0.05, batch 64, cosine | IV | `bench/train.py` L88,107,108; jsonl headers | CONFIG (MATCH in log headers) |
| 15 | MNIST 5 epochs, wd 0, no aug | IV | `logs/mnist-sgd-s0.jsonl` header | MATCH |
| 16 | CIFAR 40 epochs, wd 5e-4, augment (4-px pad crop + flip) | IV | `logs/cifar10-sgd-s0.jsonl` header | MATCH (crop/flip detail: `bench/train.py`, CONFIG) |
| 17 | seeds 0, 1, 2 | IV, V.A | `logs/mnist-sgd-s{0,1,2}.jsonl` | MATCH |
| 18 | 264 KB SRAM / 2 MB flash (Pico); 512 KB SRAM (ESP32-S3) | IV Boards | datasheet facts | LIT (uncited, common knowledge; fine) |
| 19 | 125 MHz RP2040 | IV | `firmware/rp2040/main.c:48 set_sys_clock_khz(125000)` | CONFIG |
| 20 | 240 MHz ESP32-S3 | IV | `firmware/esp32s3/sdkconfig.defaults` CPU_FREQ_MHZ=240 (both projects) | CONFIG |
| 21 | ESP-IDF v5.5.5 | IV | `notes/esp32s3_build.md`, `MILESTONE_7.md` | MATCH |
| 22 | -O3 Release; -std=c99 -Wall -Wextra -pedantic -Werror -Os -ffreestanding -nostdlib | IV | `MILESTONE_7.md` compile-only proof | CONFIG |
| 23 | 1,000 MNIST test images | IV, V | `generated/mnist_cnn/testset.h TESTSET_N 1000` | MATCH |
| 24 | 400 CIFAR test images | IV, V | `generated/cifar_mobilenet/testset.h TESTSET_N 400` | MATCH |
| 25 | 200 randinit images | Table VI | `generated/cifar_mobilenet_randinit/testset.h TESTSET_N 200`; `host_bitexact.csv` | MATCH |
| 26 | five passes (BENCH_RUNS) | IV, Tab II caption | `bench_main.c`, `MILESTONE_8.md` "BENCH_RUNS=5" | CONFIG |
| 27 | 1 MHz timer, 125-cycle granularity | IV | 125 MHz / 1 MHz = 125 | DERIVED ok |
| 28 | 4 KiB core-0 stack | IV | `rp2040_*.size .stack_dummy 4096`; `host_main.c` 4096 | CONFIG |
| 29 | 16 KiB main task | IV | `sdkconfig.defaults MAIN_TASK_STACK_SIZE=16384` | CONFIG |
| 30 | 3 MB app partition | IV | `partitions.csv` 0x300000 | CONFIG |
| 31 | TFLM arena = 4 x planner peak + 16 KiB | IV | `MILESTONE_8.md`: 47,744 = 4x7,840+16,384; 98,304 = 4x20,480+16,384 | DERIVED ok |
| 32 | MLPerf Tiny "minimum of ten seconds" | IV | [50],[51] adjacent | LIT |
| 33 | tflite-micro commit 9f638f1; pico-tflmicro dfea53b | IV/refs | `MILESTONE_8.md` L5–6 | MATCH |

### Table I / V.B IR passes (p.4–5) vs `results/ir.csv`

| # | Number | Verdict |
|---|---|---|
| 34 | All 18 rows (nodes, consts, mismatches, max rel err, argmax agree) | MATCH, every cell (5.717e-4 -> 5.7e-4, 7.167e-4 -> 7.2e-4, 7.596e-5 -> 7.6e-5, 1.357e-4 -> 1.4e-4, 1.793e-4 -> 1.8e-4 rounding ok) |
| 35 | prose: 7,544 of 1,000x10; 896 of 100x10; 812/812; 896->909; 7,544->7,310; 11->8; 43->16; consts 13->6, 68->28; 7.2e-4, 1.4e-4 | MATCH |
| 36 | "100-image cifar_mobilenet slice" | MATCH (n_images=100) |

### Tables II/III/VII memory (p.5, p.7) vs `results/device.csv` and `results/sizes/`

| # | Number | Source bytes | KB | Verdict |
|---|---|---|---|---|
| 37 | Arena 20 / 20 / 8 (x2 boards) | 20480 / 20480 / 7840 | 20.0 / 7.66->8 | DERIVED ok |
| 38 | Static RAM rp2040 mcugrad 31/29/23 | 31720 / 30120 / 23880 | 30.98/29.4/23.3 | DERIVED ok |
| 39 | Static RAM esp32s3 mcugrad 37/35/29 | 37796 / 36196 / 29956 | 36.9/35.3/29.3 | DERIVED ok |
| 40 | Static RAM tflm 110/65/113/68 | 112296 / 66536 / 115708 / 69924 | 109.7/65.0/113.0/68.3 | DERIVED ok |
| 41 | Flash rp2040 mcugrad 1,295/694/818 | 1325640 / 711040 / 837952 | 1294.6/694.4/818.3 | DERIVED ok |
| 42 | Flash esp32s3 mcugrad 1,437/837/966 | 1471427 / 856851 / 989187 | 1436.9/836.8/966.0 | DERIVED ok |
| 43 | Flash tflm 1,423/939/1,560/1,054 | 1456800 / 961368 / 1597003 / 1079351 | 1422.7/938.8/1559.6/1054.0 | DERIVED ok |
| 44 | device.csv static cells vs `results/sizes/*.size` | rp2040 mnist: .boot2+.text+.rodata+.binary_info+.data = 256+36844+796864+44+3944 = 837,952; RAM = 192+3944+19744 = 23,880; cifar: 256+43092+1278304+44+3944 = 1,325,640; RAM 192+3944+27584 = 31,720; tflm mnist: 256+139508+815312+44+6248 = 961,368, RAM 192+6248+60096 = 66,536; tflm cifar: 256+135876+1314376+44+6248 = 1,456,800, RAM 192+6248+105856 = 112,296 | | DERIVED ok |
| 45 | All PENDING DEVICE cells (Table II all; Table III stack, tflm arena; Table VII latency) | `device.csv` PENDING DEVICE | | MATCH |
| 46 | Table VII arena/flash 20/1,295; 20/694; 8/818; 20/1,437; 20/837; 8/966 | same rows as Table III | | MATCH |

### V.F model-only flash and comparisons (p.7)

| # | Number | Arithmetic | Verdict |
|---|---|---|---|
| 47 | test set 767 KB (MNIST) | 1000 x (784+1) = 785,000 B = 766.6 KiB | DERIVED ok |
| 48 | test set 1,200 KB (CIFAR) | 400 x (3072+1) = 1,229,200 B = 1200.4 KiB | DERIVED ok |
| 49 | model-only 52 KB mnist_cnn | 837,952 - 785,000 = 52,952 B = 51.7 KiB | DERIVED ok (M8 text says 52,952 B, agrees) |
| 50 | model-only 94 KB cifar_mobilenet | 1,325,640 - 1,229,200 = 96,440 B = 94.2 KiB | DERIVED ok (NB `MILESTONE_8.md` L286 says 98,384 B — the milestone note, not the paper, is wrong; see I-8) |
| 51 | TFLM model-only 172 KB / 222 KB | 961,368-785,000 = 176,368 B = 172.2 KiB; 1,456,800-1,229,200 = 227,600 B = 222.3 KiB | DERIVED ok |
| 52 | "raw ELF totals 818 KB and 1,295 KB"; "(939 KB and 1,423 KB raw)" | Table III | MATCH |
| 53 | ".text 36 KB vs 136 KB" | 36,844 / 139,508 B = 36.0 / 136.2 KiB | DERIVED ok |
| 54 | tightened TFLM static RAM 28 KB | `tflm/rp2040_mnist_cnn.tight-arena-10368.size`: 192+6248+22720 = 29,160 B = 28.5 KiB | DERIVED ok (28.48 -> 28) |
| 55 | TFLM host arena 10,368 B / 46,800 B | `MILESTONE_8.md` L223,225 | MATCH |
| 56 | mcugrad 7,840 / 20,480 B | `planner.csv`, `model.h MODEL_ARENA_BYTES` | MATCH |
| 57 | TFLM host acc 98.20% / 83.25% | 982/1000, 333/400 (`MILESTONE_8.md` host table) | DERIVED ok |
| 58 | "0 in 1,000 / 0 in 1,000 / 0 in 200" | `host_bitexact.csv` | MATCH |
| 59 | "planner arena lives inside .bss" | 7,840 < .bss 19,744; 20,480 < 27,584 | consistent |
| 60 | "ordering same on ESP32-S3; mcugrad smaller in flash and RAM for both models" | 37<113, 29<68, 1437<1560, 966<1054 | DERIVED ok |
| 61 | "1000-image CIFAR set exceeds Pico flash, .rodata overflow" | `MILESTONE_7.md` L78–79 (`.rodata will not fit`, overflow 1,071,796 B) | MATCH |

### Table IV / V.C quantization (p.5–6) vs `results/quant.csv`

| # | Number | Verdict |
|---|---|---|
| 62 | mnist pc 98.70/98.69/0.01; pt 98.70/98.71/-0.01; cifar pc 83.34/83.08/0.26; pt 83.34/83.21/0.13; calib n=512 | MATCH; drops DERIVED ok |
| 63 | caption "CIFAR-10: full 10,000-image test set" | `MILESTONE_5.md` "Full 10k CIFAR-10 run", `logs/quant_cifar10k.stdout` | MATCH (csv has no n column) |
| 64 | Fig. 3 / prose: head 0.05 pp per-channel; convs <= 0.01 pp | quant.csv bias_add 0.0005; relu 0.0001, relu_1 0.0000 | MATCH |
| 65 | cifar "no single layer more than 0.15 pp" | max |drop| = relu_10 pc 0.0015 | MATCH |
| 66 | "16–128 channels wide" | models.py stem 16, blocks 32..128 | MATCH |
| 67 | "within binomial standard error" | M5: 0.38 pp at n=10k, p=0.83 | consistent |
| 68 | 85% MLPerf Tiny IC threshold | true value, but no `\cite` adjacent in V.A (main.tex L445) | LIT, cite missing (I-5) |

### Table V / V.D / VI planner (p.5, p.7) vs `results/planner.csv`

| # | Number | Verdict |
|---|---|---|
| 69 | All 12 rows peak / bound | MATCH |
| 70 | Over bound 70.0 / 225.6 / 133.5 | 13328/7840-1 = 70.0%; 66688/20480-1 = 225.6%; 114752/49152-1 = 133.5% | DERIVED ok |
| 71 | saving 41.2% / 69.3% / 57.2% | 5488/13328 = 41.18; 46208/66688 = 69.29; 65600/114752 = 57.17 | DERIVED ok; matches `ABLATIONS.md` |
| 72 | 78,042 params cifar_resnet_tiny | models.py | MATCH |
| 73 | "two hand-built lifetime sets ... hill-climb attains the bound where first-fit and best-fit do not" | `tests/test_planner.py::test_strategies_can_differ` (1488 vs 2096/2272; 1184 vs 1520) | MATCH |
| 74 | "16-byte aligned slot" no_planner | `ABLATIONS.md` | MATCH |

### V.A training (p.5) vs `results/train_curves.csv`

| # | Number | Verdict |
|---|---|---|
| 75 | 98.70% best val, 5 epochs | s0 epoch 5 val 0.9870 | MATCH |
| 76 | 83.34% at epoch 40 of 40, final train 84.47% | epoch 40 val 0.8334 (max), train_acc 0.84472 | MATCH |
| 77 | 42.3 h CIFAR; 1.1 h MNIST | 152,122.8 s / 3600 = 42.26; 3,791.7 / 3600 = 1.05 | DERIVED ok |
| 78 | 3-seed mean 98.21, std 0.91 pp, range 97.16–98.77 | best vals 98.70/97.16/98.77: mean 98.21; sample sd sqrt((0.49^2+1.05^2+0.56^2)/2) = 0.91 | DERIVED ok |
| 79 | seed 1 train acc 96.83% vs 99.09% seed 0 | s1 e5 0.96825; s0 e5 0.99087 | MATCH |
| 80 | "starts from a markedly higher initial loss" | s1 e1 loss 0.536 vs 0.168 / 0.185 | MATCH |

### Cross-references

| Ref | Resolves to | OK |
|---|---|---|
| Table I (III-B, V.B) | ir_passes | yes |
| Table II (V.F) | device latency | yes |
| Table III (IV, V.F) | device memory | yes |
| Table IV (III-D, V.C, V.E, VI) | quant accuracy | yes |
| Table V (V.D) | planner | yes |
| Table VI (III-D, V.E) | host bitexact | yes |
| Table VII (VI) | ablations | yes |
| Fig. 3, 4, 5 | quant / planner / train | yes |
| Fig. 1, 2 | never referenced in text (`fig:latency`, `fig:memory` have `\label` but no `\ref`) | NO (I-1, I-2) |
| Sec. III-A..E, IV, V, VI refs | correct | yes |

## 2. Issues (exact fixes)

1. **INCONSISTENT — Fig. 1 (p.6) is an empty chart.** Every latency cell is PENDING DEVICE, so
   `results/figures` renders a plot whose y-axis spans -0.04..0.04 ms with no bars, plus
   overlapping x-labels. It is also never referenced. Fix: drop `\begin{figure}...fig:latency`
   from `main.tex` until `device.csv` has latency rows, or make `bench/make_figures.py` skip
   the figure when all cells are PENDING.
2. **INCONSISTENT — Fig. 2 (p.6) is never referenced** and its x-tick labels are illegibly
   overprinted (10 configurations x 3 label lines). Fix: add `Fig.~\ref{fig:memory}` in V.F
   ("Tables II and III and Fig. 2 ..."), and rotate/shorten tick labels in the figure script,
   or drop the figure since Table III carries the same numbers.
3. **INCONSISTENT — III-C says "on both reported models it therefore never moves"** (hill-climb
   starts at the bound), but Table V / V.D report three models (cifar_resnet_tiny included) on
   which greedy also hits the bound. Fix: "on all three reported graphs".
4. **UNSUPPORTED bib entries behind the intro's only quantitative literature claim.**
   `refs.bib` marks `hymel2022edgeimpulse` (25–55% SRAM, ~35% flash) and `carnelos2024microflow`
   as `% UNVERIFIED`. The cites are adjacent (ok), but the entries' venues/pages are flagged
   unverified by the author. Fix: verify the two entries (or cite the arXiv versions only, which
   the entries already carry) and remove the UNVERIFIED comments.
5. **LIT figure without adjacent cite:** "below the 85% MLPerf Tiny image classification
   threshold" (V.A, `main.tex` L445). Fix: append `~\cite{banbury2021mlperftiny}` (the key used
   for [50]).
6. **Minor wording:** V.F "the link failed with a .rodata overflow" — the linker message is
   `.rodata will not fit in region FLASH / region FLASH overflowed by 1,071,796 bytes`
   (`MILESTONE_7.md` L78–79). Accurate enough; optionally quote the overflow size.
7. **Table IV caption vs Sec. VII:** caption says "Single seed; no confidence intervals",
   V.C prose then quotes "binomial standard error" (0.38 pp is in M5 but not printed in the
   paper). Fix: either print the 0.38 pp figure in V.C or drop "within a binomial standard
   error" to a qualitative phrase. Not a number error.
8. **Repository note (not in the PDF):** `results/MILESTONE_8.md` L286 states model-only
   code+data of 98,384 B for cifar_mobilenet; the size file gives 1,325,640 - 1,229,200 =
   96,440 B (the paper's 94 KB is derived correctly from the latter). The milestone text should
   be regenerated / corrected; CLAUDE.md forbids hand-editing numbers, so re-run the generating
   step or annotate.
9. **Cosmetic:** Fig. 5 legend labels ("cifar10-sgd-s0", "mnist-sgd-s0/1/2") are run ids, not
   the model names used in the text; Fig. 3 x-labels overlap. No numeric impact.

No number in the PDF's prose, tables or captions was found to contradict its source file, and
every stated comparison (52 vs 172 KB, 94 vs 222 KB, 36 vs 136 KB, 23 vs 65/28 KB, 41.2% /
69.3% / 57.2%, 3-seed statistics) re-derives from the tables in the same PDF.

## 3. Counts

- Numbers / claims checked: 80 line items (approx. 190 individual cells including all table rows)
- MATCH: 38 — DERIVED (arithmetic verified): 25 — CONFIG: 10 — LIT: 7
- Numeric mismatches against source: **0**
- Issues raised: 9 (2 unreferenced/empty figures, 1 wording inconsistency, 1 unverified bib
  pair, 1 missing cite, 1 milestone-note arithmetic error outside the PDF, 3 minor/cosmetic)
