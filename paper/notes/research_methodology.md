# Research notes: benchmarking conventions, venue fit, reviewer bar, precedent

Written 2026-09-22 against `paper/main.tex` (tree at 1ad432e + uncommitted M7/M8), `results/MILESTONE_{7,8}.md`,
`results/schema.md`, `paper/notes/REVIEW.md`, `bench/`, `firmware/`. Every reference below was checked
against arXiv / publisher / conference pages on 2026-09-22 unless marked UNVERIFIED. Nothing in
`main.tex` or `refs.bib` was edited.

---

## 1. Benchmarking-methodology literature and the conventions this paper must follow

### 1.1 What the standard-setting sources actually say

**MLPerf Tiny (Banbury et al. 2021, arXiv:2106.07597; rules at mlcommons/tiny).**
- Four closed-division workloads with quality thresholds: KWS DS-CNN on Speech Commands (90 % top-1),
  VWW MobileNet on Visual Wake Words (80 %), IC ResNet-8 on CIFAR-10 (85 %), AD deep autoencoder on
  ToyADMOS (0.85 AUC). Closed division allows PTQ from the supplied calibration set only; no retraining.
- Latency protocol (paper §4): "Perform this five times: download an input stimulus, load the input
  tensor, run inference for a minimum of 10 seconds and 10 iterations, measure the inferences per second
  (IPS); report the median IPS of the five runs as the score."  Reported unit is **median IPS over 5
  runs**, each run ≥10 s and ≥10 iterations.
- Energy: "identical to latency, but ... measure the total energy used in the timing window and compute
  micro-Joules per inference." Measured with EEMBC EnergyRunner and an LPM01A / Joulescope JS110 /
  Keysight N6705; "only the power delivered to the core is measured"; level-shifter power excluded.
  "Power measurement is encouraged but not required."
- Reference platform: NUCLEO-L4R5ZI, TFLM "known-good snapshot", bare-metal Mbed, GCC-ARM.
- Reporting: implementation "documented to a level of detail that allows reproduction of the results by
  a third party"; hardware, software stack, conversion scripts identified. No mandatory flash/RAM
  columns in the rules, but every reference submission ships a linker map.

**TFLM paper (David et al., MLSys 2021).** Boards: Sparkfun Edge (Apollo3, Cortex-M4 @ 96 MHz) and an
Xtensa HiFi Mini DSP @ 10 MHz. Memory is split into **persistent** vs **non-persistent** arena
allocations plus interpreter footprint ("less than 2 KB"). Latency is reported as **total cycles** and
**calculation cycles**, interpreter overhead = difference. Notes that offline (pre-planned) memory
planning "imposes less overhead on the MCU during initialization" but gives no comparison, which is
exactly the gap an AOT compiler paper should fill with a number.

**MicroNets (Banbury et al., MLSys 2021).** Boards STM32F446RE / F746ZG / F767ZI. "We measure latency
on the MCU using the Mbed Timer API" with TFLM + CMSIS-NN. "SRAM consumption is obtained using the TFLM
recording memory APIs" = tensor arena **plus persistent buffers** (quant params, tensor structs).
**"Flash is the flash consumption of the model", i.e. the size of the .tflite flatbuffer; "Binary
refers to the size of the compiled binary"** reported separately. Latency shown to be linear in op
count (r² 0.95–0.99) on these boards, which is why they trust per-model single measurements.

**MCUNet / TinyEngine (Lin et al., NeurIPS 2020).** Boards STM32F412 / F746 / F765 / H743; "all the
latency is normalized to STM32F746 with 216 MHz CPU"; peak SRAM and Flash reported per model, compared
against TF-Lite Micro and CMSIS-NN. The comparison is **against optimized kernels**, not reference C.

**CMSIS-NN (Lai et al. 2018, arXiv:1801.06601).** 4.6× runtime and 4.9× energy improvement over
baseline on Cortex-M; the community's default meaning of "optimized baseline" on Cortex-M.

**DORY (Burrello et al., IEEE TC 70(5), 2021).** Reports MAC/cycle from hardware cycle counters,
pJ/MAC from measured energy, and fps, on GAP8; compares to vendor toolchain and to STM32F746.

**MLonMCU (van Kempen et al., CODAI@ESWeek 2022, arXiv:2306.08951).** Reports cycles and a
**ROM/RAM breakdown into code / data / model** from the linker map, across TFLM, microTVM AOT,
CMSIS-NN and muRISCV-NN. Cycles come from ETISS ISS, not silicon; they say so.

**microTVM AOT (Liu et al., CODAI@ESWeek 2022, arXiv:2304.04842).** AOT code generator to C for
bare-metal Cortex-M4F; the most direct prior "compile the graph to C" workshop paper.

**Edge Impulse / EON (Hymel et al. 2022, arXiv:2212.03332).** EON "eliminates the need for the TFLM
interpreter by generating code that directly calls the underlying kernels"; claims RAM/ROM reduction.
Vendor whitepaper level of rigour; the reviewer will expect this paper to do better.

**EdgeMark (Hasanpour et al., J. Systems Architecture 2025, arXiv:2502.01700).** Automated
cross-tool benchmarking (TFLM, Edge Impulse, Ekkono, Renesas eAI); useful as the "how to compare
toolchains fairly" citation.

**Bartoli et al. (IJCNN 2025, arXiv:2505.15622).** Critique of MLPerf Tiny: latency/accuracy/energy
need separate setups; propose measuring energy+latency together, split into pre-/inference/post
phases, **1,000 iterations per model**, device runs autonomously (no host in loop). Your harness already
matches the "autonomous" part.

**Sudharsan et al. (IEEE WF-IoT 2021).** 30 FC nets × 7 commodity boards; onboard latency and
accuracy tables. Low bar, but establishes that "commodity board" papers report per-board tables.

**Hoefler & Belli (SC'15).** The generic statistics rule set reviewers quote: report median with
non-parametric CIs, state number of repetitions, never report a mean without a variance, give the
full distribution when it is not normal.

**Cortex-M0+ specifics.** Chhetri et al. (2026, arXiv:2603.19340) benchmark PQC on the RP2040 at
125 MHz and report that two physical devices agree to 0.075 %, i.e. build configuration dominates
variance on this part. This is the precedent for "one board is enough for latency, but say so and give
the second board if you have it". No peer-reviewed CNN-on-M0+ paper with a cycle-accurate protocol was
found; the Raspberry Pi/TFLM blog and Edge Impulse posts are the existing comparators.

### 1.2 Conventions distilled (what a reviewer will check against)

| Quantity | Community convention | main.tex today | Violation? |
|---|---|---|---|
| Latency | median over ≥10 iterations, ≥5 independent runs (MLPerf: 5 × ≥10 s); state warm-up; give min/max or IQR (Hoefler) | median over n=1000 images, one warm-up, one boot; only median lands in `device.csv` (`bench_main.c` prints min/mean/max too) | Partial. Need ≥5 power-cycles and a spread column. |
| Cycle source | DWT `CYCCNT` on M3+; timer-derived where no DWT, stated explicitly | Stated (timer×125, 125-cycle granularity; `ccount` on S3) | OK. |
| Clock / flags | Reported clock and compiler+flags for both runtimes | `clock_hz` reported; mcugrad `-O3` (pico-sdk Release); TFLM host "Makefile's own level"; pico-tflmicro flags not stated | Partial. State pico-tflmicro's optimisation level and confirm equality. |
| RAM | Split arena (activations) / persistent runtime / static .data+.bss / stack HWM (TFLM paper, MicroNets) | Arena, static RAM (.data+.bss+vector table), stack HWM planned; TFLM "used arena" vs capacity | OK in design; on-device rows PENDING. Add TFLM persistent vs non-persistent split from the board's `RecordingMicroAllocator` if cheap. |
| Flash | Model bytes (weights / .tflite) separate from binary size (MicroNets); test data never inside the number | Table `tab:memory` flash includes 785 KB embedded test set; model-only stated only in prose | **Violation.** Primary column must be model-only (weights + generated code) with the test set as a separate row or excluded. |
| Accuracy | Full test set; quality threshold; on-device accuracy reported | MNIST full 10 k; CIFAR int8 on 1,000-image subset; on-device PENDING | **Violation** for CIFAR. Run all 10 k through the host-built C (bit-exact with the sim, 0.8 ms/img). |
| Seeds / CIs | ≥3 seeds or explicit single-seed disclaimer | Single seed, disclaimed | Tolerated at workshops, not at MLSys/journals. |
| Energy | µJ/inference, core rail only, stated instrument (MLPerf: "encouraged") | Absent | Acceptable if stated; expected at MLSys / IoT-J. |
| Baseline kernels | Compare against the optimized library the community uses on that core (CMSIS-NN, ESP-NN) | RP2040: CMSIS-NN variants (on M0+, no DSP); ESP32-S3: esp-tflite-micro (pulls ESP-NN automatically); host: reference | OK for RP2040; on S3 the TFLM baseline will be ESP-NN assembly and mcugrad scalar C; this must be stated and ideally both ESP-NN on/off reported. |
| Workloads | MLPerf Tiny's four, or justify | Two custom nets | Weak; see §3 item 5. |
| Reproducibility | Pinned commits, scripts that regenerate every number, third-party reproducible | Strong (`make results`, `results/sizes/*.size`, pinned SHAs) | OK; package as artifact. |

---

## 2. Venue fit

Deadlines below are the ones found on 2026-09-22; verify before submitting.

| Venue | Format / limit | Next cycle | What reviewers prioritise | Fit |
|---|---|---|---|---|
| **Edge AI Research Symposium** (ex-tinyML Research Symposium) | 2025: ≤6 pages excl. refs, tinyML Overleaf template, double-blind, proceedings on arXiv. 2026 edition (San Diego, Mar 24–26 2026): accepted papers to IEEE Pervasive Computing; deadline was Dec 22 2025 (extended). 2026 page limit UNVERIFIED (EasyChair CfP omits it). | Expect ~Dec 2026 for 2027 | Real boards, MLPerf-Tiny-style tasks, systems+software crossover ("intersect at least two areas"), practical reproducibility; tolerant of small models | **Best fit for current scope** once device rows exist. |
| **MLSys** (2027) | ≤10 pages excl. refs, 2-column, double-blind; optional ACM-badged artifact evaluation (2-page AE appendix) | Submission opens Oct 10 2026, deadline **Oct 30 2026**, notification Feb 28 2027 | Systems contribution with measured speed/memory on hardware vs strong baselines, multiple workloads, ablations with statistics, artifact | Reachable only with §3 items 1–5 done; the "from-scratch" angle alone will not carry it. |
| **IEEE Embedded Systems Letters** | ≤4 pages **including** figures/tables/refs (up to 8 with $125/page); one-month turnaround | Rolling | One crisp novel result | Good for a letter on "bit-exact simulator → C → TFLM agreement + planner-at-lower-bound"; drop everything else. |
| ESWEEK (CODES+ISSS / EMSOFT) 2026 | ≤12 pages IEEE Trans. 2-col incl. refs; accepted papers in IEEE TCAD | 2026 deadline (Mar 30) passed; 2027 ~Mar/Apr | Formal-ish contribution, design methodology, HW/SW co-design | Planner/verification story fits CODES+ISSS; needs the ESP32-S3 half. |
| CODAI workshop @ ESWeek | Short workshop papers (MLonMCU and the microTVM-AOT paper appeared there) | Yearly, ~Jul | Toolchains, benchmarking infrastructure | Good fallback for the harness + bit-exact story as-is. |
| IEEE IoT Journal | Overlength charges beyond 8 pages (search-result figure, UNVERIFIED against current author guide) | Rolling | Application-facing, energy, deployment at scale | Weak fit unless energy + a sensor task is added. |
| ACM TECS | ~25 pages typical, no page charges | Rolling | Full-length systems journal paper | Fit after all 10 items in §3; slow. |
| DATE / ICCAD | UNVERIFIED this pass (page limits not checked) | n/a | EDA-flavoured; planner-as-optimisation could fit DATE | Lower priority. |
| NeurIPS/ICML TinyML-type workshops | 4–8 pages, arXiv | Varies | Algorithms; msf-CNN went to NeurIPS main track | Low fit: this is a systems paper. |

Recommendation: target **Edge AI Research Symposium (2027)** as the primary, with MLSys 2027 as
the stretch if items 1–5 land before Oct 30 2026; split off an **ESL letter** on the bit-exact
verification chain now, since it needs no board.

---

## 3. Reviewer bar: ten requirements, in priority order

Feasibility is judged from `bench/`, `firmware/`, `mcugrad/quant/quantize.py` and `mcugrad/codegen/emit.py`.

1. **Real board numbers for every non-PENDING cell (latency, on-device accuracy, stack, clock) on both boards and both runtimes.** Without this the paper has no result a systems reviewer can score.
   *Do:* buy/borrow a Pico (~$4) and an ESP32-S3 dev board; install ESP-IDF v5.5 (~5 GiB); re-emit the CIFAR test set with `bench/bench_codegen.py --n 400` then `bench/export_tflite.py` so both firmwares fit 2 MB; follow the step lists in MILESTONE_7/8; `collect_static.py` / `collect_tflm_static.py` fill the CSVs. Confirm TFLM's board `arena_bytes` and rebuild with `-DMCUGRAD_TFLM_ARENA_BYTES=<n>` for the static-RAM column.
   *Feasible:* yes; harness, parsers, CSV plumbing and firmware all exist and link. Blocking item is hardware + IDF install.

2. **Latency protocol matching MLPerf Tiny / Hoefler.** ≥5 power cycles per configuration, report median and min–max (or IQR) over the n images, plus across-boot spread; n=1000 inferences already exceeds "≥10 iterations, ≥10 s".
   *Do:* `bench_main.c` already prints `cycles_{min,median,mean,max}` and `us_*`; widen `schema.md`/`device.csv` with `us_min`, `us_max` (or `us_p95`) and a `boots` column; `collect_static.py` takes the median-of-medians over `results/logs/device/<board>_<model>.{1..5}.log`. Optionally a second physical Pico (Chhetri et al. precedent: 0.075 % device-to-device).
   *Feasible:* trivial code change; needs item 1.

3. **Fair optimized-kernel baselines, stated per core.** RP2040's TFLM already builds CMSIS-NN kernels (on M0+, no DSP, so near-scalar); ESP32-S3's esp-tflite-micro will pull ESP-NN assembly. mcugrad's scalar C will likely lose on the S3; a reviewer wants both the "interpreter overhead" and the "kernel quality" axes separated.
   *Do:* on RP2040 add a TFLM build with reference kernels (pico-tflmicro's CMSIS variants are selected per-file in `firmware/tflm/rp2040/CMakeLists.txt`; add a `-DMCUGRAD_TFLM_REFERENCE_KERNELS=ON` that swaps them); on ESP32-S3 build TFLM with ESP-NN on and off (`ESP_NN` CMake flag / `CONFIG_NN_OPTIMIZED`). Report a 2×2: {mcugrad, TFLM} × {reference, optimized}. Say explicitly in §Setup that mcugrad emits portable scalar C with no SIMD.
   *Feasible:* yes, build-system work only; needs item 1 for numbers.

4. **Multiple seeds with spread for every accuracy number.** Every accuracy cell is single-seed; the quant granularity ablation is inside the noise and the paper admits it.
   *Do:* `bench/train.py --seed {1,2}`; MNIST is 5 epochs (minutes); CIFAR is ~42 h/seed in the pure-Python loop (`train_curves.csv` wall_s 152,122 s), so run 2 extra seeds as background processes (~4 days). Then `bench_quant.py` per seed; report mean ± std (n=3) in `tab:quant` and the per-layer figure with error bars. Add a `seed` column to `quant.csv`.
   *Feasible:* yes but slow for CIFAR; start it first. Alternative if time-bound: keep single seed for CIFAR but report McNemar/binomial CI on the 10 k images (item 6) so "one image" claims have a p-value.

5. **MLPerf Tiny workloads (at least two of four).** Two hand-picked nets is the weakest point after missing device data.
   *Do (cheapest first):*
   - **IC ResNet-8 on CIFAR-10**: needs conv3×3 (stride 2), 1×1 shortcut conv, residual `add`, avgpool, FC. `quantize.py` handles `add` (line 133) and `emit.py` emits `add` (line 182); dataset loader exists. Add `resnet8()` to `mcugrad/models.py`, train (~same cost as cifar_mobilenet), quantize, emit, export. Closed-division threshold 85 % top-1 is a real target to report against.
   - **KWS DS-CNN on Speech Commands**: conv + depthwise conv + avgpool + FC, all supported; needs a Speech Commands loader and an MFCC front end under `mcugrad/data/` (numpy allowed there) and a fixed-point MFCC or precomputed features on device (MLPerf reference precomputes on host for latency scoring, so precomputed is acceptable if stated).
   - **AD autoencoder on ToyADMOS**: FC-only, trivially supported; needs loader + AUC metric.
   - **VWW MobileNet-v1-0.25 @96×96**: ops supported, but training on the VWW COCO subset in the pure-Python loop is weeks; skip or use a reduced schedule and say so.
   - Alternative for closed-division parity without training: parse the MLPerf reference `.tflite` (the repo already writes flatbuffers by hand; reading is symmetric) into an int8 IR and run it through sim → C → TFLM. That would let you claim bit-exactness against the actual reference models. Moderate work in `bench/tflite_export/`.
   *Feasible:* ResNet-8 and AD now; KWS with a loader; VWW not realistically.

6. **Full-test-set accuracy and statistical claims.** CIFAR int8 accuracy is on 1,000 images; "loses one image" statements have no CI.
   *Do:* drive the host-built `libmodel.dylib` (bit-exact with the sim, ~0.8 ms/img) over all 10 k CIFAR images via ctypes for int8; fp32 reference already exists per checkpoint. Report 95 % Clopper–Pearson CIs and a McNemar test fp32-vs-int8 in `make_tables.py` (stdlib `math` only).
   *Feasible:* hours.

7. **Memory table in the community's units.** Flash column must not contain the test set.
   *Do:* `make_tables.py`: primary columns = weights bytes (mcugrad `static const` arrays / `.tflite` bytes), code `.text`, arena (activations), TFLM persistent, static RAM, stack HWM; add one "embedded test set" row or drop it. Mirror MicroNets' "model flash vs binary" split. Add the TFLM `RecordingMicroAllocator` persistent/non-persistent split if a board build with `-DTF_LITE_STRIP_ERROR_STRINGS` off is cheap.
   *Feasible:* trivial; data already in `results/sizes/`.

8. **Ablations that can actually run, with latency.** Planner on/off latency rows and a fusion-off binary are promised but cannot be produced (quantizer only accepts fused nodes).
   *Do:* add `--plan no_planner` to `bench_codegen.py` (planner strategy string already threads through `emit(plan_strategy=...)`) and build/flash it; either implement unfused `conv2d`/`bias_add`/`relu` int8 lowering in `quantize.py`+`emit.py` (a day) or delete the fusion-latency claim and keep fusion as an arena-only ablation with that stated in the table caption.
   *Feasible:* planner-off yes; fusion-off moderate.

9. **Close the TFLM 1-LSB discrepancy and make bit-exactness a headline.** The per-node diagnosis (`results/notes/tflm_mismatch.md`) blames float64-vs-float32 scale rounding in the requant multiplier; fixing it turns "bit-identical to TFLM on MNIST" into "bit-identical on every model" and is the paper's most distinctive verification claim (no prior AOT compiler paper reports this).
   *Do:* round calibration scales to f32 before `quantize_multiplier` (`quant/quantize.py`, `_f32` helper exists at line 26), regenerate, rerun `firmware/tflm/build_host.sh` with `-DTFLM_DUMP_ARGMAX`, update `host_bitexact.csv` with a `vs_tflm_logits_mismatch` column, then confirm on-device logits agree too (dump N argmax lines over UART).
   *Feasible:* hours.

10. **Energy per inference and a reproducibility artifact.** MLPerf calls energy "encouraged"; MLSys reviewers expect µJ/inference on at least one board. The artifact is nearly free.
    *Do:* add a GPIO toggle around `model_run` in `firmware/*/main.c` and measure the core rail with a Nordic PPK2 / Joulescope JS110 / ST LPM01A (state instrument, sample rate, what rail); report µJ/inference median over the same 5 runs. For the artifact: `Dockerfile` (or Nix) pinning Python 3.12, Arm GNU 15.3, xtensa 16.1, pico-sdk 2.1.1, tflite-micro 9f638f1, pico-tflmicro dfea53b; one `make results` that regenerates every CSV/table from committed logs; commit `results/logs/device/*.log`; apply for ACM Artifacts Available/Functional/Reproduced.
    *Feasible:* energy needs ~$100 of instrument and a rail you can break (Pico: cut VSYS or measure at USB with a JS110); artifact is a day.

Text-only fixes that also count (all from REVIEW.md, none repeated here): drop "or beating"; caption every table with n, seeds, and boots; list compiler versions and flags for both runtimes in one table.

---

## 4. Precedent for "from-scratch / dependency-free" ML systems and how they justified it

- **Flashlight (Kahn et al., ICML 2022, arXiv:2201.12465).** Peer-reviewed justification: "As the computational requirements for machine learning systems and the size and complexity of machine learning frameworks increases, essential framework innovation has become challenging"; large frameworks "pay comparatively little attention to systems researchers who can push frameworks forward"; a small codebase with "open, modular, customizable internals" is the remedy. Cite this for the intro's "reason about, or verify, the whole chain" sentence.
- **TinyEngine / MCUNet (Lin et al., NeurIPS 2020).** Justified writing their own code-generating runtime instead of TFLM by measured interpreter and memory overhead (1.5–3× latency, 2.7–4.8× peak memory); the precedent for "own the runtime to own the numbers".
- **DORY (Burrello et al., IEEE TC 2021).** Own end-to-end deployer emitting ANSI C from constraint-programmed tiling, released open source with its kernels, because vendor toolchains were closed and unverifiable.
- **microTVM AOT paper (Liu et al., CODAI 2022).** Motivates AOT-to-C on bare metal by removing the interpreter from the deployed artifact.
- **Edge Impulse EON (Hymel et al. 2022).** Industrial precedent: generate code that "directly calls the underlying kernels" to let the linker drop unused code.
- **micrograd (Karpathy, GitHub 2020), tinygrad (GitHub), llm.c (Karpathy, GitHub 2024), TinyMaix (Sipeed, GitHub).** Not papers; cite as `@misc` only to show the "≈1,000-line, dependency-free, single-file" tradition (llm.c: GPT-2 training in ~1,000 lines of C matching the PyTorch reference; TinyMaix: minimal C int8 inference for MCUs). Do not lean on them for a scientific claim.
- **Sudharsan et al. (WF-IoT 2021)** and **Saha et al. (IEEE Sensors J. 2022)** for the "commodity MCU, stock toolchain" framing.
- Framing that works for this paper: *verifiability*, not minimalism for its own sake. The stdlib-only constraint is what makes the finite-difference → IR → bit-exact int8 simulator → C → TFLM chain checkable end to end; say that, cite Flashlight for the framework-complexity argument and TinyEngine/DORY for owning the runtime.

---

## 5. Verified BibTeX (refs.bib style)

Entries marked `note = {UNVERIFIED: ...}` have one field that could not be confirmed; everything else was checked.

```bibtex
@article{banbury2021mlperftiny,
  title   = {{MLPerf Tiny} Benchmark},
  author  = {Banbury, Colby and Janapa Reddi, Vijay and Torelli, Peter and Holleman, Jeremy and Jeffries, Nat and Kiraly, Csaba and Montino, Pietro and Kanter, David and Ahmed, Sebastian and Pau, Danilo and Thakker, Urmish and Torrini, Antonio and Warden, Peter and Cordaro, Jay and Di Guglielmo, Giuseppe and Duarte, Javier and Gibellini, Stephen and Parekh, Videet and Tran, Honson and Tran, Nhan and Wenxu, Niu and Xuesong, Xu},
  journal = {arXiv preprint arXiv:2106.07597},
  year    = {2021},
  note    = {Presented at the NeurIPS 2021 Datasets and Benchmarks Track}
}
@misc{mlperftinyrules,
  author       = {{MLCommons}},
  title        = {{MLPerf Tiny} Inference Rules and Benchmark Repository},
  howpublished = {\url{https://github.com/mlcommons/tiny}},
  year         = {2021},
  note         = {Accessed 2026-09}
}
@inproceedings{vankempen2022mlonmcu,
  title     = {{MLonMCU}: {TinyML} Benchmarking with Fast Retargeting},
  author    = {van Kempen, Philipp and Stahl, Rafael and Mueller-Gritschneder, Daniel and Schlichtmann, Ulf},
  booktitle = {Workshop on Compilers, Deployment, and Tooling for Edge AI (CODAI), Embedded Systems Week},
  year      = {2022},
  note      = {arXiv:2306.08951}
}
@inproceedings{liu2022microtvmaot,
  title     = {Deploying Machine Learning Models to Ahead-of-Time Runtime on Edge Using {MicroTVM}},
  author    = {Liu, Chen and Jobst, Matthias and Guo, Liyuan and Shi, Xinyue and Partzsch, Johannes and Mayr, Christian},
  booktitle = {Workshop on Compilers, Deployment, and Tooling for Edge AI (CODAI), Embedded Systems Week},
  year      = {2022},
  note      = {arXiv:2304.04842}
}
@article{hasanpour2025edgemark,
  title   = {{EdgeMark}: An Automation and Benchmarking System for Embedded Artificial Intelligence Tools},
  author  = {Hasanpour, Mohammad Amin and Kirkegaard, Mikkel and Fafoutis, Xenofon},
  journal = {Journal of Systems Architecture},
  year    = {2025},
  note    = {arXiv:2502.01700. UNVERIFIED: volume and article number}
}
@inproceedings{bartoli2025benchmarking,
  title     = {Benchmarking Energy and Latency in {TinyML}: A Novel Method for Resource-Constrained {AI}},
  author    = {Bartoli, Pietro and Veronesi, Christian and Giudici, Andrea and Siorpaes, David and Trojaniello, Diana and Zappa, Franco},
  booktitle = {International Joint Conference on Neural Networks (IJCNN)},
  year      = {2025},
  doi       = {10.1109/IJCNN64981.2025.11228997},
  note      = {arXiv:2505.15622}
}
@inproceedings{sudharsan2021tinymlbenchmark,
  title     = {{TinyML} Benchmark: Executing Fully Connected Neural Networks on Commodity Microcontrollers},
  author    = {Sudharsan, Bharath and Salerno, Simone and Nguyen, Duc-Duy and Yahya, Muhammad and Wahid, Abdul and Yadav, Piyush and Breslin, John G. and Ali, Muhammad Intizar},
  booktitle = {IEEE 7th World Forum on Internet of Things (WF-IoT)},
  year      = {2021},
  doi       = {10.1109/WF-IoT51360.2021.9595024}
}
@article{saha2022mlmcu,
  title   = {Machine Learning for Microcontroller-Class Hardware: A Review},
  author  = {Saha, Swapnil Sayan and Sandha, Sandeep Singh and Srivastava, Mani},
  journal = {IEEE Sensors Journal},
  volume  = {22},
  number  = {22},
  pages   = {21362--21390},
  year    = {2022}
}
@inproceedings{hoefler2015scientific,
  title     = {Scientific Benchmarking of Parallel Computing Systems: Twelve Ways to Tell the Masses when Reporting Performance Results},
  author    = {Hoefler, Torsten and Belli, Roberto},
  booktitle = {Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC '15)},
  year      = {2015},
  doi       = {10.1145/2807591.2807644}
}
@article{burrello2021dory,
  title   = {{DORY}: Automatic End-to-End Deployment of Real-World {DNNs} on Low-Cost {IoT} {MCUs}},
  author  = {Burrello, Alessio and Garofalo, Angelo and Bruschi, Nazareno and Tagliavini, Giuseppe and Rossi, Davide and Conti, Francesco},
  journal = {IEEE Transactions on Computers},
  volume  = {70},
  number  = {8},
  pages   = {1253--1268},
  year    = {2021},
  doi     = {10.1109/TC.2021.3066883},
  note    = {UNVERIFIED: issue number (one source says vol. 70 no. 5)}
}
@article{hymel2022edgeimpulse,
  title   = {Edge Impulse: An {MLOps} Platform for Tiny Machine Learning},
  author  = {Hymel, Shawn and Banbury, Colby and Situnayake, Daniel and Elium, Alex and Ward, Carl and Kelcey, Mat and Baaijens, Mathijs and Majchrzycki, Mateusz and Plunkett, Jenny and Tischler, David and Grande, Alessandro and Moreau, Louis and Maslov, Dmitry and Beavis, Artie and Jongboom, Jan and Janapa Reddi, Vijay},
  journal = {arXiv preprint arXiv:2212.03332},
  year    = {2022}
}
@inproceedings{kahn2022flashlight,
  title     = {Flashlight: Enabling Innovation in Tools for Machine Learning},
  author    = {Kahn, Jacob and Pratap, Vineel and Likhomanenko, Tatiana and Xu, Qiantong and Hannun, Awni and Cai, Jeff and Tomasello, Paden and Lee, Ann and Grave, Edouard and Avidov, Gilad and Steiner, Benoit and Liptchinsky, Vitaliy and Synnaeve, Gabriel and Collobert, Ronan},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning (ICML), PMLR 162},
  year      = {2022},
  note      = {arXiv:2201.12465. UNVERIFIED: page range}
}
@article{liberis2019reordering,
  title   = {Neural Networks on Microcontrollers: Saving Memory at Inference via Operator Reordering},
  author  = {Liberis, Edgar and Lane, Nicholas D.},
  journal = {arXiv preprint arXiv:1910.05110},
  year    = {2019}
}
@inproceedings{zheng2024vmcu,
  title     = {{vMCU}: Coordinated Memory Management and Kernel Optimization for {DNN} Inference on {MCUs}},
  author    = {Zheng, Size and Chen, Renze and Li, Meng and Ye, Zihao and Ceze, Luis and Liang, Yun},
  booktitle = {Proceedings of Machine Learning and Systems (MLSys)},
  volume    = {6},
  year      = {2024},
  note      = {arXiv:2406.06542}
}
@inproceedings{huang2025msfcnn,
  title     = {{msf-CNN}: Patch-based Multi-Stage Fusion with Convolutional Neural Networks for {TinyML}},
  author    = {Huang, Zhaolan and Baccelli, Emmanuel},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  year      = {2025},
  note      = {arXiv:2505.11483}
}
@article{chhetri2026rp2040,
  title   = {Benchmarking {NIST}-Standardised {ML-KEM} and {ML-DSA} on {ARM} {Cortex-M0+}: Latency, Rejection-Sampling Variance, and Memory on the {RP2040}},
  author  = {Chhetri, Rojin and Dhakal, Sijan and Gautam, Asmita},
  journal = {arXiv preprint arXiv:2603.19340},
  year    = {2026}
}
@misc{espnn,
  author       = {{Espressif Systems}},
  title        = {{ESP-NN}: Optimised Neural Network Functions for {Espressif} Chipsets},
  howpublished = {\url{https://github.com/espressif/esp-nn}},
  year         = {2022},
  note         = {Accessed 2026-09}
}
@misc{karpathy2020micrograd,
  author       = {Karpathy, Andrej},
  title        = {micrograd: A Tiny Scalar-Valued Autograd Engine},
  howpublished = {\url{https://github.com/karpathy/micrograd}},
  year         = {2020},
  note         = {Accessed 2026-09}
}
@misc{karpathy2024llmc,
  author       = {Karpathy, Andrej},
  title        = {llm.c: {LLM} Training in Simple, Raw {C/CUDA}},
  howpublished = {\url{https://github.com/karpathy/llm.c}},
  year         = {2024},
  note         = {Accessed 2026-09}
}
@misc{tinygrad,
  author       = {{tinygrad contributors}},
  title        = {tinygrad},
  howpublished = {\url{https://github.com/tinygrad/tinygrad}},
  year         = {2020},
  note         = {Accessed 2026-09}
}
@misc{tinymaix,
  author       = {{Sipeed}},
  title        = {{TinyMaix}: A Tiny Inference Library for Microcontrollers},
  howpublished = {\url{https://github.com/sipeed/TinyMaix}},
  year         = {2022},
  note         = {Accessed 2026-09}
}
```

Already in `refs.bib` and re-confirmed this pass: `david2021tflm` (MLSys 2021, vol. 3), `lin2020mcunet`
(NeurIPS 2020), `lin2021mcunetv2` (NeurIPS 2021, arXiv:2110.15352), `lin2022ondevice` (NeurIPS 2022,
arXiv:2206.15472), `banbury2021micronets` (MLSys 2021), `lai2018cmsisnn` (arXiv:1801.06601),
`pisarchyk2020efficient` (arXiv:2001.03288; listed on mlsys.org under MLSys 2020, workshop name not
confirmed).

Searched and **not** found / not used: a peer-reviewed CNN-latency paper specifically on Cortex-M0+
with a stated cycle protocol; MLPerf Tiny submissions on RP2040; a "Benchmarking TinyML" survey by
that exact title (the closest are Saha et al. 2022 and Bartoli et al. 2025). A 2026 MDPI Applied
Sciences paper on KWS on the Pico 2 (doi 10.3390/app16157844) exists but its metadata could not be
fetched, so it is omitted.
