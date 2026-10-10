# SPEC: mcugrad-finish — real device numbers for the mcugrad compiler and paper

Status: written 2026-10-10 by the orchestrator (Fable). Source of the claim tested by this run.
Companion documents: `docs/DESIGN.md` (architecture, budgets, test plan), `PLAN.md` (tasks),
`docs/PRIOR_ART.md` (what is already known), `docs/AUDIT.md` (M1 inventory), `HARDWARE_TODO.md`.

## 1. What the current paper draft claims against the incumbent runtime

`paper/main.tex` (abstract, Sec. "footprint", Sec. "emulation") claims, against TensorFlow Lite
for Microcontrollers (TFLM; now "LiteRT for Microcontrollers"), on the same int8 graphs:

| # | claim in the draft | evidence it rests on today |
|---|---|---|
| C1 | less model+runtime **flash** on RP2040 and ESP32-S3 than TFLM (optimized and reference kernels) and than onnx2c | linker-map split of cross-built ELFs (`results/sizes/`, `paper/tables/linkmap.tex`) — measured |
| C2 | less **static RAM** (.data+.bss) than TFLM with a right-sized arena and than onnx2c | `size -A` of the ELFs (`results/device.csv` static columns) — measured |
| C3 | **identical int8 output**: every logit equal to TFLM reference kernels on the embedded test images | host differential test (`results/host_bitexact.csv`, `results/notes/tflm_mismatch.md`) — measured on host, and under QEMU |
| C4 | 3.1–8.4× fewer **instructions** per inference than TFLM reference kernels | QEMU instruction counts (`results/emulated.csv`) — emulation, explicitly *not latency* |
| C5 | no on-device **latency**, **stack** or **accuracy** number at all; every such cell is PENDING | nothing — no board has ever been attached |

So the draft makes no latency claim. The gap this run closes is C5: the harness, the host script,
the baseline images and the macro plumbing so that one `make measure` per board turns C4 into a
measured latency comparison and fills every PENDING cell. Energy per inference is the user's part.

## 2. The ONE falsifiable statement

> **On an RP2040 (Cortex-M0+ at 125 MHz) and an ESP32-S3 (Xtensa LX7 at 240 MHz), running the same
> int8 MNIST-CNN and CIFAR-10 MobileNet graphs over the same flash-resident test images, built with
> the same compiler and optimisation level, mcugrad's generated C99 has (a) a lower median
> per-inference latency than TFLM with its portable reference kernels, (b) a lower peak RAM
> (static .data+.bss plus stack high-water) than TFLM with either reference or vendor-optimised
> kernels, and (c) less model+runtime flash than TFLM with either kernel set, while reporting the
> identical top-1 accuracy on the embedded test set.**

Metric definitions (all produced by `make measure`, never typed):

- **latency**: `us_median` in `results/device.csv` — the median over `BENCH_RUNS=5` passes of the
  per-pass median of per-image wall time from the board's hardware timer (RP2040: the 1 MHz 64-bit
  timer; ESP32-S3: `esp_timer`), warm-up image excluded. Protocol: `firmware/common/bench_main.c`.
- **peak RAM**: `static_ram_bytes + stack_bytes` (stack high-water from a painted stack / FreeRTOS
  high-water mark). TFLM's arena lives inside its `.bss` and is right-sized to the reported
  `arena_used_bytes` before the comparison (`results/MILESTONE_8.md`).
- **flash**: model + runtime bytes from the linker map (`paper/tables/linkmap.tex`), test set excluded.
- **accuracy**: `acc` printed by the firmware over the embedded test set (MNIST n=1000, CIFAR n=400).

Baseline: TFLM at the commit pinned in `firmware/tflm/` (pico-tflmicro `dfea53b` on RP2040,
`espressif/esp-tflite-micro ~1.3.0` on ESP32-S3), reference kernels (`TFLM_KERNELS=reference`) for
(a); both kernel sets for (b) and (c). onnx2c is reported as a second code-generator baseline and is
not part of the statement.

**Legs and verdicts.** The statement has four legs per (board, model) cell, each judged from
`results/device.csv` and `paper/tables/linkmap.tex` by `bench/make_tables.py` (`\DevClaim*`
macros): **L** latency, **R** peak RAM, **F** flash, **A** accuracy/output. Each leg is `holds`,
`refuted`, `inconclusive` (L only: the two runtimes' five run-medians overlap) or `\todo{MEASURE}`.
Leg A compares `correct` *and* the `out_hash` the firmware prints over every output byte of
every pass against the host build's hash, so "identical output" is checked on the device, not
only on the host. For TFLM with vendor-optimised kernels an output difference is a reported
finding, not a refutation (SPEC scopes A to reference kernels).

**What refutes it.** Any one of these, on either board, for either model:
- `us_median(mcugrad) >= us_median(tflm_ref)`;
- `static_ram_bytes + stack_bytes` of mcugrad >= that of `tflm` or `tflm_ref`;
- model+runtime flash of mcugrad >= that of `tflm` or `tflm_ref`;
- `acc(mcugrad) != acc(tflm_ref)` (any difference: the graphs are bit-identical by construction,
  so a mismatch is a bug in one runtime, not a quantisation effect).

**What is reported but not claimed.** TFLM with vendor-optimised kernels (CMSIS-NN on RP2040,
ESP-NN with LX7 SIMD on ESP32-S3) is measured on the same protocol and reported in the same table.
Prior work (`docs/PRIOR_ART.md`) makes it likely that the scalar C loses to ESP-NN on the ESP32-S3;
the paper will state that result plainly whichever way it falls. Energy per inference
(`results/energy.csv`) is reported if the user measures it; no energy claim is made.

## 3. Rules binding this run

1. No change to compiler behaviour (`mcugrad/`) unless a measurement exposes a bug; such a fix is a
   separate, documented commit with a test.
2. No number enters `results/` except through a script reading a log, a `.size` file or a map file.
   A cell that cannot be measured on this machine stays `PENDING DEVICE` in the CSV and
   `\todo{MEASURE}` in the paper, with the exact procedure in `HARDWARE_TODO.md`.
3. QEMU instruction counts are never presented as latency.
4. Like-for-like: both runtimes compile the same `firmware/generated/<model>/testset.c`, the same
   board hook files, the same optimisation level **and the same assertion setting** on each board
   (ESP32-S3: `-O3` and `NDEBUG` for every image, matching the RP2040 Release build and the
   TFLM component's own choice; see DECISIONS 2026-10-10 "ESP32-S3 flag asymmetry"), the same
   `BENCH_RUNS`, the same warm-up rule, the same timed region (flash input to logits: the TFLM
   image copies its input inside the timer), and TFLM's arena right-sized on the device
   (`make measure --tight-arena`, two passes) before its RAM is compared.
5. Harness freeze: the firmware contract is frozen at tag `fin-m2` (`docs/DESIGN.md` §2). Every
   device log's `.meta.json` records the git SHA; a log from another SHA is not evidence.
6. The measurement gate is validity only (BEGIN/DONE present, no ERROR/WARN, board/model/clock
   match the request, `runs` and `n` as built). Result checks (correct vs host, run spread,
   floor) are recorded in `meta.checks` and reported as footnotes, never used to discard a run.

## 4. Done when

`make test` passes from a clean clone; `make measure-selftest` runs the whole host path against a
fake board; `make reproduce` regenerates every table and figure from `results/`; the paper PDF
builds with every unmeasured number as `\todo{MEASURE}`; `HARDWARE_TODO.md` tells the user exactly
what to plug in and run; the abstract claims nothing the tables do not show.
