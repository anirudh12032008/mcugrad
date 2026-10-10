# PLAN.md — mcugrad-finish (source of truth; resume from here)

Goal: real device numbers for the existing mcugrad compiler and paper. Claim: `docs/SPEC.md` §2.
Rules: brief operating rules (no approval gates, never fabricate, `docs/DECISIONS.md`,
`docs/BLOCKERS.md`, `HARDWARE_TODO.md`). Milestone tags `fin-m1..fin-m6` (DECISIONS 2026-10-10).
State on 2026-10-10: no board attached; firmware harness (`firmware/`), TFLM/onnx2c baseline images
and static footprint numbers already exist from repo milestones m7–m9. This run adds the host
measurement path, the audit, the macro plumbing and the paper revision.

## Steps (brief order)

- [x] **Step 0 Setup** — `docs/ENVIRONMENT.md` (haiku), `LICENSE` MIT, `CHANGELOG.md`, `make reproduce`,
      `PLAN.md`, `docs/DECISIONS.md`, `docs/BLOCKERS.md`, `HARDWARE_TODO.md` skeleton. CI already exists.
- [ ] **Step 1 Research** — `docs/PRIOR_ART.md` + `paper/refs.bib` DOI/URL audit (sonnet, web) running;
      `docs/SPEC.md` with ONE falsifiable claim (fable) ✅ written, amended after the plan attack.
- [x] **Step 2 Design** — `docs/DESIGN.md` (sonnet architect, 29a32bd); PLAN expanded; plan attacked by
      opus (17 findings, dispositions in DECISIONS 2026-10-10); DESIGN realignment running.
- [x] **Step 3 Walking skeleton** (`make measure-selftest`: 120 passed on master) — `make measure-selftest`: fake pty board → log → `collect_static`
      → `device.csv` → `make_tables` → `\todo{MEASURE}`-free macro for the fake row; runs in CI.
- [ ] **Step 4 Build** — M1..M6 below, red-team review (opus) after each, fixes as separate commits.
- [ ] **Step 5 Verify** — full `make test` (≈31 min), ruff, `make measure-selftest`, QEMU rerun
      (`make emu`) diffed against committed `results/emulated.csv`.
- [ ] **Step 6 Experiments** — nothing new can be measured without a board (BLOCKERS). Baseline
      tables regenerated; variance protocol (`BENCH_RUNS=5` run medians) documented; energy schema.
- [ ] **Step 7 Paper** — revise `paper/main.tex`: claim + abstract match tables, `\todo{MEASURE}`
      cells, limitations/threats, AI-assistance acknowledgment, PDF builds; paper reviewer (opus).
- [ ] **Step 8 Ship** — README quickstart/diagram/measured-vs-pending, `HARDWARE_TODO.md`
      complete (two-pass arena, marker wiring, energy procedure, console/USB topology, board
      variants, pico-tflmicro clone), `FINAL_REPORT.md`, `results/MILESTONE_FINISH.md` (one section per
      `fin-m*`), `results/notes/size_refresh_2026-10-10.md`, tag `v0.1.0`, push.

## Milestones (brief M1–M6)

| id | deliverable | owner / model | depends on | status |
|---|---|---|---|---|
| M1 | `docs/AUDIT.md`: every table cell and sentence lacking measured data | sonnet auditor | — | merged (2768e86); tag `fin-m1` once the size refresh lands |
| M2 | device harness firmware: hardware timer, arena+stack high-water, flash from map, fixed serial format | existed; verified in `docs/VERIFY_M2_M4.md` (RP2040 cycles PARTIAL, stack over-reported, arena not right-sized, ESP32-S3 -O3/assert asymmetry) | — | verified, findings → M2b |
| M2b | harness freeze: ESP32-S3 `-O3`+`NDEBUG` for every image, `bench_mark()` energy GPIO, `out_hash`, `stack_infer_bytes`, `clock_measured_khz`, TFLM input copy inside timer, pins (`dependencies.lock`, pico-tflmicro sha), `harness_version=2`; then rebuild all images, re-run `make emu`, tag `fin-m2` | opus firmware implementer | M2 | merged (c97ca91..0b5539f + red-team fixes); rebuild (`make sizes`) and `make emu` running; tag `fin-m2` after |
| M3 | `make measure`: build → flash → serial capture → `results/logs/device/*.log` + `.meta.json` → `device.csv` | sonnet implementer (`bench/measure.py`, tests first) | M2 | merged (51ba8c5..8eddfc2); M3b merged (66b7303..a39c849: `--tight-arena`, validity gate, `meta.checks`, provenance, red-team H1-H4/M1-M4); `--sizes-only`/`make sizes` (cb27f82); `make host-logs` v2 host evidence | 
| M4 | like-for-like TFLM baseline builds (reference + optimised kernels), same flags, both boards | existed; verified in `docs/VERIFY_M2_M4.md` + `bench/check_like_for_like.py` (F1 flags → M2b, F2 arena → M3b, F3 pins → M2b, F4 input copy → M2b) | M3 | verified, fixes scheduled |
| M4 | like-for-like TFLM baseline builds (reference + optimised kernels), same flags, both boards | exists (`firmware/tflm/`); verifier re-checks flags and that `measure.py` covers `tflm`, `tflm_ref`, `onnx2c` | M3 | to verify |
| M5 | generated LaTeX macros: `\Dev*`, `\DevLatRatio*`, `\DevPeakRam*`, `\Energy*`, `\todo{MEASURE}` | sonnet implementer (`bench/make_tables.py`, tests first) | — | merged (6234f26..93b351e) |
| M5b | verdict macros `\DevClaim<Board><Model><Leg>` (holds/refuted/inconclusive/`\todo{MEASURE}`), `Correct`, `RunSpreadPct`, flash leg from linkmap, no RP2040 `CyclesMedian`; `bench/energy.py` raw-export → `energy.csv` | sonnet implementers | M5, M2b keys | merged: energy pipeline (`bench/energy.py`, 12 tests), verdict macros (F holds ×4, 12 legs pending) |
| M6 | paper revised: claim/abstract match the numbers; pending cells `\todo{MEASURE}` | sonnet writer + opus reviewer | M1, M5 | writer running; Xtensa sentence re-checked after `make emu` |

## Parallel waves

- Wave 1 (now): ENVIRONMENT/LICENSE/CHANGELOG (haiku) ‖ PRIOR_ART+refs (sonnet) ‖ AUDIT (sonnet) ‖
  M3 measure.py (sonnet) ‖ M5 macros (sonnet) ‖ DESIGN.md (sonnet). Orchestrator: SPEC/PLAN/DECISIONS.
- Wave 2: plan attack (opus) ‖ M2/M4 verifier (sonnet, independent tests) ‖ red-team of M3+M5 diff (opus).
- Wave 3: paper writer (sonnet) ‖ README/FINAL_REPORT drafts (sonnet) ‖ full test suite (haiku runner).
- Wave 4: paper reviewer (opus) → fixes → tag `v0.1.0`, push.

## Findings so far
- Static footprint numbers for every mcugrad row were stale (sizes captured 2026-09-24, model.c
  regenerated 2026-10-03): rebuilt both boards on 2026-10-10 (DECISIONS). RP2040 .text moved
  −3.5 KB (CIFAR) / +0.6 KB (MNIST). Baseline `make test` on e9f6283: 1083 passed, 2 skipped, 43 min.

## Resume notes
Merge each agent's branch (`git branch --list 'worktree-agent-*'`) into master, run the agent's tests,
commit, push after each milestone tag. Update this file in the commit that completes a milestone.
