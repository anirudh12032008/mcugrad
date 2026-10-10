# PLAN.md — mcugrad-finish (source of truth; resume from here)

Goal: real device numbers for the existing mcugrad compiler and paper. Claim: `docs/SPEC.md` §2.
Rules: brief operating rules (no approval gates, never fabricate, `docs/DECISIONS.md`,
`docs/BLOCKERS.md`, `HARDWARE_TODO.md`). Milestone tags `fin-m1..fin-m6` (DECISIONS 2026-10-10).
State on 2026-10-10: no board attached; firmware harness (`firmware/`), TFLM/onnx2c baseline images
and static footprint numbers already exist from repo milestones m7–m9. This run adds the host
measurement path, the audit, the macro plumbing and the paper revision.

## Steps (brief order)

- [ ] **Step 0 Setup** — `docs/ENVIRONMENT.md` (haiku), `LICENSE` MIT, `CHANGELOG.md`, `make reproduce`,
      `PLAN.md`, `docs/DECISIONS.md`, `docs/BLOCKERS.md`, `HARDWARE_TODO.md` skeleton. CI already exists.
- [ ] **Step 1 Research** — `docs/PRIOR_ART.md` + `paper/refs.bib` DOI/URL audit (sonnet, web);
      `docs/SPEC.md` with ONE falsifiable claim (fable) ✅ written.
- [ ] **Step 2 Design** — `docs/DESIGN.md` (sonnet architect); PLAN expanded; plan attacked by a
      second agent (opus) and fixed.
- [ ] **Step 3 Walking skeleton** — `make measure-selftest`: fake pty board → log → `collect_static`
      → `device.csv` → `make_tables` → `\todo{MEASURE}`-free macro for the fake row; runs in CI.
- [ ] **Step 4 Build** — M1..M6 below, red-team review (opus) after each, fixes as separate commits.
- [ ] **Step 5 Verify** — full `make test` (≈31 min), ruff, `make measure-selftest`, QEMU rerun
      (`make emu`) diffed against committed `results/emulated.csv`.
- [ ] **Step 6 Experiments** — nothing new can be measured without a board (BLOCKERS). Baseline
      tables regenerated; variance protocol (`BENCH_RUNS=5` run medians) documented; energy schema.
- [ ] **Step 7 Paper** — revise `paper/main.tex`: claim + abstract match tables, `\todo{MEASURE}`
      cells, limitations/threats, AI-assistance acknowledgment, PDF builds; paper reviewer (opus).
- [ ] **Step 8 Ship** — README quickstart/diagram/measured-vs-pending, `HARDWARE_TODO.md`
      complete, `FINAL_REPORT.md`, tag `v0.1.0`, push.

## Milestones (brief M1–M6)

| id | deliverable | owner / model | depends on | status |
|---|---|---|---|---|
| M1 | `docs/AUDIT.md`: every table cell and sentence lacking measured data | sonnet auditor | — | running |
| M2 | device harness firmware: hardware timer, arena+stack high-water, flash from map, fixed serial format | exists (`firmware/common/bench_main.c`, board `main.c`, `linkmap.tex`); verifier confirms each requirement with a file:line | — | to verify |
| M3 | `make measure`: build → flash → serial capture → `results/logs/device/*.log` + `.meta.json` → `device.csv` | sonnet implementer (`bench/measure.py`, tests first) | M2 | running |
| M4 | like-for-like TFLM baseline builds (reference + optimised kernels), same flags, both boards | exists (`firmware/tflm/`); verifier re-checks flags and that `measure.py` covers `tflm`, `tflm_ref`, `onnx2c` | M3 | to verify |
| M5 | generated LaTeX macros: `\Dev*`, `\DevLatRatio*`, `\DevPeakRam*`, `\Energy*`, `\todo{MEASURE}` | sonnet implementer (`bench/make_tables.py`, tests first) | — | running |
| M6 | paper revised: claim/abstract match the numbers; pending cells `\todo{MEASURE}` | sonnet writer + opus reviewer | M1, M5 | pending |

## Parallel waves

- Wave 1 (now): ENVIRONMENT/LICENSE/CHANGELOG (haiku) ‖ PRIOR_ART+refs (sonnet) ‖ AUDIT (sonnet) ‖
  M3 measure.py (sonnet) ‖ M5 macros (sonnet) ‖ DESIGN.md (sonnet). Orchestrator: SPEC/PLAN/DECISIONS.
- Wave 2: plan attack (opus) ‖ M2/M4 verifier (sonnet, independent tests) ‖ red-team of M3+M5 diff (opus).
- Wave 3: paper writer (sonnet) ‖ README/FINAL_REPORT drafts (sonnet) ‖ full test suite (haiku runner).
- Wave 4: paper reviewer (opus) → fixes → tag `v0.1.0`, push.

## Resume notes
Merge each agent's branch (`git branch --list 'worktree-agent-*'`) into master, run the agent's tests,
commit, push after each milestone tag. Update this file in the commit that completes a milestone.
