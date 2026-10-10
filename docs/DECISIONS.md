# Decisions log (mcugrad-finish)

Format: date — decision. Options considered, choice, reason. Newest at the bottom.

## 2026-10-10 — Milestone tag names
Options: (a) reuse the brief's `m1..m6` (collide with the repo's existing `m1..m8` tags);
(b) continue `m10..m15`; (c) prefix: `fin-m1..fin-m6`.
Choice: (c). Reason: unambiguous next to the existing tags and in `CHANGELOG.md`; `PLAN.md` keeps
the brief's M1..M6 names in prose.

## 2026-10-10 — How pending paper cells render
Options: (a) keep the generated `PENDING` / `---`; (b) `\todo{MEASURE}` emitted by
`bench/make_tables.py` for every pending device/energy macro and table cell, with
`\providecommand{\todo}[1]{\textbf{[#1]}}` in `numbers.tex` so `main.tex` compiles with or without
its own definition.
Choice: (b). Reason: the brief requires `\todo{MEASURE}` placeholders; emitting them from the
generator keeps the "no hand-typed numbers" rule and makes `grep todo{MEASURE}` the audit.

## 2026-10-10 — Serial library for `make measure`
Options: (a) pyserial (installed: 3.5, also inside the ESP-IDF venv); (b) stdlib `termios` only;
(c) shell out to `screen`/`idf.py monitor`.
Choice: (a) behind a guarded import with a one-line install hint. Reason: already present,
handles DTR/RTS reset on the ESP32-S3; `bench/` is outside the stdlib-only core.

## 2026-10-10 — Scope of the falsifiable claim
Options: (a) latency claim against TFLM with vendor-optimised kernels; (b) against TFLM reference
kernels, with optimised reported but not claimed; (c) no latency claim.
Choice: (b). Reason: the paper's existing comparison (C4 in `docs/SPEC.md`) is against reference
kernels; prior work and the LX7 SIMD in ESP-NN make (a) likely false on the ESP32-S3; (c) would
leave the brief's question untested. The optimised result is reported either way.

## 2026-10-10 — No emulation numbers in latency cells
Choice: QEMU instruction counts (`results/emulated.csv`) stay in their own table; latency cells
remain `\todo{MEASURE}` until a board runs. Reason: brief rule 2 (never fabricate); QEMU has no
cache/flash-XIP timing model.

## 2026-10-10 — Energy per inference
Choice: schema (`results/energy.csv`, `results/schema.md`), macros and a procedure in
`HARDWARE_TODO.md`; no instrument is attached so no value is produced here. Reason: the brief
assigns the bench measurement to the user.

## 2026-10-10 — Orchestration
Choice: Fable orchestrates and writes SPEC/PLAN/DECISIONS; Sonnet for implementation, research,
audit, design, paper drafting; Haiku for mechanical docs; Opus for red-team and plan attack.
Worktree isolation per agent, <= 6 agents per wave (see memory: creation races above that), each
commits on its own branch and the orchestrator merges.

## 2026-10-10 — Stale static footprint numbers: rebuild rather than annotate
Finding (M1 audit follow-up): every `results/sizes/*.size` for `runtime=mcugrad` was captured on
2026-09-24 (commit 5285b78), but all five `firmware/generated/*/model.c` were regenerated on
2026-10-03 (5f51cf3, int8 kernel optimisation; 863 insertions). The ELFs left in the build dirs
are older still. The flash/static-RAM cells the paper quotes therefore describe a model.c that is
no longer in the repo. Options: (a) footnote the mismatch; (b) rebuild every image from the
current C and recapture `size -A`; (c) revert model.c to the measured version.
Choice: (b). `make m7-firmware` (RP2040, all five models) and `idf.py build` (ESP32-S3, all five)
re-run on this machine; `bench/collect_static.py` rewrites `device.csv`; the before/after diff is
committed as `results/notes/size_refresh_2026-10-10.md`. Reason: brief rule "every number must be
real, reproducible and logged"; the toolchains are present so there is no excuse to annotate.
TFLM and onnx2c images do not compile model.c and are unchanged (their `testset.c` is unchanged
since the capture: `git log -- firmware/generated/*/testset.c`).
