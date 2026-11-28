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

## 2026-10-10 — Plan attack outcomes (Opus review of SPEC/PLAN/DESIGN)
Seventeen findings; the dispositions:
1. **ESP32-S3 flag asymmetry** (TFLM component `-O3`, no `NDEBUG`; mcugrad/onnx2c `-O2`, IDF
   assertions on). Options: (a) footnote; (b) force TFLM to `-O2`; (c) raise mcugrad and onnx2c to
   `-O3` and disable IDF assertions for every ESP image. Choice: (c). Reason: RP2040 is `-O3
   -DNDEBUG` for every image already, and TFLM chose `-O3` for itself; matching the baseline's own
   level is the conservative direction. (Precisely: the esp-tflite-micro component forces `-O3`
   on the TFLM kernels; esp-nn's own CMake builds its SIMD sources at `-O2`, which we leave alone,
   and the TFLM image's harness/testset TUs get `-O3` from its main component too, M2b red-team M2.)
   Consequence: every ESP32-S3 image is rebuilt, the Xtensa
   QEMU counts (`make emu --isa xtensa`) are re-run, `\EmuRatioMax` moves and the paper's "not yet
   explained" Xtensa sentence is replaced. The DCHECKs inside TFLM's `Offset()` are the likely cause.
2. **TFLM arena right-sizing on device**: `make measure --tight-arena` does two passes for `tflm`
   and `tflm_ref` (capture, read `arena_bytes`, rebuild with the 16-byte-aligned value, recapture);
   only the second log and size file are evidence and they land on the normal `tflm` paths.
3. **Validity-only gate** (SPEC §3.6). Result checks go to `meta.checks`; nothing is discarded.
4. **Harness freeze M2b** before any capture: items 1, 5, 7, 8, 9, 13 below land together, then
   tag `fin-m2`; `emulated.csv` is regenerated, not diffed.
5. **Energy marker**: `bench_mark(int)` hook (RP2040 GP15, ESP32-S3 GPIO4; no-op on host/QEMU),
   high just before the timer start and low just after the stop on timed passes only. Energy is
   integrated over marker-high windows; `bench/energy.py` turns the instrument's raw export into
   `results/energy.csv` (no typed numbers). Procedure: `docs/ENERGY_PROCEDURE.md`, `HARDWARE_TODO.md`.
6. SPEC is authoritative; `inconclusive` added; DESIGN realigned; `\DevClaim*`, `Correct`,
   `RunSpreadPct` macros scheduled (M5b).
7. **Output hash on device**: FNV-1a over every output byte of every pass (outside the timer),
   printed as `out_hash`, same in `host_main.c`; leg A compares them.
8. **Stack**: repaint before the warm-up, read `stack_infer_bytes` right after the loop before any
   print; the old whole-boot key stays for R.
9. RP2040 `cycles` are derived from the microsecond timer (M0+ has no DWT): the macro is dropped
   for RP2040 and `clock_measured_khz` (`frequency_count_khz`) is printed and checked.
10. Paper: "host-measured arena", C3 worded "host and QEMU", journal paper added to M6 scope.
11. CI: selftest + pyserial (landed with M3); job timeout raised.
12. Paper ownership: the peer session that owned `paper/**` has been offline since 2026-10-03
    and the brief assigns M6 to this run; proceeding. `make_tables.py` stays append-only.
13. Timed region: TFLM's input copy moves inside the timer so both runtimes time flash input to
    logits (< 1 % effect, stated in the paper).
14. Pins: `dependencies.lock` committed; pico-tflmicro FetchContent pinned to `dfea53b`;
    `PICO_TFLMICRO_PATH` defaults to `$HOME/pico-tflmicro`.
15. Deliverables added to Step 8: `FINAL_REPORT.md`, one `results/MILESTONE_FINISH.md` with a
    section per `fin-m*` tag (instead of six files), tag `m9` at e9f6283 (the state M9 ended in).
16. Static RAM includes harness buffers (`s_cycles`/`s_us`, 8 KB for MNIST): the paper reports
    RAM next to the linker-map platform group, not as a bare ratio.
17. Environment: USB CDC + UART stdio both on, FreeRTOS tick on; recorded in meta, listed as a
    threat to validity, fixed topology in `HARDWARE_TODO.md`.

## 2026-11-07 (CODAI finish session)
- .DS_Store, brag-output*/, rebuild-logs-tmp/ (regenerable idf.py build logs), paper/lbr/main.pdf (stray build copy) gitignored, not committed: OS noise, personal media, or regenerable.
- G4/G5 prepared as scripts only (user's instruction): bench/fullpaper_resnet8_tflm.sh and bench/fullpaper_esp32s3_recapture.sh; `--resnet` added to bench_codegen.py and export_tflite.py (opt-in, existing rows untouched). Not run.
- G8 closed for the abstract: body.tex never says "first bit-exact"; nanoglia distinction deferred to the full paper.


## 2026-11-28 — GPU backend design (docs/gpu-backend.md, approved: "do everything yourself" = all recommended options)
- D1 verification: one kernel source, two targets. `kernels.cuh` compiles with nvcc (GPU) and as host C++ through a loop shim, so the 1,000-model fuzz and int8 bit-exactness run without a GPU; Colab re-runs them on hardware. Rejected: GPU-only testing; emulating shared memory on the host.
- D2 PyTorch: allowed only in `bench/gpu/torch_baseline.py`, never in `mcugrad/` or `tests/` (same isolation as TFLM in `firmware/tflm/`). CLAUDE.md updated.
- D3 emitted CUDA is C++, so the C99 rule is scoped to the MCU output; the CUDA output must build with `nvcc -Werror all-warnings` and allocate nothing on the inference path. CLAUDE.md updated.
- D4 reuse the existing `fuse`, `fold_const` and `planner/`; gpu-m4 adds the GPU-side fused epilogues, device arena planning and their tests (tests/test_cuda_{fusion,fold_const,planner}.py).
- D5 names: tags `gpu-m1`..`gpu-m7`, reports `results/GPU_MILESTONE_N.md` (m1..m9 and MILESTONE_1..9 are taken).
- D6 `docs/decisions.md` is this file on case-insensitive APFS; the per-kernel explanations are the section "GPU backend kernels" below.
- D7 CPU baseline = the int8 C backend (`codegen.emit`, `cc -O2`, single thread), re-emitted per batch, run on the Colab host CPU (and on this Mac); fp32 GPU vs int8 CPU rows are labelled cross-precision.

## 2026-11-28 — GPU backend: fp32 optimisations are not bit-identical
Measured on the host shim: the channel-blocked fp32 conv (`cblock`) differs from the baseline by
~1e-6 on mnist_cnn, because the compiler may contract a different set of multiply-adds into FMA in
the 4-accumulator loop. The claim was corrected to "within the fixed fp32 bound"; int8 variants
(cblock, dp4a) are exact integer arithmetic and are byte-identical (tests/test_cuda_opts.py).
