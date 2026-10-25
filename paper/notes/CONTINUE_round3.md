# Round-3 revision: state after the 2026-10-25 commit

Done in the round-3 commit: both papers rewritten against the measured device data; evidence audit
(results/notes/evidence_audit_2026-10-21.md); stale size files and linker maps regenerated; scale study
extended to all 12 trained checkpoints; fuzz re-run; paired fusion test; new generated macros; refs.bib
fixed and extended; figures regenerated. Full suite: 1259 passed, 1 pre-existing failure
(tests/test_measure.py::test_skip_build_is_refused_without_a_fresh_elf_unless_force_stale, untouched by this work).

Still open (none blocks submission):
- ESP32-S3 TFLM-reference latency was captured with IDF assertions on (stated in both papers). A recapture
  needs a board: fresh build trees, `make measure --tight-arena`. Decided not to recapture for now.
- Xtensa QEMU re-run under -O3/NDEBUG aborted twice (`no MCUGRAD_DONE`); papers keep the 2026-10-03
  provenance with its caveat. `python3 bench/run_emulated.py --isa xtensa --jobs 1` on an idle machine would settle it.
- Venue decision (paper/notes/venues.md, submission_checklist.md); affiliation reads "Independent researcher".
- paper/lbr and paper/poster still say latency is pending; rebuild them from the current macros before any use.
- Optional polish from paper/notes/review_round3_build_qa.md: the latency figure's "n/a" marker placement.
