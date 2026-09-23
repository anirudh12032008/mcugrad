# Length plan for paper/main.tex (2026-09-23)

Target: 6 pages excluding references (symposium rule), hard ceiling 8.
State after the safe pass below: 10 pages total, references start on p. 8 (~7.7 body
pages), 5,073 body words (was 5,800). Word cuts alone will not reach 6 pages: the seven
tables and five figures occupy ~3 columns-pages. The remaining lever is floats.

Word counts are per section, tables/figures excluded (`python3` regex count, +-5%).

## What was applied (safe: condensation only, no claim changed, no number touched)

| Section | Before | After | What |
|---|---|---|---|
| Abstract | ~300 | ~270 | tightened phrasing |
| Introduction | 458 | 450 | two sentences tightened |
| III-E Code generation | 166 | 183 | absorbed the one non-duplicate clause of the Toolchains paragraph (compile-alone flags, sole exported symbol) |
| IV Setup | 1,121 | 931 | Toolchains: dropped the compile-alone sentence (now in III-E). Harness/Measurement/Baseline: lab-notebook detail condensed; section classification list shortened to what `bench/collect_static.py` documents |
| V-A Training | 264 | 239 | wall-clock and seed-1 sentences tightened |
| V-B IR | 340 | 305 | dropped the node/const-count sentence (it is Table I) |
| V-C Quant | 300 | 276 | merged the "literature predicts the opposite" and "cannot see the effect" paragraphs |
| V-D Planner | 308 | 289 | dropped the first-fit ratio sentence (already in Related Work) |
| V-F Device | 673 | 626 | three restatements tightened; PENDING paragraph to one sentence |
| VI Ablations | 172 | 156 | caveats merged |
| VII Limitations | 348 | 280 | removed restatements of Setup (kernel paths) and Results (no CIs, PENDING rows) |
| Total | ~5,800 | 5,073 | |

Also applied (layout, not length): every table/figure was declared in one block at the
top of Results and drifted 1-3 pages from its reference; each is now declared next to the
subsection that first cites it. `\QuantTestN` no longer appears twice in the Table
caption. refs.bib: nine entries were silently truncated because `% UNVERIFIED ...`
lines sat *inside* the entry (BibTeX has no `%` comment); ref [7] rendered empty and
DORY/TinyIREE lost their year. Comments moved above the entries; bibtex now reports 0
warnings.

## Judgment calls left for the author (in order of pages saved)

1. **Tables II+III (device_latency + device_memory) -> one table.** Both are 10 rows x
   board/runtime/model; Table II is 100% PENDING. One table with columns
   Board, Runtime, Model, Arena, Static RAM, Flash, Latency, Acc. Saves ~0.4 page.
   Needs `bench/make_tables.py` (off-limits for this pass).
2. **Drop Fig. 4 (latency) until a board is attached.** It currently renders an empty
   axis (all-zero PENDING data), which looks broken. Replace the `\figorpending{latency}`
   with nothing, or teach `make_figures.py` to skip an all-PENDING CSV. Saves ~0.3 page.
3. **Fig. 5 (memory) is illegible at column width** (12 overlapping x labels); either
   drop it (Table III carries the numbers) or make it a two-row figure. Saves ~0.3 page.
4. **Table I (ir_passes): drop the `fold_const` rows (identical to `traced` for all
   three models) and the whole `cifar_mobilenet_randinit` block** (its role, "exercises
   BN folding differently", is one sentence in V-B). 18 rows -> 8. Saves ~0.2 page and
   the table becomes readable without `\resizebox`.
5. **Tables IV+VI (quant + host_bitexact) -> one table** by adding a "C mismatches / n"
   column to quant_accuracy (the randinit row can go; it is not in quant). Saves ~0.15.
6. **Fig. 1 (train curves) -> repo.** V-A states every number it shows. Saves ~0.25.
7. **Table VII (ablations) -> fold into Table V/III.** Its only non-PENDING columns are
   arena and flash, both already in Table III; the planner-off numbers are in Table V.
   The Ablations section then becomes one paragraph in V-D. Saves ~0.3.
8. **Related Work (520 words) -> ~350.** Memory-planning and quantization paragraphs
   each survey the field beyond what the results need; keep one sentence per remedy.
   Saves ~0.2.
9. **Setup Measurement/Baseline (still ~500 words) -> results/MILESTONE_7.md.** What
   remains is the minimum to make the numbers reproducible; the section-classification
   detail and the partition-table note could go to the milestone file with a pointer.
   Saves ~0.15.
10. **Introduction contribution list** repeats Sec. III headings; five bullets -> three
    sentences. Saves ~0.1.

Items 1-7 together bring the float load from ~3 to ~1.3 pages; with 8-10 the body lands
at ~6 pages. Items 1, 4, 5, 7 change generated files, so they go through
`bench/make_tables.py`, not `paper/tables/`.

## Layout defects seen in build/main.pdf

- **Font.** IEEEtran selects `ptm` (Times); under XeTeX/tectonic there is no TU-encoded
  ptm and the log shows 40 "Font shape TU/ptm ... undefined" warnings, so the whole paper
  fell back to Computer Modern (visibly wider than Times: roughly +5-8% length).
  `\usepackage{newtxtext,newtxmath}` fixes it and is in the tectonic bundle index, but
  every fetch from the sandbox fails with a TLS certificate error, so it could not be
  tested here. main.tex now loads newtx inside `\IfFileExists` and emits
  `Class main Warning: newtxtext.sty not available` when it cannot; run
  `cd paper && tectonic -X compile --keep-logs --outdir build main.tex` once outside the
  sandbox to populate the cache, then confirm `grep -c "Font shape" build/main.log` is 0.
  (Offline, tectonic also prints 24 fetch-retry lines per build for the missing file;
  harmless.)
- **TODO Author / Affiliation / email** on p. 1.
- **Tables II, III, VII** are `\resizebox`'d to ~5 pt type; unreadable in print. Fewer
  columns (items 1, 7) or `\footnotesize` + `tabular*` instead of `\resizebox`.
- **Fig. 4** empty axis (see item 2); **Fig. 5** overlapping labels (item 3); **Fig. 3**
  x tick labels of the three models collide.
- Underfull `\hbox` lines in the Harness paragraph come from long `\texttt{}` paths that
  cannot hyphenate; `\path{}` from `url` or `\allowbreak` after `/` would fix them.
- `\IEEEoverridecommandlockouts` is loaded but nothing uses `\thanks`; harmless.
