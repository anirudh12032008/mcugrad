# paper/

IEEE conference paper. `main.tex` contains no numeric literals: every table is
`\input` from `tables/*.tex`, and every scalar cited in prose is a macro from
`tables/numbers.tex` (e.g. `\QuantFpAcc`, `\ArenaMnistCnn`); both are regenerated from
`results/*.csv` by `bench/make_tables.py`. A macro whose CSV is missing is simply absent,
so the build fails loudly rather than printing a stale number.
Figures are `\includegraphics` from `../results/figures/` (`bench/make_figures.py`).

Build: `make` (runs `make_tables.py`, then `latexmk -pdf` if present, else `pdflatex`+`bibtex`).

## Requirements
- A TeX distribution with `IEEEtran.cls`, `booktabs`, `graphicx`, `url`, `amsmath`, `hyperref`.
  On TeX Live: `tlmgr install ieeetran booktabs` (usually already in `collection-latexextra`).
  If your distribution lacks it, download the official class from
  https://www.ctan.org/pkg/ieeetran and drop `IEEEtran.cls` next to `main.tex`
  (not vendored here; it is not a project file).
- No TeX on this machine as of the scaffold: `make` regenerates tables and prints a note
  instead of building the PDF.

## Missing data
A table for which the CSV does not exist yet renders a single `PENDING` row, so the paper
always compiles. A figure whose CSV is missing is skipped by `make_figures.py`; `main.tex`
uses `\IfFileExists` so a missing PDF figure prints a placeholder instead of failing.

## The `\todo{MEASURE}` convention
Every on-device or energy number that no committed capture supports prints as `\todo{MEASURE}`
(bold `[MEASURE]`), both in scalar macros (`\Dev*`, `\DevClaim*`, `\Energy*`) and in table cells
(`tables/device_latency.tex`, `device_memory.tex`). `bench/make_tables.py` emits the placeholder and
`tables/numbers.tex` supplies `\todo` itself (`\AtBeginDocument{\providecommand...}`), so neither
`main.tex` nor the journal paper may define it. Never type a replacement: run `make measure` on a
board, then `make -C paper tables pdf`, and the cells fill from `results/device.csv`.
`grep -c 'todo{MEASURE}' tables/*.tex` is the audit of what is still open, and prose that cites a
verdict does so through a macro (e.g. `\DevClaimOverall`) so it stays correct when the cells fill.
