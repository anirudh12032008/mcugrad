# paper/

IEEE conference paper. `main.tex` contains no numeric literals: every number is
`\input` from `tables/*.tex`, which `bench/make_tables.py` regenerates from `results/*.csv`.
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
