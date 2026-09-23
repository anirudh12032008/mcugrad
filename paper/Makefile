# make        -> regenerate tables, then build main.pdf if latexmk/pdflatex exist
# make tables -> only regenerate paper/tables/*.tex
ROOT := $(abspath ..)
PY   ?= python3

.PHONY: all tables figures pdf md clean

all: tables pdf

tables:
	$(PY) $(ROOT)/bench/make_tables.py

md: tables
	$(PY) $(ROOT)/bench/tex2md.py

figures:
	$(PY) $(ROOT)/bench/make_figures.py

pdf:
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile --keep-logs --outdir build main.tex && echo "wrote build/main.pdf"; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode main.tex; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode main.tex && bibtex main && \
		pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex; \
	else \
		echo "no latexmk/pdflatex on PATH; tables regenerated, PDF not built"; \
	fi

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.fls main.fdb_latexmk main.pdf
