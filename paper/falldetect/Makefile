# make        -> regenerate tables/macros, then build build/main.pdf (tectonic, latexmk or pdflatex)
ROOT := $(abspath ../..)
PY   ?= python3

.PHONY: all tables pdf

all: tables pdf

tables:
	$(PY) $(ROOT)/bench/make_falldetect_tables.py

pdf:
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile --keep-logs --outdir build main.tex && echo "wrote build/main.pdf"; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode -outdir=build main.tex; \
	else \
		echo "no tectonic/latexmk on PATH; tables regenerated, PDF not built"; \
	fi
