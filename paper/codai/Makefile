# make pdf -> build/main.pdf (CODAI 2027 one-page extended abstract, ACM template).
# Numbers come from ../tables/numbers.tex; regenerate them with `make -C .. tables`, not here.
.PHONY: pdf clean

pdf:
	@if command -v tectonic >/dev/null 2>&1; then \
		mkdir -p build && tectonic -X compile --keep-logs --outdir build main.tex && echo "wrote build/main.pdf"; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode main.tex; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode main.tex && bibtex main && \
		pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex; \
	else \
		echo "no tectonic/latexmk/pdflatex on PATH; PDF not built"; \
	fi

clean:
	rm -f build/main.pdf main.aux main.bbl main.blg main.log main.out main.fls main.fdb_latexmk main.pdf
