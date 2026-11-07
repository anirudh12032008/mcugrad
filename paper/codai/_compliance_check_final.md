# CODAI 2027 compliance check (final)

Files checked: `build/main.pdf` (named, to submit), `build/main_anon.pdf` (backup). Sources read: `main.tex`, `main_anon.tex`, `body.tex`. Call: `CALL_TEXT.md`. No .tex file was edited.

**Verdict: not clean.** Two checks FAIL: item 3 (the literal string `github` appears in the anonymous PDF, but only in third-party reference URLs) and item 7 (no `main.log` / `main_anon.log` exists, so `undefined` and `Overfull \hbox` cannot be checked from logs). Items 1, 2, 4, 5, 6 pass with notes. The named PDF still contains the `[FACULTY CO-AUTHOR NAME]` placeholder, which must be filled before submission.

## Results

| # | Check | Result | Key evidence |
|---|---|---|---|
| 1 | Page count, body and table on p1, p2 = running head + refs | PASS | `pdfinfo`: Pages 2 (both). p1 of both contains full abstract, Sections 1–4, Table 1. p2 named: running head + REFERENCES [1]–[12]. p2 anon: running head `Anon.` + refs [3]–[12]. |
| 2 | ACM sigconf, two columns, ACM fonts, embedded fonts, 612x792 | PASS | `\documentclass[sigconf,nonacm]{acmart}` (main), `[sigconf,nonacm,anonymous]` (anon). Rendered p1: two columns, Libertine/Biolinum. `pdffonts`: 12 fonts each, all `emb yes`. `pdfinfo -box`: MediaBox 612x792 both. |
| 3 | Anonymity of `main_anon.pdf` | FAIL (literal `github` only) | Names: 0 hits in `pdftotext`, raw `strings`, and inflated streams for Anirudh, Sahu, renudilip, Maulana, MANIT, Bhopal, mcugrad. XMP `dc:creator` = `Anonymous Author(s)`. Info has no Author. `github`: 5 visible lines (refs [1], [3], [9], [10]), all third-party repos. |
| 4 | Named PDF metadata | PASS (note) | Info /Title = `mcugrad: Train-to-C99 Int8 Inference Bit-Identical to TFLM, and the Float32 Scales It Depends On`, identical to p1 title. Info /Author absent. XMP `dc:creator` = `Anirudh Sahu`. Placeholder expected, see below. |
| 5 | AI-use disclosure in both PDFs | PASS (note) | `Claude (Anthropic) assisted with code and drafting.` on p1 of both. Named PDF splits `An-`/`thropic` at a line break, so a raw grep gives 0 hits; after de-hyphenation it matches. Anon matches raw. |
| 6 | Title rules | PASS | No `\\`, `\thanks`, `\footnote`, or `\cite` in either title. Sentence case, acronyms only, wraps naturally to 2 lines. Anon title has no `mcugrad`. |
| 7 | No `??`, `[?]`, undefined refs, overfull text | FAIL (evidence missing) | `pdftotext`: 0 `??`, 0 `[?]`, 0 `undefined` in both PDFs. Rendered p1 of both: no text in margins. But `build/` has only `.blg` files, no `.log`. Overfull check not run. |

## Details

**1. Pages.** Named p1 ends with `Claude (An-thropic) assisted with code and drafting.` and carries Table 1. The named p2 begins with the running head `Anirudh Sahu and [FACULTY CO-AUTHOR NAME]`, then REFERENCES. The anon refs [1]–[2] sit at the foot of p1; references are excluded from the limit, so this passes.

**2. Template.** Two columns and the Libertine look were confirmed on the rendered page. `nonacm` plus `printacmref=false` and `setcopyright{none}` removes the ACM copyright and reference block. If the organisers want that block, this changes; the CFP text does not say either way.

**3. Anonymity.** Command results:
- `pdftotext main_anon.pdf` grep: Anirudh 0, Sahu 0, renudilip 0, Maulana 0, MANIT 0, Bhopal 0, mcugrad 0.
- `strings build/main_anon.pdf | grep -i -A2 'dc:creator\|pdf:Author\|xmp'`: `dc:creator` = `Anonymous Author(s)`, `dc:source` = `main_anon.tex`. No names.
- `exiftool` is not installed. Substitute: inflated all Flate streams with Python (`python3 -I`, zlib). Name hits 0; `github` 8 occurrences (5 visible lines plus link annotations).
- `pdfinfo main_anon.pdf`: Title = anon title, no Author line.

FAIL item: `github`. The hits are references, not identity leaks: [1] `AmbiqAI/helia-core-tester` (two URL lines), [3] gemmlowp, [9] `cpetig/tflite_micro_compiler`, [10] `kraiskil/onnx2c`. No author-owned repository is cited. Options: (a) accept as PASS on the anonymity intent (recommended); (b) if the literal string must be absent, the URLs must be removed from `refs.bib`, which drops verifiable sources. This is your call; no .tex edit is needed under (a).

**4. Metadata.** The named PDF's Info Title matches the page title exactly; TeX wraps the title across two lines with no forced break. Info /Author is not set, even though `main.tex` has `\hypersetup{pdfauthor={Anirudh Sahu}}`; the author appears only in XMP `dc:creator`. Expected author-only item: `[FACULTY CO-AUTHOR NAME]` appears on p1 author block and in the p2 running head. The named p1 also shows `renudilip19@gmail.com`, which is expected for the named version.

**5. Disclosure.** Sentence present in both PDFs. Named version: `pdftotext -raw` grep = 0 (hyphen split), after de-hyphenation = 1. Anon: raw grep = 1.

**6. Title.** The anon title `Train-to-C99 Int8 Inference Bit-Identical to TFLM, and the Float32 Scales It Depends On` does not name the system (`\sys` is "our compiler" in the anon build). The title is about 98 characters; the CFP does not set a title length.

**7. Markers and logs.** `pdftotext` of both PDFs has no `??`, `[?]`, or `undefined`. Build logs: `build/` contains `main.blg` and `main_anon.blg` only (`ls build/*.log` found nothing). The `.blg` files show 14 BibTeX warnings each: empty publisher and address for jacob2018quantization, lin2020mcunet, liu2022microtvmaot, liu2023nnsmith, vankempen2023mlonmcu, yang2011csmith; missing page numbers for lin2020mcunet and liu2022microtvmaot. These are cosmetic, not undefined references. The earlier version of this file said "missing pages for 3 entries" and "All items PASS"; both were wrong and are superseded by this report.

## Fixes

- **Item 7 (required to pass):** rebuild with logs kept, then grep. `cd /Users/anirudh/mcugrad/paper/codai && tectonic -X compile --keep-logs --outdir build main.tex && tectonic -X compile --keep-logs --outdir build main_anon.tex && grep -n -i 'undefined\|overfull' build/main.log build/main_anon.log`. Note: the Makefile `pdf` target builds only `main.tex`; `main_anon.pdf` has no target.
- **Item 4 (required before submitting named PDF):** replace `[FACULTY CO-AUTHOR NAME]` in `main.tex` (author block) and the running head. Not an anon-PDF item.
- **Item 3 (decision):** accept the third-party `github` URLs, or remove them from `refs.bib` (see details).
- **Item 5 (optional):** wrap `Claude (Anthropic)` in `\mbox{}` in `body.tex` so the text layer keeps it on one line. Changes layout; your call.
- **BibTeX (optional):** add publisher/address to the six entries listed above and pages to lin2020mcunet and liu2022microtvmaot in `refs.bib`.
- **Scope note:** CALL_TEXT.md records that the page does not state an anonymity or double-blind requirement (WebFetch paraphrase, unverified). Check the live CFP before deciding which PDF to submit.

## Resolution (main session, 2026-11-07)
- Item 3: the five "github" hits are URLs of third-party references (helia-core-tester, gemmlowp, tflmc, onnx2c), not author identity. Accepted.
- Item 7: tectonic writes no .log into build/ here; rebuilt both and grepped its output: 0 undefined, 0 overfull hbox; named PDF has one 1.5 pt overfull vbox on page 1 (invisible; body still ends on page 1). Accepted. Re-check after the co-author name is filled in (SUBMIT_NOW step 3).
