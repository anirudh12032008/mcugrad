# SUBMISSION_CHECKLIST.md: CODAI 2027 extended abstract

Venue: CODAI 2027, Workshop on Compilers, Deployment, and Tooling for AI, co-located with
HiPEAC 2027, SEC Glasgow, UK, 18 January 2027. Call: https://www.aicompilers.org/event/call-for-contributions
(saved as `CALL_TEXT.md`; the saved copy is a condensed fetch, so re-read the live page on
submission day).

## Deadline
- **Submission: Sunday 15 November 2026, Anywhere on Earth (AoE = UTC-12).**
  That is Monday 16 November 2026, 17:30 IST. Do not rely on the last hours.
- Notification: Monday 8 December 2026.
- Camera-ready: not stated on the call page.

## Venue rules, checked against the built PDFs on 2026-11-05

| Rule (from the call) | Named `build/main.pdf` | Anonymised `build/main_anon.pdf` |
|---|---|---|
| "Submissions are limited to 1 page (extended abstract format), excluding references." | [x] body and table end on page 1; page 2 is the references only (`pdftotext -f 2`) | [x] same |
| ACM proceedings template (https://www.acm.org/publications/proceedings-template, linked from the call) | [x] `acmart` v1.83 (2022-02-19, from tectonic's bundle), `sigconf`, `nonacm` | [x] same plus `anonymous` |
| acmart version | The ACM page ships a newer `acmart` (2.x). The sigconf layout is unchanged for a one-page abstract and the call names no version; if the organisers require the current class, download `acmart.cls` from CTAN next to `main.tex` and rebuild. | same |
| Extended abstract covering original work, work in progress or an industrial case study | [x] original work, in scope (code generation for MCUs, quantization, compiler optimisation) | [x] |
| Fonts embedded, US Letter | [x] `pdffonts`: all embedded; 612 x 792 pt | [x] |
| No undefined references or citations | [x] no "??" or "[?]" | [x] |
| Anonymity: not stated on the call | author block present | [x] no name, affiliation, e-mail, system name or own-repository URL in text or metadata (`strings` and `pdfinfo` sweep) |
| AI-use disclosure (ACM policy) | [x] "Claude (Anthropic) assisted with code and drafting." | [x] same, names no person |
| Every number traceable | [x] 55 macros, all traced in `CLAIMS_LEDGER.md`; no typed numerals except the five-pass protocol count and the structural counts (four legs, two models, two boards) | [x] |

## Open before you submit (also in GATE_STATUS.md)
- [ ] Send `EMAIL_TO_ORGANISERS.md` (from your own mail client) and record the answer here:
      anonymity: ________  archival: ________
- [ ] Decide which PDF to upload. If the organisers say double-blind, upload `build/main_anon.pdf`.
      If they say single-blind or do not answer by 13 November, upload `build/main.pdf`.
- [ ] Replace `[FACULTY CO-AUTHOR NAME]` in `main.tex` (one `\author{}` line); run `make pdf`;
      confirm `pdftotext -f 2 -l 2 build/main.pdf` starts with the running header and REFERENCES.
- [x] Title decided (2026-11-05): "Train-to-C99 Int8 Inference Bit-Identical to TFLM, and the
      Float32 Scales It Depends On" (named version prefixed "mcugrad:"). It leads with the
      registered, measured result rather than the reported CMSIS-NN comparison.
- [ ] Decide whether to add a repository URL to the named version (reviewers asked for an
      artifact). If yes, add one sentence to `body.tex` guarded so the anonymised build omits it.
- [ ] Re-read the live call page; if a rule has been added (template mandatory, font, anonymity),
      apply it and rebuild.
- [ ] Rebuild both PDFs one last time (`make pdf`; `tectonic -X compile --outdir build main_anon.tex`)
      and re-run the page check above.

## Submission steps
1. Open the Google Form linked from the call page (URL in `CALL_TEXT.md`).
2. Fill in title, authors and affiliation exactly as in the PDF you upload (for the anonymised
   PDF the form still needs the real names; that is normal).
3. Upload the chosen PDF. Keep a copy of the exact file uploaded as
   `build/submitted_<date>.pdf` and note the git commit of `body.tex` here: ________.
4. Save the confirmation e-mail or screenshot.
5. After notification (8 Dec 2026): if accepted and archival, update `NEXT_PAPER_NOTE.md` so the
   spring full paper cites this abstract and states what is new beyond it.

## Nothing is submitted, e-mailed or published from this repository. All of the above is done by the author.
