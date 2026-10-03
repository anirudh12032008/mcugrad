# Submission checklist (checked 2026-10-04)

V = read on the venue's own page this session. SNIP = venue's own page seen only as a search-engine
snippet (page itself timed out from this machine). UNVERIFIED = not found; check by hand.

## Verified venue facts

| Venue | Fact | Status | Source |
|---|---|---|---|
| DATE 2027 LBR | Deadline Sun 29 Nov 2026 AoE; notification Wed 13 Jan 2027 | SNIP | https://date27.date-conference.com/call-for-papers ; https://www.date-conference.com/call-for-papers |
| DATE 2027 LBR | "2-page extended abstract, with the option of using one additional page for bibliographic references only" (so 2 pp body + 1 pp refs) | SNIP | same |
| DATE 2027 LBR | Title must begin "Late Breaking Results: ..." in submission and camera-ready | SNIP | same |
| DATE 2027 LBR | Double-blind; "one of the templates provided on the DATE website"; blind submission | SNIP | same |
| DATE 2027 (all tracks) | No author names, no acknowledgements to projects; own prior work cited in full and discussed so it does not reveal authorship | SNIP | https://www.date-conference.com/date-2027-call-papers |
| DATE 2027 LBR | Not an extension of the main-track deadline; presented in dedicated interactive sessions | SNIP | date27 CFP |
| DATE 2027 | Dresden, 22-24 Mar 2027 | SNIP | DATE 2027 CFP |
| PerCom 2027 WiP | Deadline 17 Nov 2026 23:59 AoE; notification 8 Jan 2027; camera-ready Feb 2027 | V | https://percom.org/dates/ |
| PerCom 2027 WiP | "4-page limit including figures, tables, and references"; IEEE two-column, US letter, PDF | V | https://percom.org/call-for-wip-papers/ |
| PerCom 2027 WiP | **Single-blind**: "include all authors' information" (not anonymized) | V | same |
| PerCom 2027 WiP | Submit at https://percom27-wip.hotcrp.com | V | same |
| PerCom 2027 WiP | At least one author needs full conference registration; must present at WiP session; published in PerCom Workshops proceedings, IEEE Xplore | V | same |
| MLSys 2027 | Deadline Oct 30 2026 20:00 UTC; up to 10 pp excluding references; unlimited appendix (reviewers need not read) | V | https://mlsys.org/Conferences/2027/CallForResearchPapers |
| MLSys 2027 | Style: mlsys2025style.zip; research track anonymized incl. institutional affiliations | V | same |
| MLSys 2027 | arXiv allowed ("Authors may post technical reports (e.g., arXiv)"); no paper under review elsewhere or already published at submission time (exceptions: journal, non-archival, workshop with PC-chair approval) | V | same |
| MLSys 2027 | OpenReview: https://openreview.net/group?id=MLSys.org/2027/Conference | V | same |
| arXiv | First-time submitters and anyone new to a category need endorsement; an institutional e-mail can speed or auto-grant it | V | https://info.arxiv.org/help/endorsement.html |
| arXiv | Cross-list only where of direct interest; "rarely appropriate to add more than one or two cross-lists" | V | https://info.arxiv.org/help/cross.html |

UNVERIFIED (check by hand before submitting): DATE LBR submission-system URL; DATE template file name
(IEEE conference template expected); DATE registration fee and whether an accepted LBR needs a full
registration; whether DATE LBRs appear in IEEE Xplore (archival status matters for dual
submission, below); DATE arXiv policy; PerCom WiP fee beyond full registration; MLSys registration
fee. The DATE pages timed out from this machine (curl and WebFetch both), so every DATE row is
from search snippets of the official pages, not a full read.

## Conflict to resolve first: overlapping submissions

All three venues would review the same scale-precision finding at the same time:
MLSys (submitted Oct 30, under review until after Nov 29), PerCom WiP (Nov 17, IEEE Xplore,
archival) and DATE LBR (Nov 29). MLSys rejects papers "under review for another conference"
at submission time; DATE and PerCom dual-submission clauses were not read in full (UNVERIFIED) but
IEEE venues normally forbid concurrent substantially-overlapping submissions. Pick one path:
- MLSys full paper, then DATE LBR only if MLSys rejects before Nov 29 (it will not: notification
  is later), so in practice MLSys **or** the short venues, not both; or
- skip MLSys, send DATE LBR (double-blind, cheap) and keep the full paper for a journal (TECS).
- PerCom WiP and DATE LBR also overlap each other; choose one.
Ask the venue chairs if unsure. This is a decision for the author.

## Per venue

### DATE 2027 Late Breaking Results (paper/lbr/)
- Deadline: 29 Nov 2026 AoE. Notification 13 Jan 2027.
- Format: 2 pp extended abstract + optional 1 pp references only; DATE template; title starts
  "Late Breaking Results:". `paper/lbr/build/main.pdf` is 2 pp including references (IEEEtran
  conference; swap in the DATE template file if it differs).
- Anonymization:
  - [x] Author block "Anonymous Author(s)", no affiliation or e-mail.
  - [x] No project name ("mcugrad") and no repository URL in the text. If reviewers need code,
        use an anonymized mirror (e.g. anonymous.4open.science) and cite it as such.
  - [x] No acknowledgements section.
  - [x] Self-citations: none exist (no prior publication). If the arXiv preprint is out, do not
        cite it; DATE requires prior own work cited in the third person.
  - [x] PDF metadata: no Author field (checked with `pdfinfo`); figure PDF from Matplotlib has no
        author either.
  - [ ] Do not post the arXiv preprint between submission and notification under the same title
        (DATE arXiv policy UNVERIFIED; safest is after 13 Jan 2027 or with a different title).
- Fees: UNVERIFIED (conference registration; check the DATE registration page).
- Upload: PDF only, via the DATE submission system (URL UNVERIFIED).

### PerCom 2027 Work-in-Progress
- Deadline: 17 Nov 2026 23:59 AoE. Notification 8 Jan 2027.
- Format: 4 pp including references, IEEE two-column US letter. The LBR text fits with room for
  the footprint ablation and the device table.
- Anonymization: **none** (single-blind). Use the real author block and affiliation; the
  repository URL and acknowledgements may stay.
- Fees: at least one full conference registration; in-person presentation at the WiP session.
- Upload: PDF to https://percom27-wip.hotcrp.com.
- Fit: pervasive/edge framing needed; weaker fit than DATE.

### MLSys 2027 (full paper)
- Deadline: Oct 30 2026 20:00 UTC (26 days from today).
- Format: 10 pp excluding references, mlsys2025style; appendix unlimited. Requires converting
  `paper/main.tex` (IEEEtran) to the MLSys style: owned by the other paper agent, not done here.
- Anonymization: names and institutional affiliations removed; repository URL anonymized; no
  acknowledgements; self-citations in third person; anonymize PDF metadata.
- arXiv: explicitly allowed.
- Fees: registration UNVERIFIED.
- Upload: PDF (+ optional supplementary) on OpenReview, link above.

### arXiv (primary cs.LG, cross-list cs.AR)
- No deadline. Free.
- Endorsement: needed for a first cs.LG submission; ask an endorser who has posted in cs.LG
  (see "Which authors of this paper are endorsers?" on cited papers), or add an institutional
  e-mail first.
- Cross-listing: cs.AR is one cross-list, within the "one or two" guidance. cs.PL is a
  plausible alternative to cs.AR; do not add both plus more.
- Upload: TeX source preferred: `main.tex`, `tables/*.tex` (including `numbers.tex`), the
  `.bbl` (arXiv does not run BibTeX on `refs.bib`), and the figure PDFs; flatten
  `../results/figures/` paths or set `\graphicspath` to a local directory.
- Timing vs double-blind venues: MLSys allows it; DATE unverified (see above).
- After acceptance at an IEEE venue: the arXiv version must carry the IEEE copyright notice and
  must not be the IEEE-formatted final version (IEEE PSPB 8.1.9, see `venues.md`).
- License: arXiv's default non-exclusive license keeps IEEE/ACM transfer possible.

#### arXiv abstract / cover text
Written with macro names; resolve each to its value from `paper/tables/numbers.tex` at upload
time. Values below are as read from that file on 2026-10-04 (tree at `25b3eeb`); re-read before
pasting, since `bench/make_tables.py` regenerates them.

> Microcontroller int8 inference usually chains a training framework, a converter and a
> runtime with independent numerics. mcugrad covers the whole path, from autograd to one
> static-arena C99 file, in a single dependency-free codebase, and checks every stage against
> the previous one. Its differential test against TensorFlow Lite Micro (TFLM) exposed a
> portability hazard: deriving requantization multipliers from float64 instead of float32
> scales changes `\ScaleRndTrainedMultsDiffPct`% of multipliers across the trained models
> studied, and on a CIFAR-10 MobileNet changes the int8 logits of
> `\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff` of `\ScaleRndCifarOneZeroSgdSZeroNImages` test
> images and the predicted class of `\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips`. With scales
> rounded to float32 first, the generated C agrees with TFLM's reference kernels on every logit
> of the `\HostTflmNMnistCnn` MNIST and `\HostTflmNCifarMobilenet` CIFAR-10 test images compiled
> into the firmware. On the RP2040 the generated MNIST model needs
> `\LinkmapRpMcugradMnistCnnModelRuntimeKb` KB of model and runtime flash (linker map) against
> `\LinkmapRpTflmMnistCnnModelRuntimeKb` KB for TFLM and `\LinkmapRpOnnxTwocMnistCnnModelRuntimeKb`
> KB for onnx2c. Under ARMv6-M emulation it retires `\EmuArmRatioCifarMobilenet`-`\EmuArmRatioMnistCnn`x
> fewer instructions per inference than TFLM with reference kernels (instruction counts, not
> latency), with logits bit-identical to the host build.

| Macro | Value (numbers.tex, 2026-10-04) |
|---|---|
| `\ScaleRndTrainedMultsDiffPct` | 99.1 |
| `\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff` | 32 |
| `\ScaleRndCifarOneZeroSgdSZeroNImages` | 10,000 |
| `\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips` | 2 |
| `\HostTflmNMnistCnn` | 1,000 |
| `\HostTflmNCifarMobilenet` | 400 |
| `\LinkmapRpMcugradMnistCnnModelRuntimeKb` | 14 |
| `\LinkmapRpTflmMnistCnnModelRuntimeKb` | 93 |
| `\LinkmapRpOnnxTwocMnistCnnModelRuntimeKb` | 18 |
| `\EmuArmRatioMnistCnn` | 3.64 |
| `\EmuArmRatioCifarMobilenet` | 3.05 |

Comments field: "Code: <repo URL>. On-device latency pending." (no numbers).
