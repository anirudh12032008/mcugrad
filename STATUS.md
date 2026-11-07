# STATUS: mcugrad
Target: CODAI 2027 @ HiPEAC (1-page abstract), deadline 2026-11-15 AoE (8 days left) | Fallback: LCTES/ESWEEK 2027 full paper, ~2027-03 (dates TBC Jan)
Updated: 2026-11-07 16:05 IST | Started: 2026-09-19 | Overall: 96%

## Phases
| # | Phase | Planned (days) | Started | Finished | Done % |
|---|-------|----------------|---------|----------|--------|
| 1 | Core: autograd, models, IR, planner, int8 quant, C99 codegen (m1-m6) | 10 (est.) | 2026-09-19 | 2026-09-19 | 100 |
| 2 | Device firmware + TFLM baseline (m7-m8) | 5 (est.) | 2026-09-22 | 2026-09-22 | 100 |
| 3 | Ablations, training campaign, emulation, fuzzing (m9) | 7 (est.) | 2026-09-23 | 2026-10-04 | 100 |
| 4 | Measurement pipeline: harness v2, make measure, macros (fin-m1..m5b) | 5 (est.) | 2026-10-10 | 2026-10-10 | 100 |
| 5 | On-device runs RP2040 + ESP32-S3 | 4 (est.) | 2026-10-13 | - | 80 |
| 6 | Paper draft | 7 (est.) | 2026-10-10 | 2026-11-05 | 100 |
| 7 | Review + revisions | 5 (est.) | 2026-10-21 | 2026-11-05 | 100 |
| 8 | Submission ready | 2 (est.) | 2026-11-05 | - | 70 |

## Speed and ETA
Planned days of finished work: 39 | Actual days spent: 55 | Speed: 0.71x
Remaining planned days: 1.4 | ETA at this speed: 2.0 days -> 2026-11-09
On track for the deadline: YES (only author actions remain; organiser reply needed by 2026-11-13)

## Done recently (max 5 bullets, newest first)
- 2026-11-06 ACM template and acmart v1.83 baseline recorded in SUBMISSION_CHECKLIST (uncommitted)
- 2026-11-05 CODAI abstract: named + anonymised PDFs, 3 simulated PC rounds, CLAIMS_LEDGER (paper/codai/, uncommitted)
- 2026-11-03 Humanizer pass over conference, journal, LBR and poster papers (uncommitted)
- 2026-10-25 Round-3 revision against measured device data; evidence audit (3907b28)
- 2026-10-14 RP2040 + ESP32 device runs; 16/16 claim legs hold (d0e5d2d)

## Next 3 actions
- After the co-author name is in: `make pdf` + anon build, confirm 1 body page, upload by 2026-11-15
- Commit paper/codai/ and the humanizer edits once submitted (held uncommitted by choice)
- Refresh stale PLAN.md / HARDWARE_TODO.md "nothing run on hardware" status to match device.csv

## Blocked on me (things only I can do: hardware runs, sending emails, filling in names, approvals)
- Send EMAIL_TO_ORGANISERS.md (anonymity/archival); pick named vs anon PDF (G1)
- Replace [FACULTY CO-AUTHOR NAME] in paper/codai/main.tex (G2); re-read live call page on submit day (G3)
- Submission form upload; decide on adding a repository URL to the named version
- Full paper: ESP32-S3 recapture with IDF assertions off (G5); ResNet-8 TFLM runs on both boards (G4)

## Needs higher effort or Fable (which step, one line)
- G6a int8 code-generator control (tflmc / microTVM AOT) experiment design for the full paper: Fable

## Disk: 2.6G | Folders over 1 GB: .claude/worktrees (2.3G, stale agent worktrees)
