# STATUS: mcugrad
Target: CODAI 2027 @ HiPEAC (1-page abstract), deadline 2026-11-15 AoE (8 days left; = 16 Nov 17:29 IST) | Fallback: LCTES/ESWEEK 2027 full paper, ~2027-03 (dates TBC Jan)
Updated: 2026-11-07 (evening) IST | Started: 2026-09-19 | Overall: 98%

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
| 8 | Submission ready | 2 (est.) | 2026-11-05 | 2026-11-07 (agent side) | 95 |

## Speed and ETA
Planned days of finished work: 39 | Actual days spent: 55 | Speed: 0.71x
Remaining planned days: 1.4 | ETA at this speed: 2.0 days -> 2026-11-09
On track for the deadline: YES (only author actions remain; organiser reply needed by 2026-11-13)

## Done recently (max 5 bullets, newest first)
- 2026-11-07 know/ docs: 1_PITCH, 2_LEARN, 3_DOSSIER (715 macro-checked numbers, 60 Q&A); old EXPLAINER/QA/DEFENSE_BRIEF/REVIEW_LOG now pointers
- 2026-11-07 Round-4 fresh review: accept, no reject-level issues; M2-M5 fixed; compliance sweep PASS; SUBMIT_NOW.md
- 2026-11-07 Full-paper scripts bench/fullpaper_{esp32s3_recapture,resnet8_tflm}.sh (not run); G7 half closed
- 2026-11-07 Committed paper/codai/ + humanizer edits (4a5d5d4)
- 2026-10-14 RP2040 + ESP32 device runs; 16/16 claim legs hold (d0e5d2d)

## Next 3 actions
- Follow SUBMIT_NOW.md (email organisers, co-author name, rebuild, upload by 14 Nov)
- Read TinyGen (CC '26) via library proxy (G7 second half)
- Run bench/fullpaper_resnet8_tflm.sh host, then device scripts when boards are free (G4/G5)

## Blocked on me (things only I can do: hardware runs, sending emails, filling in names, approvals)
- CODAI: send EMAIL_TO_ORGANISERS.md, pick named/anon PDF (G1); fill [FACULTY CO-AUTHOR NAME] (G2); re-read call (G3); upload
- Full paper: run bench/fullpaper_esp32s3_recapture.sh (G5) and bench/fullpaper_resnet8_tflm.sh (G4) with boards attached
- Disk: decide on .claude/worktrees (2.3G; several hold uncommitted/unmerged agent work, so not auto-deleted)

## Needs higher effort or Fable (which step, one line)
- G6a int8 code-generator control (tflmc / microTVM AOT) experiment design for the full paper: Fable

## Disk: 2.6G | Folders over 1 GB: .claude/worktrees (2.3G, stale agent worktrees)
