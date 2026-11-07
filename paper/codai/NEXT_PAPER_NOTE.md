# How this abstract feeds the full paper (LCTES or ESWEEK, spring 2027)

Written 2026-11-05. This is a note, not a plan to act on now.

## What the abstract is for
- It is the first external review of the claim and framing: the one-page version forces the
  main result (bit-identical to TFLM, faster than CMSIS-NN TFLM on an M0+), the mechanism
  (float32-derived multipliers) and the limits into the order a reviewer reads them in.
  Whatever the CODAI reviewers push back on is the first thing the full paper must answer.
- CODAI's audience (compiler and deployment people, several of whom wrote the generators we
  compare against) is the right place to learn whether "a generator you can test stage by stage"
  is a contribution they value, or whether they only want the speed and footprint table.
- If the organisers confirm the workshop is non-archival, the abstract costs nothing against the
  spring venue's prior-publication rule. If it is archival, the full paper must cite it and add
  clearly new material (see below); record that email answer in SUBMISSION_CHECKLIST.md.

## What the full paper must add beyond the abstract
From `../notes/submission_checklist.md`, the conference draft `../main.tex` and this round's
reviews (`REVIEW_LOG.md`), the gaps a full paper is expected to close:
1. Residual add and ResNet-8 compared against TFLM on both boards (the abstract says they are
   not; a full paper cannot leave that open).
2. ESP32-S3 TFLM reference-kernel latency re-captured with assertions off, so the ESP32-S3
   ratios are like-for-like (the current ones are inflated; the abstract avoids quoting them).
3. The two generators found in this round's literature search, TinyGen (CC 2026) and Liu et al.
   (CODAI 2025), read and placed in related work; nanoglia cited and distinguished.
4. The scale-precision study extended: more checkpoints, a third architecture family, and the
   per-activation statistic, so the "argmax tests stay silent" claim rests on more than one
   MobileNet.
5. A third board or a RISC-V target, because LCTES and ESWEEK reviewers will ask whether the
   M0+ result is a property of the generator or of one in-order core.

## Reuse
- `body.tex` reuses the conference paper's macros, so the full paper and the abstract stay in
  sync through `make -C paper tables`.
- `CLAIMS_LEDGER.md`, `RELATED_WORK_MAP.md` and `know/3_DOSSIER.md` carry over directly; extend
  them rather than restarting.
- Venue facts for LCTES 2027 and ESWEEK 2027 (CASES, CODES+ISSS, EMSOFT) are NOT collected yet;
  their deadlines are typically March and early April. Collect them in January, after the CODAI
  decision on 8 Dec 2026.
