# SUBMIT_NOW: CODAI 2027 extended abstract (do these in order)
**Deadline: Sun 15 Nov 2026 AoE = Mon 16 Nov 2026, 17:29 IST.** Aim to submit by Sat 14 Nov.
1. Send `paper/codai/EMAIL_TO_ORGANISERS.md` from your own mail (to info@codai-workshop.com; confirm the address on aicompilers.org). No reply by **13 Nov** -> submit the named PDF.
2. Edit `paper/codai/main.tex`: replace `[FACULTY CO-AUTHOR NAME]` (one `\author{}` line), then `cd paper/codai && make pdf`.
3. Check: `pdftotext -f 2 -l 2 build/main.pdf - | head` shows only the header and REFERENCES. If not, delete "(arithmetic on the logs)" in body.tex and rebuild.
4. Re-read the live call: https://www.aicompilers.org/event/call-for-contributions (anonymity / template / font rules).
5. Open the Google Form: https://docs.google.com/forms/d/e/1FAIpQLSeZ66_j5LAJmxnatLVkW-fMdWShzpxFBoeeXtwZXB7nhWMWng/viewform
   Account: your own Google account (Forms with file upload require sign-in).
6. Form fields (fill what it asks; not verified field by field): title = `mcugrad: Train-to-C99 Int8 Inference Bit-Identical to TFLM, and the Float32 Scales It Depends On`; authors = Anirudh Sahu + co-author, exactly as in the PDF; email = renudilip19@gmail.com; affiliation = Dept. of ECE, Maulana Azad National Institute of Technology, Bhopal, India; abstract text = `paper/codai/build/abstract_for_form.txt`.
7. Upload `paper/codai/build/main.pdf` (if organisers say double-blind: `build/main_anon.pdf` instead).
8. Copy the uploaded file to `paper/codai/build/submitted_2026-11-XX.pdf`, note `git rev-parse HEAD` in SUBMISSION_CHECKLIST.md, save the confirmation email/screenshot.
9. Before the full paper: read TinyGen (CC '26, ACM paywall) via the MANIT library proxy; run `bench/fullpaper_*.sh` with the boards.
