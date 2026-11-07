# GATE_STATUS.md: what is open before and after submission

Updated 2026-11-05. The abstract has NO \PENDING{} cells: every number it prints is a committed
measurement (CLAIMS_LEDGER.md). The gaps below are things the abstract states as limits or that
the submission process still needs. Each has the command or action that closes it.

## Must close before submitting (by 15 Nov 2026, AoE)

| # | Gap | Closes with | Owner |
|---|-----|-------------|-------|
| G1 | Anonymity and archival status not stated in the call | Send `EMAIL_TO_ORGANISERS.md` (author sends; nothing is sent from here). If no answer by 13 Nov, submit the named version `build/main.pdf` (single-blind is the default when a call does not say double-blind) and keep `build/main_anon.pdf` ready. | author |
| G2 | `[FACULTY CO-AUTHOR NAME]` placeholder in `main.tex` | Edit the two `\author{}` blocks in `main.tex`, `make pdf`, re-check page count. If the named version grows past one body page, delete the words "(arithmetic on the logs)" from body.tex first. | author |
| G3 | Re-read the live call page on submission day | Open https://www.aicompilers.org/event/call-for-contributions; compare with `CALL_TEXT.md` (WebFetch returned a condensed page, not verbatim). | author |

## Stated as limits in the abstract; close for the full paper (NEXT_PAPER_NOTE.md)

| # | Gap | Closes with |
|---|-----|-------------|
| G4 | Residual add and ResNet-8 have no TFLM comparison | **Script ready (2026-11-07): `bash bench/fullpaper_resnet8_tflm.sh host`, then `... device` per board.** Equivalent manual steps: Export `cifar_resnet_tiny` to `.tflite` (`bench/export_tflite.py`, add residual `add`), run `bench/bench_tflm_host.py --model cifar_resnet_tiny`, then on a board: `make measure BOARD=rp2040 RUNTIME=tflm MODEL=cifar_resnet_tiny` and `RUNTIME=tflm_ref`, and the same with `BOARD=esp32s3`. Then `make -C paper tables`. |
| G5 | ESP32-S3 TFLM reference-kernel latency captured with IDF assertions on (ratios inflated; the abstract therefore quotes no ESP32-S3 reference-kernel ratio) | **Script ready (2026-11-07): `PORT=/dev/cu.<port> bash bench/fullpaper_esp32s3_recapture.sh`.** Equivalent manual steps: Delete `firmware/{esp32s3,tflm/esp32s3,onnx2c/esp32s3}/build-*`, set `CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y` in each sdkconfig, rebuild, then `make measure-all BOARD=esp32s3`, passing `--tight-arena` for TFLM so leg R is measured rather than derived. Keep the 2026-10-13 logs; add dated rows to the ledger. |
| G6a | No int8 code-generator control: three reviewer rounds asked whether the M0+ win is interpreter overhead or compiler quality | Build tflmc (`firmware/tflm` sources minus the interpreter; repository `cpetig/tflite_micro_compiler`) and, if feasible, microTVM AOT, on our own `.tflite`; `make measure BOARD=rp2040 RUNTIME=<new> MODEL=mnist_cnn` and `cifar_mobilenet`; add a runtime row to `results/device.csv` via `bench/collect_static.py`. |
| G6 | Two models, two boards | A third model family (ResNet-8 is emitted and runs; it needs G4) and a third board or RISC-V target. No command yet; design decision for the full paper. |

## Positioning gaps found this round

| # | Gap | Closes with |
|---|-----|-------------|
| G7 | TinyGen (CC 2026) and Liu et al. (arXiv 2610.36907) not read in full | HALF CLOSED 2026-11-07 (`_g7_reading.md`): Liu et al. read in full, no change to the abstract; TinyGen paywalled (ACM 403), author to read via university proxy before the full paper. Originally: A sonnet pass on both PDFs before the full paper; add to `../refs.bib` and `RELATED_WORK_MAP.md`. |
| G8 | nanoglia claims bit-exactness with TFLite | CLOSED for the abstract (2026-11-07: body.tex makes no "first" claim). Full paper: Never write "first bit-exact"; cite and distinguish (interpreter, no scale-precision study) in the full paper. |

## Cosmetic
| # | Gap | Closes with |
|---|-----|-------------|
| G9 | Named PDF: `pdfinfo` shows no Author line (XeTeX writes it to XMP only; the name is in XMP) | Harmless for submission. If a form checks the Info dict: `exiftool -Author="Anirudh Sahu" build/main.pdf`. |
