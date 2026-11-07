# CODAI abstract: consistency and scoping check (body.tex vs numbers.tex, ledger, main.tex, results/)

## 1. Numbers: OK, with one nit
I recomputed all 24 Table 1 cells from results/device.csv (fused, planned rows) and results/sizes/linkmap.csv (model+runtime groups, divided by 1024). Each one matches numbers.tex, the ledger and the PDF. Example: mcugrad CIFAR-10 RAM is (31728+816)/1024 = 31.8 KB, printed as 32. The scale, fuzz and bit-exact macros also match.
Ratios from µs: 1.425, 1.201, 12.759, 13.814, 0.467, 0.260 and 0.854. All match.
- **N1.** A reader who divides the table's ms values gets 383.4/30.0 = **12.78** (printed 12.76) and 2480.1/179.5 = **13.82** (printed 13.81). Fix: caption note "ratios from unrounded medians".

## 2. Scoping
(a) OK for the 2 boards and both kernel sets. All mcugrad, tflm and tflm_ref captures share 600e5883 (MNIST) and 5c4dc2f0 (CIFAR-10). Not extended to onnx2c; ResNet-8 appears only in the simulator measurement.
- **N2.** "Every \sys{} and TFLM capture of a model reports the same output hash on every board". The unfused mcugrad capture hashes to b4e89f46. main.tex says "Every *fused* mcugrad and TFLM capture". Fix: "Every fused \sys{} and TFLM capture…".
- **N3.** "residual addition and ResNet-8 lack an on-board TFLM comparison" is too weak. main.tex says the add has *no* TFLM check at all, and ResNet-8 "is not emitted or run against TFLM". Fix: "residual addition and ResNet-8 have no TFLM comparison (ResNet-8 is not emitted)".

(b) The caveat is present and agrees with main.tex. The worker serves "1×1 and some general convolution paths" (main.tex §4.1), so MNIST may also use it.
- **N4.** The abstract's "runs 1.43×… faster than TFLM with CMSIS-NN" has no core caveat. Fix: "runs, on one core, 1.43× … faster than TFLM with CMSIS-NN, which uses both cores". In the body, "part of CIFAR-10" → "part of the work" (the wording of Fig. 3).

(c) OK. No ESP32-S3 reference-kernel ratio is quoted.

(d) OK. DevClaimLegsHolds=16 with 0 refuted, inconclusive or pending. DevClaimRTightHolds=4, minimum margin 6.8% (ESP MNIST: 31 vs 33.0 KB).
- **N5.** "the RAM leg also with TFLM's arena tightened to its reported use". main.tex says the tightened figure is "arithmetic on the logs, not a measurement". Fix: "…the RAM leg also with TFLM's arena tightened, by arithmetic on the logs, to its reported use (4 of 4)".

(e) OK. main.tex §3: "It reaches the bound on every graph here, a residual one included."

(f) OK. 24 trained graphs, 99.0% (11,880/11,994), 17, 32/10,000, 2 flips and 1.3e-7 all match numbers.tex and §5.1.

(g) OK. The abstract makes no QEMU or emulation claim.
- **N6.** "Every number here is regenerated … from committed measurements" also covers MCUNet's cited 65%/22% and the tightened-arena arithmetic. Fix: "Every number of ours here…".

(h) OK. 65% and 22% are attributed to MCUNet, matching main.tex l.73.

## 3. TinyEngine sentence: misleading
"Unlike TFLM and TinyEngine~\cite{lin2020mcunet}, \sys{} owns the chain from gradient to C."
- **N7.** The cited MCUNet work does train its models (TinyNAS plus PyTorch training). Only TinyEngine on its own consumes a converted model. MicroAI, which main.tex calls "the closest published pipeline" (training, quantization and deployment together), goes unmentioned. Fix: "Unlike TFLM and TinyEngine, which execute a model trained and converted elsewhere, \sys{} owns the chain from gradient to C (as MicroAI~\cite{novac2021microai} does, without a per-stage oracle)."

## 4. Table 1 caption: OK
"RAM: peak, static plus stack" matches `_peak` = (static .data+.bss + stack high-water)/1024. "Flash: model plus runtime by linker map" matches Linkmap*ModelRuntimeKb (linker-map groups `model`+`runtime`).

## 5. Overclaiming
- **N8.** "compiled \FuzzModels\ random CNNs" is wrong as stated. FuzzCompileOk=989 and FuzzRejected=11. Fix: "generated 1,000 random CNNs (989 compiled) and found 0 differing bytes in 199,808".
- **N9.** "a single standard-library-only Python codebase". main.tex says numpy loads the datasets and C kernels run training. Fix: "a single Python codebase whose core uses only the standard library".
- **N10.** "they consume a model from an external framework and converter, so no stage can be tested against the one before it" is absolute. Fix: "…so the converter sits outside any differential test".
- **N11.** The abstract reports only the RP2040 win. On the ESP32-S3, TFLM+ESP-NN is 1/0.47 = 2.1× and 1/0.26 = 3.8× faster; the main abstract states this. Fix: add "; on an ESP32-S3, vendor SIMD kernels remain faster."
