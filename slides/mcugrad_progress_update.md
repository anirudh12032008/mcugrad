# mcugrad progress update (5 minutes)

Anirudh Sahu, MANIT Bhopal, October 2026. Repo: https://github.com/anirudh12032008/mcugrad

## 1. What it is, in plain words
One small program trains a neural network, shrinks it to 8-bit integers, plans where every number lives in memory, and writes a single C file that runs on a microcontroller with no extra libraries. Because it owns every step, each step is checked against the previous one.

## 2. Status
- m1: Tensor + reverse-mode autograd
- m2: Reference models trained end to end
- m3: Graph IR + optimization passes, verified on the trained model
- m4: Static memory planner
- m5: Post-training int8 quantization
- m6: AOT C99 codegen, host bit-exact
- m7: on-device benchmark firmware
- m8: TFLite Micro baseline

Training campaign finished: 12 completed runs (results/logs). Best validation accuracy: MNIST 98.88%, CIFAR-10 MobileNet 84.41% (3 seeds, mean 83.88%), ResNet-8 86.11%. CIFAR seeds 1, 2 and the ResNet-8 run were resumed once after a host reboot with momentum reset.

## 3. Headline results
| Model | int8 acc (host) | Arena | Flash vs TFLM (KB) | Emu instr ratio, M0 / Xtensa |
|---|---|---|---|---|
| MNIST CNN | 98.20% (n=1,000) | 7,840 B | 52 vs 172 | 2.54x / 7.54x |
| CIFAR-10 MobileNet | 82.90% (n=1,000) | 20,480 B | 102 vs 222 | 2.70x / 7.55x |

Emulator instruction counts, not latency. Flash excludes the embedded test set. Latency: PENDING DEVICE.

## 4. The finding
Integer requantization multipliers derived from float64 scales differ from the ones TFLite Micro derives from float32 scales: 99.1% of multipliers in trained models differ, by up to 1.2e-7 relative. On CIFAR-10 MobileNet that changes the logits of 32 of 10,000 test images and the class of 2, with identical accuracy. Rounding scales to float32 first removes it.

## 5. What is left, and asks
- PENDING DEVICE: latency and on-device accuracy on RP2040 and ESP32-S3; paper submission.
- Asks: the two boards, a venue decision, the affiliation line for the paper.

## 6. Next four weeks
- Week 1: boards in hand, flash firmware, first latency run
- Week 2: device table for both boards, vendor-kernel TFLM builds
- Week 3: regenerate paper tables, revise text around results
- Week 4: venue formatting, final checks, submit

## 7. Summary
Pipeline built, verified and trained; found a real numerical rule; smaller than the interpreter baseline. Device latency is PENDING DEVICE.

Sources: paper/tables/numbers.tex, results/*.csv, results/sizes/linkmap.csv, results/logs/*.jsonl (see speaker notes of the .pptx for per-number sources).
