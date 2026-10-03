# Milestone 9 — post-M8 work: fusion-off ablation, training campaign, emulation, link-map attribution, fuzzing, scale rounding

Every number below is copied from the file named beside it (`results/*.csv`, `results/logs/*.jsonl`,
`results/sizes/*`, `results/notes/*.md`, `paper/tables/numbers.tex`, shortened `numbers.tex`).
**No board is attached, so every latency / accuracy / stack / clock cell of `results/device.csv`
is still `PENDING DEVICE`** (section "PENDING DEVICE" at the end). Nothing here is device latency.

## 1. Fusion-off ablation

`ir.passes.fuse` removed, same checkpoint, same 512 calibration images, emitted to
`firmware/generated/<model>_nofuse/`, host bit-exact, cross-built for both boards.

| model | arena fused -> unfused (B) | arena increase | int8 acc fused -> unfused (n = 1000) | host mismatches (nofuse) |
|---|---|---|---|---|
| `mnist_cnn` | 7,840 -> 12,544 | 60.0% | 0.9820 -> 0.9810 | 0 of 1,000 |
| `cifar_mobilenet` | 20,480 -> 32,768 | 60.0% | 0.8290 -> 0.8270 | 0 of 1,000 |

Sources: `paper/tables/numbers.tex` (`CodegenMnistCnnArena`, `CodegenMnistCnnNofuseArena`,
`CodegenCifarMobilenetArena`, `CodegenCifarMobilenetNofuseArena`, `Codegen*NofuseArenaPct`,
`Bitexact*NofuseMismatch/N`), `results/codegen.csv` (`int8_acc`), `results/ABLATIONS.md`
(nodes 8 -> 13 and 16 -> 43; bias + requant flash 408 -> 1104 B and 9720 -> 29040 B).
Weights are byte-identical in both columns (`ABLATIONS.md`: 9064 B and 36992 B).

Static sizes of the unfused builds (`results/device.csv`, `fusion=off` rows; `results/sizes/<board>_<model>_nofuse.size`):

| board | model | flash_bytes fused -> unfused | static_ram_bytes fused -> unfused |
|---|---|---|---|
| rp2040 | `mnist_cnn` | 838,112 -> 840,032 | 23,880 -> 28,584 |
| rp2040 | `cifar_mobilenet` | 1,333,456 -> 1,355,160 | 31,720 -> 44,008 |
| esp32s3 | `mnist_cnn` | 989,967 -> 991,163 | 29,956 -> 34,660 |
| esp32s3 | `cifar_mobilenet` | 1,473,239 -> 1,494,015 | 37,796 -> 50,084 |

Latency of the unfused builds is `PENDING DEVICE`; the emulator gives instruction counts only (section 3).

Reproduce:
```
python3 bench/bench_codegen.py --fusion both     # = make m6-codegen: codegen.csv, host_bitexact.csv, firmware/generated/*_nofuse
make ablations                                   # results/ABLATIONS.md
make m7-firmware                                 # cross-build all firmware/generated/* incl. _nofuse, results/device.csv
```

## 2. Training campaign

| run | log | epochs | best val (%) | source |
|---|---|---|---|---|
| `cifar10-sgd-s0` | `results/logs/cifar10-sgd-s0.jsonl` | 40 | 83.34 | `numbers.tex` `TrainCifarOneZeroSgdSZeroBestVal` |
| `cifar10-sgd-s1` | `results/logs/cifar10-sgd-s1.jsonl` | 40 | 84.41 | `TrainCifarOneZeroSgdSOneBestVal` |
| `cifar10-sgd-s2` | `results/logs/cifar10-sgd-s2.jsonl` | 40 | 83.90 | `TrainCifarOneZeroSgdSTwoBestVal` |
| `cifar10_resnet-sgd-s0` (ResNet-8, 78,042 params) | `results/logs/cifar10_resnet-sgd-s0.jsonl` | 40 | 86.11 (epoch 38) | `TrainCifarOneZeroResnetSgdSZeroBestVal/BestEpoch`, `ParamsCifarResnetTiny` |

CIFAR-10 `cifar_mobilenet`, 3 seeds: mean 83.88, std 0.54, 95% CI half-width 1.33, min 83.34, max 84.41
(`numbers.tex` `SeedsCifarOneZeroSgd*`). MNIST `mnist_cnn`, 10 epochs, 5 seeds
(`results/logs/mnist-sgd-e10-s0..4.jsonl`): mean 98.64, std 0.36, CI 0.45, min 98.01, max 98.88
(`SeedsMnistSgdEOneZero*`); the 5-epoch 3-seed spread is `SeedsMnistSgd*` (mean 98.21, std 0.91).
ResNet-8 wall time 101.7 h, final train acc 88.05 % (`TrainCifarOneZeroResnetSgdSZeroWallHours`,
`...FinalTrainAcc`).

**Resumes (read from the `"header": true` lines of the jsonl files).**
- `cifar10_resnet-sgd-s0` was started once and resumed twice with `--resume`: at epoch 11 (from the
  epoch-10 checkpoint; the log had reached epoch 13, so rows for epochs 11-13 were moved to
  `results/logs/cifar10_resnet-sgd-s0.interrupted.jsonl`, 3 rows) and again at epoch 33 (from the
  epoch-32 checkpoint). Three header lines in the main log.
- `cifar10-sgd-s1` and `-s2` were each resumed once at epoch 30 (from the epoch-29 checkpoint). Two headers each.
- Every resume has `"optimizer_state": "reset"`: **the SGD momentum buffer restarts at zero** at each resume
  point, so these three runs are not bit-identical to an uninterrupted run. `tests/test_train_resume.py` covers the resume path.

Reproduce (argv copied from the headers):
```
python3 bench/train.py --dataset cifar10 --epochs 40 --augment --seed 1                       # s0: omit --seed
python3 bench/train.py --dataset cifar10 --model cifar10_resnet --epochs 40 --augment --seed 0
python3 bench/train.py --dataset cifar10 --model cifar10_resnet --epochs 40 --augment --seed 0 --resume   # after an interruption
python3 bench/train.py --dataset mnist --epochs 10 --seed 1 --run mnist-sgd-e10-s1             # seeds 0..4
python3 bench/make_tables.py                                                                   # train_curves.csv rows, numbers.tex
```
(Single run: CIFAR 40 epochs took 42.3 h for s0 and 56.5 h for s1/s2, `TrainCifarOneZeroSgdS{Zero,One,Two}WallHours`; shared machine, indicative only.)

## 3. Target-ISA emulation (QEMU; not device latency)

`results/emulated.csv` (12 rows, `EmuRuns`), `results/notes/emulation.md`. ARMv6-M = `qemu-system-arm -M microbit`
(Cortex-M0 model, QEMU 11.1.1); Xtensa LX7 = Espressif QEMU 9.2.2 running the real ESP-IDF images. In all 12
runs every int8 logit vector equals the host build's (`logits_identical_vs_host`: 400/400 for `cifar_mobilenet`,
1000/1000 for `mnist_cnn`, fused and unfused).

Retired instructions per image, median (`instr_median`; ARM exact, Xtensa = 25 x CCOUNT under `-icount shift=0`):

| model | ISA | mcugrad | mcugrad unfused | TFLM reference kernels | TFLM / mcugrad |
|---|---|---|---|---|---|
| `mnist_cnn` | armv6m | 3,917,679 | 6,214,705 | 9,951,694 | 2.54 (`EmuArmRatioMnistCnn`) |
| `cifar_mobilenet` | armv6m | 18,213,356 | 34,154,677 | 49,151,339 | 2.70 (`EmuArmRatioCifarMobilenet`) |
| `mnist_cnn` | xtensa-lx7 | 3,223,100 | 4,646,100 | 24,290,625 | 7.54 (`EmuXtRatioMnistCnn`) |
| `cifar_mobilenet` | xtensa-lx7 | 18,889,200 | 28,941,150 | 142,616,525 | 7.55 (`EmuXtRatioCifarMobilenet`) |

Unfused / fused instruction ratio: armv6m 1.59 and 1.88, xtensa 1.44 and 1.53 (`EmuArmNofuseRatio*`, `EmuXtNofuseRatio*`).
These are instruction counts under emulation; they say nothing about cycles, cache or flash wait states.

Reproduce: `make emu` (needs `qemu-system-arm` and Espressif `qemu-system-xtensa`; fails if any logit differs from the host).

## 4. Linker-map flash attribution

`bench/collect_linkmap.py` reads each firmware link's GNU ld map and attributes flash to model / runtime / platform /
testset. Every link's group sum equals its committed `results/sizes/**.size` total to the byte (the script refuses
otherwise). Files: `results/sizes/LINKMAP.md`, `results/sizes/linkmap.csv`; test `tests/test_linkmap.py`.
Excerpt (rp2040, `LINKMAP.md`):

| runtime | model | flash total | model | runtime | platform | model + runtime |
|---|---|---|---|---|---|---|
| mcugrad | `mnist_cnn` | 838,112 | 9,472 | 4,932 | 38,708 | 14,404 |
| tflm | `mnist_cnn` | 961,368 | 13,308 | 81,816 | 81,244 | 95,124 |
| mcugrad | `cifar_mobilenet` | 1,333,456 | 46,712 | 18,828 | 38,716 | 65,540 |
| tflm | `cifar_mobilenet` | 1,456,800 | 68,008 | 78,212 | 81,380 | 146,220 |

For the rows listed, the map's testset bytes equal the formula `TESTSET_N x (MODEL_INPUT_BYTES + 1)` (delta +0 in the
"model-only" columns of `LINKMAP.md`).

Reproduce: the maps come from the cross-builds (`make m7-firmware`, plus `firmware/tflm/` and `firmware/onnx2c/` builds, see
`results/MILESTONE_8.md` and `results/notes/onnx2c_baseline.md`), then `python3 bench/collect_linkmap.py`.

## 5. Differential fuzzing of the compiler

`bench/fuzz_codegen.py` (`make fuzz`, `FUZZ_N=1000` default) builds random valid CNNs, emits C, compiles with
`cc -Werror`, and compares every output byte to `quant.sim`. Result (`results/notes/fuzz_codegen.md`, block
`fuzz:summary`; rows in `results/fuzz_codegen.csv`): 1000 cases, 1000 ok, 1000 compiled with `-Werror`, 8000 inputs,
201104 output bytes compared, 0 mismatched. Random weights and data: this tests the compiler, not accuracy. The note
lists five compiler bugs found by the fuzzer (trace bias axis, layout of user transposes/reshapes, unused-static
warnings, pad values, padded avgpool) and one open design question (out-of-range pad value is clamped);
`tests/test_fuzz_codegen.py` carries the minimised reproducers. No kernel or planner bug was found.

Reproduce: `make fuzz` (or `make fuzz FUZZ_N=100`), `python3 -m pytest -q tests/test_fuzz_codegen.py`.

## 6. Scale-rounding study

`bench/bench_scale_rounding.py` quantizes each checkpoint twice from the same ranges, with float64 scales and with
float32 scales (the shipped quantizer, which is what makes the host build bit-identical to TFLM,
`results/notes/tflm_mismatch.md`), and diffs the int8 programs. Aggregate (`results/scale_rounding.csv`,
`numbers.tex` `ScaleRndAll*`): 26 models, 98,000 images, 17,564 requant multipliers of which 13,860 differ (78.9%),
max relative multiplier difference 1.3e-7, weights differing 2, biases 0, zero points 0; 236 images (0.24%) have a
differing logit, 634 logits differ, max |logit difference| 2 LSB, 4 argmax flips, 19 graphs with any difference.
Test: `tests/test_quant_scales.py`.

Reproduce: `python3 bench/bench_scale_rounding.py` (optionally `--weights results/weights/X.mcg`, `--randinit ARCH:SEED`, `--n N`, `--procs P`).

## PENDING DEVICE

`results/device.csv` has 22 rows (10 `mcugrad`, 4 `tflm`, 4 `tflm_ref`, 4 `onnx2c`; both boards). Counting cells that
read `PENDING DEVICE`:

| column | PENDING DEVICE cells |
|---|---|
| `n`, `acc`, `cycles_median`, `us_median`, `stack_bytes`, `clock_hz` | 22 of 22 each |
| `arena_bytes` | 8 (the `tflm` and `tflm_ref` rows; TFLM's arena is only known at run time) |
| `flash_bytes`, `static_ram_bytes`, `arena_bytes` of `mcugrad` / `onnx2c` rows | filled (linked ELFs) |

The unfused (`fusion=off`) `mcugrad` rows (rp2040 and esp32s3, `mnist_cnn` and `cifar_mobilenet`: 4 rows) and the
`cifar_mobilenet_randinit` rows are in that count. Steps to fill them: `docs/DEVICE_RUNBOOK.md`, then
`python3 bench/collect_static.py`.

## Reproduce (everything)

```
make kernels && make test
make m6-codegen m7-firmware ablations emu fuzz
python3 bench/bench_scale_rounding.py && python3 bench/collect_linkmap.py
make -C paper tables pdf
```
