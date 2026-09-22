# Adversarial review of paper/main.tex (2026-09-22, tree at ea719dc + uncommitted M7/M8)

Severity key: WRONG / OVERSTATED / UNSUPPORTED / STYLE. Line numbers are paper/main.tex unless noted.

## A. Stale "PENDING" claims contradicted by committed results

1. L145-148: "\texttt{cifar\_mobilenet} (...): a MobileNet-v1-shaped network ... its training run is PENDING, so it appears below only with random weights, to exercise the depthwise and average-pool kernels."
   Evidence: results/train_curves.csv rows `cifar10-sgd-s0` epochs 1-40 (val 0.8334 at epoch 40); results/weights/cifar10-sgd-s0.mcg; results/host_bitexact.csv:4 `cifar_mobilenet,1000,0`; results/ir.csv cifar_mobilenet rows; results/MILESTONE_6.md:96-130; paper/tables/numbers.tex:23-24 already defines \TrainCifarOneZeroSgdSZeroBestVal=83.34.
   Severity: WRONG.
   Replace: "cifar_mobilenet (\ParamsCifarMobilenet\ parameters): a MobileNet-v1-shaped network of six depthwise-separable blocks in NHWC, trained on CIFAR-10 for \TrainCifarOneZeroSgdSZeroEpochs\ epochs (best validation accuracy \TrainCifarOneZeroSgdSZeroBestVal\%). A random-weight copy (`cifar_mobilenet_randinit`) is kept only to exercise the depthwise and average-pool kernels."

2. L258-260: "Results so far cover one trained model on one dataset; the CIFAR-10 model and all on-device rows are PENDING"
   Evidence: same as item 1. What IS still pending for CIFAR is only the quantization ablation row (results/quant.csv has no cifar_mobilenet rows) and device rows.
   Severity: WRONG.
   Replace: "Two trained models on two datasets are covered for tracing, planning and host bit-exactness; the per-channel/per-tensor quantization ablation is reported only for mnist_cnn, and all on-device rows are PENDING."

3. L229-231: "\BitexactCifarMobilenetRandinitMismatch\ in \BitexactCifarMobilenetRandinitN\ for the random-weight \texttt{cifar\_mobilenet}"
   Evidence: paper/tables/numbers.tex defines no `Bitexact*Cifar*` macro (only lines 6-7 for mnist); paper/tables/host_bitexact.tex has one row although results/host_bitexact.csv has three. bench/make_tables.py:147-150 would generate them -- the tables were simply not regenerated. As committed, `pdflatex` fails with "Undefined control sequence".
   Severity: WRONG (build-breaking) / stale.
   Replace: rerun `make results`; then cite the trained model too: "0 mismatches in 1,000 images for the trained mnist_cnn, 0 in 1,000 for the trained cifar_mobilenet, and 0 in 200 for the random-weight copy."

4. L239-241: "the ARM and Xtensa toolchains were not available on the measurement host at the time of writing. The arena column is known in advance from the planner; the remaining columns are read from the board."
   Evidence: results/MILESTONE_7.md:8-19 (Arm GNU 15.3.rel1 and xtensa-esp-elf 16.1.0 installed), :56-78 (RP2040 `.uf2` links for both models), :80-148 (`arm-none-eabi-size -A` verbatim); results/device.csv rp2040 rows already carry `static_ram_bytes`/`flash_bytes` (23840/837448, 30080/710536); paper/tables/device_memory.tex:5-6 prints them. Makefile:47-55 has the freestanding compile-only proof for both cross compilers. What is missing is a *board*, not a toolchain (M7:4, M8:8).
   Severity: WRONG.
   Replace: "are PENDING for latency, accuracy and stack: the RP2040 firmware cross-compiles and links for both models, and its flash and static-RAM columns are read from the ELF, but no board was attached at the time of writing. ESP32-S3 columns wait on an ESP-IDF build."

5. L228-229 / Table tab:bitexact caption: table shows mnist_cnn only.
   Evidence: paper/tables/host_bitexact.tex vs results/host_bitexact.csv (3 rows).
   Severity: UNSUPPORTED (stale generated file).
   Replace: regenerate.

## B. Planner (Sec. 3.3, contributions)

6. L112-113: "(ii) \emph{best-fit} by lifetime"
   Evidence: mcugrad/planner/heuristic.py:31-32 `best_fit_by_lifetime` = `place(size_desc(buffers), alignment, best_fit=True)`; greedy.py:12-35: same size-descending order as greedy, only the gap choice changes to least-waste. Nothing is ordered or keyed by lifetime.
   Severity: WRONG.
   Replace: "(ii) best-fit: the same size-descending order, but each buffer takes the free gap with the least slack instead of the lowest one".

7. L69-70: "A static memory planner that reproduces TFLM's greedy-by-size strategy"; L112: "TFLM's size-descending first-fit".
   Evidence: mcugrad/planner/greedy.py:1-39 is a from-scratch re-implementation (size desc, first fit, tie-break `(first_use, name)`). tests/test_planner.py never compares against TFLM's GreedyMemoryPlanner output; results/MILESTONE_8.md:141 shows TFLM's `arena_used_bytes()` = 10,368 vs mcugrad 7,840 on the same graph, i.e. the two planners are not shown to produce the same placement.
   Severity: OVERSTATED.
   Replace: "A static memory planner implementing the size-descending first-fit heuristic used by TFLM's greedy planner, plus best-fit and hill-climbing variants".

8. L113-114: "\emph{hill-climb}: random swaps of the placement order, accepting non-worsening peaks."
   Evidence: heuristic.py:35-52 -- correct, but it starts from the greedy order and exits immediately when `best.peak <= bound` (line 43). On both models greedy already equals the bound, so hill-climb performed zero iterations in every reported number (planner.csv).
   Severity: STYLE (missing caveat).
   Replace: append "starting from the greedy order and stopping as soon as the lower bound is met; on both reported models it therefore never moves."

9. L114-115: "The lower bound is the maximum over time of the sum of live, alignment-rounded sizes."
   Evidence: heuristic.py:11-19 -- matches (evaluated only at first_use instants, which is sufficient). OK.

10. L216-221: "All three strategies reach the liveness lower bound on both models ... the bound is attained by any sane placement."
    Evidence: planner.csv -- true. But the "planner on vs off" number is already available on the host (ABLATIONS.md:16-19: 41.2 % / 69.3 % arena saving) and is not cited in the text, while L223-224 defers it to the PENDING device table.
    Severity: UNSUPPORTED-by-citation (the supporting number exists and is omitted).
    Replace: add "With the planner off (one buffer per tensor) the arena grows to \ArenaNoPlannerMnistCnn\,B and \ArenaNoPlannerCifarMobilenet\,B (+70 % and +226 %, Table~\ref{tab:planner})."

## C. Quantization (Sec. 3.4)

11. L119: "We use asymmetric uint8/int8 affine quantization for activations"
    Evidence: mcugrad/quant/QUANT.md:26 (activation dtype int8, zp clamped to [-128,127]); quantize.py:25-29 `act_qparams`; codegen model.h `int8_t` I/O. No uint8 path exists anywhere.
    Severity: WRONG.
    Replace: "We use asymmetric per-tensor int8 affine quantization for activations (TFLite's int8 scheme)".

12. L119-121: "symmetric per-channel (or per-tensor, for ablation) weights, following~\cite{jacob2018quantization}."
    Evidence: quantize.py:32-49 -- per-output-channel symmetric, `max|w_c|/127`, clamp [-127,127]; per_tensor = one scale replicated. Correct. Note Jacob et al. describe per-tensor asymmetric uint8; per-channel symmetric is Krishnamoorthi/TFLite. STYLE: cite krishnamoorthi2018quantizing here instead.

13. L121-123: "Requantization uses integer multiply and shift; the simulator implements exactly the integer arithmetic emitted in C"
    Evidence: int8ops.py:36-58 (SRDHM, RDBPOT, requant), QUANT.md:58-66, tests/test_int8_kernels.py. Correct. Missing from the description: softmax via a 16-bit exp LUT (QUANT.md:32, quantize.py:131-134) and int32 bias at `x_scale*w_scale_c`; both are emitted in C. Neither trained model contains a softmax node (MILESTONE_5.md:24-25), so the LUT is exercised only by tests.
    Severity: STYLE (incomplete).
    Replace: append "Biases are int32 at $s_x s_{w,c}$; ReLU is folded into the output clamp; softmax uses a 256-entry 16-bit exp LUT (exercised by tests only, neither reported model ends in softmax)."

14. L207-208: "Fig.~\ref{fig:quant} attributes the drop per layer by rounding only that layer's weights through int8 while keeping the rest of the graph in fp32"
    Evidence: QUANT.md:68-74, quantize.py `layer_sensitivity`. Correct. STYLE: say explicitly "weights only; activations stay fp32", which the figure caption ("quantizing a single layer to int8", L193) currently misstates.

## D. Codegen (Sec. 3.5)

15. L126-127: "one static \texttt{uint8\_t} arena"
    Evidence: emit.py:270 `static int8_t mg_arena[MODEL_ARENA_BYTES]`; firmware/generated/*/model.c:204/216; CODEGEN.md:25.
    Severity: WRONG.
    Replace: "one static \texttt{int8\_t} arena".

16. L127: "a straight-line \texttt{run()}" vs L131 "exports a single \texttt{model\_run}".
    Evidence: emit.py:260,286; firmware/common/model_api.h:43. The function is `model_run`; there is no `run()`.
    Severity: WRONG (internally inconsistent).
    Replace: "a straight-line \texttt{model\_run()}".

17. L134-135: "the emitter writes a test-set file of quantized inputs and expected int8 logits, so a board can check its own output without a host in the loop."
    Evidence: emit.py:290-305 and firmware/common/testset_api.h:20-21: `testset_images[N][MODEL_INPUT_BYTES]` and `uint8_t testset_labels[N]`. No logits are emitted; the board computes argmax accuracy against labels (firmware/README.md:91).
    Severity: WRONG.
    Replace: "the emitter writes a test-set file of quantized inputs and their class labels, so a board can report its own accuracy without a host in the loop."

18. L129-131: "includes only the freestanding headers stdint.h and stddef.h; built with -ffreestanding -nostdlib it has no undefined symbols and exports a single model_run."
    Evidence: firmware/generated/*/model.c:2,51,52 (`model.h`, `<stddef.h>`, `<stdint.h>`); MILESTONE_6.md:81-90,150-158 (`nm -u` empty, `nm -g` = `_model_run`). Verified on host cc only; Makefile:47-55 repeats it for arm/xtensa but no result file records the output. OK as written; add "verified on host" or record the cross `nm -u` output in results/.
    Severity: STYLE.

19. L131-133: "It builds warning-free with host gcc/clang under -Wall -Wextra -pedantic -Werror; the same source is intended for arm-none-eabi-gcc and xtensa-esp32s3-elf-gcc"
    Evidence: hosttest.py:21 (clang only on this machine, MILESTONE_6.md:3 -- gcc never run); MILESTONE_7.md:71-74: arm-none-eabi-gcc 15.3 compiles model.c with `-Wall -Wextra` and zero warnings and links a real `.uf2`; xtensa compile-only in Makefile:52-55.
    Severity: OVERSTATED ("gcc/clang") and UNDERSTATED ("intended for").
    Replace: "It builds warning-free with Apple clang under -Wall -Wextra -pedantic -Werror, and the identical file compiles warning-free and links into RP2040 firmware with arm-none-eabi-gcc 15.3; a compile-only build with xtensa-esp32s3-elf-gcc 16.1 is part of `make`."

20. L128-129: "There is no malloc, no VLA, and the int8 path never links libm."
    Evidence: tests/test_codegen.py:184 greps for malloc/float/double/math.h; nm -u empty (M6). VLA absence is not tested (no `-Werror=vla`), but the kernels use compile-time constants and `size_t` index math only. OK; consider adding `-Werror=vla` to hosttest CFLAGS so the claim is enforced.
    Severity: STYLE.

## E. IR (Sec. 3.2, contributions)

21. L67-68 and L105: "conv--BN--ReLU fusion"
    Evidence: mcugrad/ir/passes/fuse.py:1 "conv2d/matmul + [bias_add] + [relu] -> conv2d_fused / matmul_fused"; passes/__init__.py:4 runs fold_bn before fuse, so BN no longer exists when fusion runs.
    Severity: OVERSTATED / imprecise.
    Replace: "BatchNorm folding into the preceding convolution, then fusion of conv/matmul with the resulting bias-add and ReLU".

22. L105-106: "layout selection, which chooses the memory layout per tensor and inserts transposes only where necessary."
    Evidence: passes/layout.py:1-10: "Normalize all 4-D activations to NHWC"; it does not choose per tensor, it forces NHWC and inserts NCHW<->NHWC transposes at graph input/output and around flatten/reshape.
    Severity: OVERSTATED.
    Replace: "a layout pass that normalizes every 4-D activation to NHWC (OHWI weights) and inserts the boundary transposes that this requires."

23. L106-107: "A verifier re-executes the graph after each pass and compares against the traced fp32 reference."
    Evidence: ir/verify.py (bit-identical + ULP, or tolerance); results/ir.csv shows fold_bn onward are *not* bit-exact (7544/7310 mismatching elements, max rel err 7e-4, argmax 1000/1000).
    Severity: STYLE (should state which passes are bit-exact).
    Replace: append "trace and constant folding are bit-identical to eager fp32; BN folding and fusion change rounding order (max relative error $7\times10^{-4}$, argmax agreement 1000/1000, Sec.~results/ir.csv)."

## F. Autograd (Sec. 3.1, contributions)

24. L65-66 / L97-99: "verified by finite-difference tests in float64 for every operator"
    Evidence: mcugrad/gradcheck.py:10 (`DTYPE='d'`, eps 1e-6, rtol 1e-3, atol 1e-4); every op exported in mcugrad/ops/__init__.py (23: add sub mul div neg exp log relu sum mean max reshape flatten transpose pad matmul conv2d maxpool2d avgpool2d batchnorm2d softmax log_softmax cross_entropy) has a `gradcheck` call in tests/test_grad_*.py, conv/pool/BN parametrized over NCHW/NHWC, groups, stride, padding. TRUE. Caveat: ops/conv.py:11-15 `use_c` returns False when DTYPE != 'f', so the float64 check exercises the pure-Python path; the fp32 C kernels are checked separately against it in tests/test_kernels_f32.py / test_kernel_dispatch.py.
    Severity: STYLE (add the caveat).
    Replace: append "(the check runs the pure-Python reference; the C fp32 kernels are separately tested against it)".

## G. Related work / intro

25. L50-52: "which parse a flatbuffer at start-up, dispatch kernels through a registry, and plan tensor memory at run time"
    Evidence: general knowledge of TFLM. Memory planning happens once at `AllocateTensors()`, not per inference. Fair, but "at run time" reads as per-inference.
    Severity: STYLE.
    Replace: "plan tensor memory on the device at initialisation".

26. L79-81: "it uses a greedy memory planner~\cite{pisarchyk2020efficient}"
    Evidence: refs.bib:71-77 carries `note = {TODO: verify venue}`. Pisarchyk & Lee (arXiv:2001.03288) describe TFLite (mobile) planners; TFLM's `GreedyMemoryPlanner` is a separate implementation of the same greedy-by-size idea. Acceptable as "the greedy-by-size strategy described in", not as "uses".
    Severity: OVERSTATED + unresolved TODO in bib.
    Replace: "its `GreedyMemoryPlanner` follows the greedy-by-size strategy analysed by Pisarchyk and Lee~\cite{pisarchyk2020efficient}".

27. L81-83: "CMSIS-NN provides hand-optimised int8 kernels for Cortex-M"
    Evidence: refs.bib:16-21 cites the 2018 arXiv paper, which describes q7/q15 fixed-point kernels; the TFLite-compatible symmetric-int8 API came later. Minor.
    Severity: STYLE.
    Replace: "provides hand-optimised fixed-point (now TFLite-int8-compatible) kernels".

28. L87-89: "General deep learning compilers~\cite{chen2018tvm} and frameworks~\cite{paszke2019pytorch} target servers"
    Evidence: TVM explicitly targets mobile/embedded (and microTVM is cited two lines above).
    Severity: OVERSTATED.
    Replace: "target servers and mobile SoCs".

29. L84-86: "TinyEngine / MCUNet co-design the network and a code-generating runtime, and later extend it to on-device training" -- accurate. MicroNets L86-87 -- accurate. microTVM L83-84 -- accurate but refs.bib:92-98 carries `TODO: verify URL and year`.

30. L148-150: "The same int8 model exported to a TFLite flatbuffer and run under TFLM with its reference kernels and greedy planner, with identical calibration data."
    Evidence: MILESTONE_8.md:15-21: the flatbuffer is serialised from the *same quantized int8 IR* (same weights, scales, zero points), not merely the same calibration data -- a stronger statement than the paper makes. Also M8:111-131: TFLM output is bit-identical to mcugrad's C on mnist_cnn (10,000/10,000 logits) and differs by 1 LSB in 13/10,000 logits on cifar_mobilenet. Neither fact appears in the paper.
    Severity: UNDERSTATED / UNSUPPORTED omission.
    Replace: "The same quantized int8 graph (identical weights, scales and zero points) is serialised to a TFLite flatbuffer and run under TFLM with its reference kernels. On the host, TFLM's int8 logits are bit-identical to mcugrad's generated C on all 1,000 mnist_cnn images and differ by one LSB in 13 of 10,000 logits on cifar_mobilenet (argmax identical)."

## H. Experimental setup / measurement

31. L138-139: "RP2040 (dual Cortex-M0+, 264 KB SRAM, no hardware multiply-accumulate beyond 32-bit multiply)"
    Evidence: general. M0+ has a single-cycle 32x32->32 multiplier and no MLA/DSP instructions; the sentence is garbled.
    Severity: STYLE.
    Replace: "(dual Cortex-M0+, 264 KB SRAM, 32-bit multiply only, no multiply-accumulate or SIMD instructions)".

32. L150-151: "Latency is the median over $n$ inferences from the cycle counter"
    Evidence: firmware/README.md:50-51: RP2040 has no DWT; cycles are the 1 MHz timer x 125 (125-cycle granularity). ESP32-S3 uses ccount.
    Severity: STYLE.
    Replace: "from the Xtensa cycle counter on ESP32-S3 and from the 1 MHz system timer (x125, 125-cycle granularity) on RP2040, which has no DWT".

33. L151: "RAM and flash are read from the linker map"
    Evidence: firmware/README.md:95-96 and bench/collect_static.py: `.data+.bss` and `.text+.rodata` from `arm-none-eabi-size -A` of the ELF / linker symbols. Fine; say "from the ELF section sizes".

34. L143-144: "for \TrainMnistSgdSZeroEpochs\ epochs of SGD with momentum and a cosine schedule" -- bench/train.py:106-108 (momentum 0.9, cosine). Correct. Add lr 0.05, batch, seed 0 for reproducibility (STYLE).

35. L141-142 model description of mnist_cnn -- matches mcugrad/models.py:47-60. cifar_mobilenet "six depthwise-separable blocks" -- matches models.py:87. Correct.

## I. Abstract / conclusion / hype

36. L36-37 (abstract): "post-training int8 quantization keeps accuracy within one test image of fp32" -- quant.csv: 0.9870 vs 0.9869 (per-channel) -- true, 1 image. OK. But L265-266 "loses at most one test image to fp32" is true only for mnist_cnn; cifar int8 accuracy vs fp32 on the same subset has not been measured (quant.csv has no cifar rows; MILESTONE_6.md:113-116 warns the 0.829 vs 0.8334 numbers are different subsets).
    Severity: OVERSTATED (conclusion generalises).
    Replace: "On MNIST the int8 artifact loses one test image in 10,000 to fp32".

37. L38-39 (abstract): "the generated C matches the integer simulator bit for bit on every compared image" -- host_bitexact.csv: 0/1000, 0/200, 0/1000. TRUE.

38. L58-59: "how small can the whole pipeline be while matching, or beating, the deployed footprint of production runtimes?"
    Evidence: only host numbers exist (M8:138-150 explicitly says the 4.7x/5x host gap "is not a defensible speedup claim"); flash from the ELF is dominated by the 785 KB test set in `.rodata` (M7:90, size files), so the 818 KB "Flash" column in tables/ablations.tex and device_memory.tex is *not* the model's footprint.
    Severity: OVERSTATED / misleading table.
    Replace: state the question without "or beating", and split flash into model (`.text`+weights) vs embedded test set, or subtract `TESTSET_N*MODEL_INPUT_BYTES`. Currently mcugrad's mnist flash (837,448) is within 13 % of TFLM's (960,960, device_tflm_pending.csv) only because both carry the same 785 KB of test images.

39. L72-73: "so that host-side accuracy equals on-device accuracy by construction"
    Evidence: only host-vs-host is verified (host_bitexact.csv). "By construction" is an argument, not a measurement; device rows PENDING.
    Severity: OVERSTATED.
    Replace: "so that simulator accuracy equals the accuracy of the generated C (verified on the host; on-device confirmation pending)".

40. L74-75: "an apples-to-apples comparison with TFLM on two boards" (contribution bullet)
    Evidence: device.csv / device_tflm_pending.csv are entirely PENDING for latency; no board attached (M7:4, M8:8).
    Severity: UNSUPPORTED as a contribution.
    Replace: "a C99 code generator and a harness for an apples-to-apples comparison with TFLM on two boards (device measurements pending)".

41. L157 Table caption "On-device latency and accuracy (fusion and planner on)" and tab:ablations L245-252: the ablations table is generated from device.csv only and has no fusion-off / planner-off rows; ABLATIONS.md:38-42 states fusion-off is not even emittable (quantizer raises on bare conv2d). The text "disables fusion and the planner independently" describes an experiment that cannot currently be run for fusion.
    Severity: UNSUPPORTED.
    Replace: "Table~\ref{tab:ablations} will disable the planner (one buffer per tensor); a fusion-off binary cannot be emitted because the quantizer only accepts fused nodes, so fusion is ablated on arena size only (+60 % for both models, results/ABLATIONS.md)."

42. L41-42: "All numbers in this paper are generated from committed measurement CSVs" -- host_bitexact.tex / numbers.tex are stale relative to the CSVs (item 3), and the flash numbers include the test set (item 38). True in spirit after `make results`.

## J. refs.bib

43. `pisarchyk2020efficient` (refs.bib:71-77): `note = {TODO: verify venue}` must not ship. Paper is arXiv:2001.03288 (Jan 2020); it was presented at the MLSys 2020 On-Device Intelligence Workshop. I cannot confirm the exact workshop name from memory; safest is `@article{... journal={arXiv preprint arXiv:2001.03288}, year={2020}}`.
44. `microtvm` (refs.bib:92-98): `note = {TODO: verify URL and year}` must not ship; drop the note, keep the URL with an access date (`note={Accessed 2026-09}`).
45. `banbury2021micronets`: MLSys 2021 (Proceedings of Machine Learning and Systems 3) -- correct. Add pages 517--532.
46. `david2021tflm`: MLSys 2021, vol. 3, pp. 800--811, author list -- correct.
47. `chen2018tvm`: OSDI 18, pp. 578--594 -- correct.
48. `lai2018cmsisnn`: arXiv:1801.06601, 2018 -- correct.
49. `lin2020mcunet` (NeurIPS 33, 2020), `lin2021mcunetv2` (NeurIPS 34, 2021), `lin2022ondevice` (NeurIPS 35, 2022): authors/venues correct.
50. `jacob2018quantization`: CVPR 2018, pp. 2704--2713 -- correct.
51. `krishnamoorthi2018quantizing`: arXiv:1806.08342, 2018 -- correct.
52. `lecun1998gradient`: Proc. IEEE 86(11):2278--2324 -- correct.
53. `krizhevsky2009cifar`: Tech report, U. Toronto, 2009 -- correct.
54. `ioffe2015batchnorm`: ICML 2015, pp. 448--456 -- correct.
55. `paszke2019pytorch`: NeurIPS 32, 2019; `and others` truncates 21 authors -- IEEEtran tolerates it but list at least the first six per IEEE style. STYLE.
56. `howard2017mobilenets`: arXiv:1704.04861, 2017 -- correct; entry formatting differs from the rest (no spaces around `=`). STYLE.

## K. Small/consistency

57. L9 comment and paper/README.md promise "no numeric literals in main.tex"; L119 "uint8", L138-140 board specs are hand-typed, fine, but L36 "within one test image" is a hand-derived number (1 = 10,000 x 0.01 %). Acceptable; say "one image in 10,000".
58. tab:latency caption "and accuracy (fusion and planner on)" while tab:ablations is the on/off table -- fine, but device_latency.tex has no fp32 rows although schema allows `quant=fp32`; delete "Quant" column or state int8 only.
59. results/schema.md:44-46 says `hill_climb` is the emitted strategy; the paper never says which strategy the arena numbers in Sec. 5 use. Add "(hill-climb, the strategy codegen emits; all three coincide here)".

---

## Three things to change before submission

1. **Remove every stale PENDING statement about CIFAR-10 and the toolchains (items 1, 2, 4, 40).** The repo already contains a 40-epoch 83.34 % CIFAR-10 checkpoint, a 0/1000 host bit-exact result for it, cross-compiled RP2040 firmware with ELF sizes, and a host TFLM cross-check that is bit-identical on MNIST (item 30). The paper currently under-reports its own results while a reviewer with the repo will see the contradiction immediately. Then rerun `make results` so numbers.tex/host_bitexact.tex match the CSVs (item 3 -- the build is broken as committed).

2. **Fix the four factual errors in the method description (items 6, 11, 15, 17) and the overstatements around TFLM equivalence (items 7, 21, 22).** `uint8_t` arena, "uint8/int8 activations", "best-fit by lifetime", "expected int8 logits", "conv-BN-ReLU fusion", "layout selection per tensor" and "reproduces TFLM's planner" are each contradicted by one line of code; a careful reviewer will lose trust in the rest of the numbers.

3. **Stop the flash column from counting the embedded test set (item 38) and drop "or beating" until a board exists.** 785 KB of the 818 KB mnist "Flash" is `testset.c`; as printed, the memory table makes mcugrad and TFLM look comparable in flash when the real model+runtime footprint is ~52 KB vs ~176 KB (`.text` 36,404 + weights vs TFLM `.text` 139,180 + 13,296 `.tflite`, results/sizes/). Report model-only flash, keep the test set as a separate line, and remove the speedup framing from the introduction until device.csv has latency rows.
