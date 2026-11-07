# DEFENSE_BRIEF.md: how to defend the CODAI 2027 abstract, line by line

Written 2026-11-05 for the first author. Every number here is from `CLAIMS_LEDGER.md`; every
"we" is the project. Read Part 1 first, then Part 4 the night before the poster.

## Part 1. The paper in plain language

**What we built.** mcugrad is a small machine-learning framework plus a compiler, written from
scratch in Python. It trains a convolutional network on MNIST or CIFAR-10, converts the trained
network to 8-bit integers, plans where every intermediate buffer lives in memory, and writes one
C file. That C file needs no library, no operating system, no heap allocation and no floating
point; it is the only thing that goes onto a microcontroller. We ran it on two boards: a
Raspberry Pi Pico (RP2040, a 125 MHz Cortex-M0+ with no SIMD instructions) and an ESP32-S3
(240 MHz Xtensa LX7, which has SIMD).

**Why it matters.** Most microcontroller inference goes through TensorFlow Lite Micro (TFLM), an
interpreter: at run time it reads a model file and dispatches each layer to a kernel. The usual
chain is "train in PyTorch or Keras, convert to .tflite, run with TFLM", three codebases from three
teams. Nobody can check stage 2 against stage 1 inside that chain. Because mcugrad owns every
stage, each stage is tested against the one before it: the C against our integer simulator, the
simulator against the quantized graph, the quantized graph against the float graph, the float
graph after each compiler pass against the float graph before it, and finally the C against TFLM.

**What we found.** Our C agreed with TFLM on every predicted class but not on every raw output
value (logit). The cause was not a kernel. A `.tflite` file stores each scale (the number that
maps an 8-bit integer back to a real value) as a 32-bit float. TFLM derives its requantization
multiplier from those 32-bit values. Our Python quantizer held the scales in 64-bit precision and
derived the multiplier from those. The two multipliers differ in the last bits, and that is enough
to change an 8-bit output on a small fraction of images, and the predicted class on a few. The
test accuracy does not move, so an acceptance test that only checks "same class" or "same
accuracy" would never notice. The fix is one line: round every scale to float32 before deriving
anything. We did not discover the mechanism (a CMSIS-NN test-generator issue reported it); we
measured how often it matters, over 24 trained graphs.

**What we measured on the boards.** With the fix, the C produces byte-identical output to TFLM on
both boards (same hash over every output byte of every image). On the RP2040 our scalar C is
1.43x (MNIST) and 1.20x (CIFAR-10) faster than TFLM with Arm's CMSIS-NN kernels, with 15 KB
versus 93 KB of model-plus-runtime flash for MNIST and 24 KB versus 67 KB of peak RAM (29.4 KB
with TFLM's arena tightened). On the ESP32-S3, TFLM with Espressif's SIMD kernels is 2 to 4x
faster than our scalar C. We wrote the pass/fail claim down in the repository three days before
the first measurement; all 16 of its leg verdicts hold.

**What the abstract does not claim.** It does not claim the first bit-exact runtime, the first
code generator, or the discovery of the float32 rule. It does not claim to beat vendor SIMD
kernels. It does not cover residual networks on a board.

## Part 2. Every design choice, the reason, and the alternatives

| Choice | Why | Alternatives we rejected, and why |
|---|---|---|
| Core imports only the Python standard library (numpy only for dataset loading, under `mcugrad/data/`) | So the whole numeric path is readable and testable in one place; no hidden kernel changes under us between versions. | numpy everywhere (faster, but its BLAS choice changes reductions bit-for-bit between machines); PyTorch (would make the "train-to-C in one codebase" point moot). |
| fp32 training kernels in C via ctypes, each tested against the pure-Python path | Pure Python is too slow to train CIFAR-10; C kernels are, and the Python path is the oracle. | Training only in Python (days per run); numpy (see above). |
| Finite-difference gradient test for every operator, in float64, rtol 1e-3 / atol 1e-4 | Catches wrong backward passes with no reference framework in the loop. | Comparing against PyTorch gradients (forbidden by the project's no-torch rule, and it would import the thing we are replacing). |
| Graph IR with five passes (constant folding, BatchNorm folding, conv-bias-ReLU fusion, NHWC layout normalisation, dead-code elimination), each re-run against eager fp32 | These are the passes every MCU deployer applies; re-running the model after each pass shows which pass changed what (only the last floating-point bits, as reassociation must). | TVM or MLIR as the IR (brings a dependency and a compiler stack larger than the project); no IR, emit straight from modules (then fusion and planning have nothing to work on). |
| Post-training quantization (PTQ), not quantization-aware training (QAT) | PTQ is what TFLM users do by default, it keeps the trained weights fixed so the bit-exactness study has one variable, and it loses almost nothing here (MNIST 98.70% fp32 vs 98.69% int8 per-channel). | QAT (better accuracy on harder models, but adds a training variable to the exactness study). |
| TFLite's scheme exactly: asymmetric per-tensor int8 activations, symmetric per-channel weights, int32 biases at scale s_x*s_w,c, Q31 multiplier + shift with gemmlowp's rounding-doubling-high-multiply | Any other scheme makes a TFLM comparison meaningless; being bit-identical to the de-facto standard is the point. | Per-tensor weights (kept as an ablation: 98.71% on MNIST, within the confidence interval); power-of-two scales (simpler, no multiplier, but not what `.tflite` stores). |
| Calibration: global min/max over 512 training images | Simplest defensible choice; the study is about multiplier precision, not calibration quality. | Percentile or MSE-optimal clipping (better accuracy on harder models; orthogonal to our claims). |
| Round every scale to float32, then derive the multiplier in double | That is what TFLM does when it reads a `.tflite`, so it is the only way to be bit-identical. | Keep float64 (what we did first; it is not "wrong", it is a different integer program; see Part 4, Q8). |
| A bit-exact integer simulator in Python that implements exactly the arithmetic the C executes | Gives a host-side oracle for the C on thousands of images and for the fuzzer, and lets the scale study run without a board. | Only compare the C to TFLM (then a TFLM-side quirk and a C bug are indistinguishable). |
| Memory planner: liveness intervals, size-descending first-fit (TFLM's strategy) refined by a hill-climb in the style of TVM's USMP, stopping at the peak-liveness lower bound | Reaches the bound on every graph we have, so the arena is as small as any planner can make it for that graph. | TFLM's arena (4x our planned size plus 16 KB as shipped); no planner (arena 1.7x larger: 13,328 vs 7,840 B on MNIST). |
| One static arena, no malloc, no VLA, no libm, one exported symbol | Deterministic memory, no fragmentation, links on any bare-metal target, auditable with `size`. | Heap allocation (what interpreters do; peak RAM then depends on allocator behaviour). |
| Straight-line `model_run()` with compile-time shapes | The compiler can unroll and constant-fold; no dispatch, no shape checks at run time. | Generic kernels with runtime shapes (that is what TFLM's reference kernels are). |
| Plain scalar C kernels, no intrinsics | Portability across Arm and Xtensa and auditability. The cost is real: vendor SIMD wins on the ESP32-S3. | CMSIS-NN or ESP-NN calls from generated C (would make the output depend on vendor code and lose the "one file" property; a legitimate future option). |
| TFLM as the oracle on device, fed by our own `.tflite` writer | TFLM is what everyone compares to, and writing the flatbuffer ourselves keeps the same weights, scales and zero points on both sides, so a difference can only be arithmetic. | Running the official TFLite converter (needs TensorFlow, and its calibration would produce different scales, so bit-identity could not be tested at all). |
| Pre-registered four-leg claim committed before the first board capture, no averaging, one failing cell refutes | Stops us from choosing the metric after seeing the data. The CMSIS-NN comparison was deliberately left out of the claim and is "reported, not registered". | Report whatever looked best after measuring (what most papers do). |
| Flash attributed by linker map, not by `size` of the whole ELF | So SDK, C library and the embedded test set are charged to nobody, and runtimes are compared on model-plus-runtime only. | Whole-image size (would charge 40 KB of pico-sdk and 1 MB of test images equally to everyone and hide the difference). |
| Correctness leg decided by a hash over every output byte, not by accuracy | Accuracy hides single-image disagreements; the hash does not. | Top-1 accuracy equality (exactly the test the float32 finding shows is blind). |
| Two models, two boards | What we could train, export and measure with the boards we own in the time we had. | More boards (RISC-V would be the obvious third; see NEXT_PAPER_NOTE.md). |

## Part 3. Background you need, one source each

All sources below are in `../refs.bib` and were verified to exist on 2026-11-05.

| Topic | What to know | Source |
|---|---|---|
| Integer-only inference and the requantization multiplier | Why y = s_x*s_w/s_y * acc works, what a zero point is, why biases are int32 at scale s_x*s_w, and the Q31 multiplier-plus-shift encoding. | Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference", CVPR 2018 (`jacob2018quantization`). |
| The rounding-doubling-high-multiply | The exact fixed-point operation TFLM and CMSIS-NN use to apply the multiplier; the code comments are the specification. | gemmlowp, `fixedpoint/fixedpoint.h` and `doc/quantization.md` (`gemmlowp`). |
| The TFLite 8-bit quantization specification | Which tensors are symmetric or asymmetric, per-tensor or per-channel; that scales are stored as float32; that bit-exactness across implementations is not promised. | LiteRT 8-bit quantization spec (`tflitequantspec`). |
| TFLite Micro's design | Interpreter, op resolver, arena, why it costs flash and RAM. | David et al., "TensorFlow Lite Micro", MLSys 2021 (`david2021tflm`). |
| CMSIS-NN and what it does on an M0+ | The optimised kernels use DSP/SIMD extensions (M4/M7/M33/M55); on an M0+ there is no such path, so the kernels are generic C. | Lai et al., "CMSIS-NN", 2018 (`lai2018cmsisnn`). |
| Code generation versus interpretation on MCUs | The interpreter-overhead argument, with numbers. | Lin et al., "MCUNet", NeurIPS 2020 (`lin2020mcunet`); microTVM AOT (`liu2022microtvmaot`). |
| Memory planning for activations | Liveness intervals, first-fit, and why the peak-liveness sum is a lower bound. | Pisarchyk and Lee, "Efficient memory management for deep neural net inference", 2020 (`pisarchyk2020efficient`); the bound: Buchsbaum et al. 2003 (`buchsbaum2003opt`). |
| Differential testing and fuzzing of compilers | Two implementations of one spec are each other's oracle; random programs find bugs. | Yang et al., Csmith, PLDI 2011 (`yang2011csmith`); Liu et al., NNSmith, ASPLOS 2023 (`liu2023nnsmith`). |
| How to report a benchmark honestly | Medians versus means, warm-up, what to disclose. | Hoefler and Belli, "Scientific benchmarking of parallel computing systems", SC 2015 (`hoefler2015scientific`); MLPerf Tiny (`banbury2021mlperftiny`). |
| Floating-point rounding | Rounding a float64 to float32 changes the value by up to about 2^-24 relative; that moves a 31-bit multiplier by on the order of 2^7 units in the last place, which is why 99% of multipliers change. | The gemmlowp quantization document covers the fixed-point side; for IEEE 754 itself use any standard text and verify the reference yourself before citing it (none is in `refs.bib`). |
| Autograd from scratch | How a tape records operations and backward() replays it. | Karpathy's micrograd (`karpathy2020micrograd`). |

## Part 4. The 30 hardest questions, with short honest answers

**Novelty and positioning**

1. *Why another MCU compiler when TFLM and TinyEngine exist?*
   Not for speed or size, though we get both on the M0+. The reason is testability: owning the
   chain from training to C lets each stage be checked against the previous one, and one of those
   checks found a disagreement with TFLM that the standard "same accuracy" acceptance test misses.
   TFLM and TinyEngine cannot run that check because they do not own the training side.

2. *Isn't the float32-scale rule just "do what the TFLite converter does"?*
   Yes. We do not claim the rule as a discovery; a CMSIS-NN test-generator issue reported the same
   mechanism in September 2026. What we add is a measurement: how often it changes multipliers
   (99.0%), logits (17 of 24 trained graphs) and classes (2 of 10,000 images on the deployed
   MobileNet), and the fact that accuracy does not move, so it is invisible to the usual test.

3. *Is a differential check at every stage new?*
   No. Differential testing is standard (Csmith, NNSmith). The abstract does not say "new"; it
   says it is what one codebase buys you.

4. *What is the delta over nanoglia, which claims bit-exactness with TFLite on the same boards?*
   nanoglia is an interpreter in Rust that runs `.tflite` files; it does not train, does not
   generate code, and reports no scale-precision study. We did not cite it in one page; the full
   paper will.

5. *What about TinyGen (CC 2026) and the CODAI 2025 C generator by Liu et al.?*
   Same genre (runtime-free code generation). Neither reports a bit-exactness analysis against
   TFLM or a float32/float64 study as far as we could see. We have not read both in full yet; that
   is an open item before the full paper.

**The bit-exactness claim**

6. *Who produced the `.tflite` TFLM ran? If you wrote it, what does identity prove?*
   Our own hand-encoded flatbuffer writer, with the same weights, scales and zero points as our C.
   So the test checks that TFLM's kernels and requantization produce the same integers as ours
   from the same quantized graph. It does not test our quantizer against TFLite's converter. The
   abstract says so: "the TFLite converter is not in the loop".

7. *What exactly is compared, on how many inputs?*
   On the host, every logit on 1,000 MNIST and 1,000 CIFAR-10 images against our simulator, and
   every logit on 1,000 MNIST and 400 CIFAR-10 images against TFLM's reference kernels. On each
   board, an FNV-1a hash over every output byte of every image in the embedded test set (1,000
   MNIST, 400 CIFAR-10), compared across mcugrad, TFLM with vendor kernels and TFLM with reference
   kernels. The hashes match (600e5883 for MNIST, 5c4dc2f0 for CIFAR-10). Intermediate tensors are
   compared on the host only.

8. *Float64 scales are more precise. Why call float32 the "contract"?*
   Because the file format stores float32, so every `.tflite` consumer derives from float32. A
   runtime that derives from float64 is not wrong, it is a different integer program; it will
   disagree with every TFLite consumer on some images. "Contract" means "the convention you must
   match to agree", not "the better choice". The abstract says "how far the two choices diverge".

9. *Does rounding the scale to float32 also affect the bias scale and zero points?*
   Biases are int32 at scale s_x*s_w,c computed from the rounded scales; zero points are integers
   and do not change (0 of them differed in the study). In the 24 trained graphs, 0 weights and 2
   biases differed; everything else was in the multipliers.

10. *What precision is the derivation itself in, and in what order?*
    Scales are rounded to float32; M_c = s_x*s_w,c/s_y is then computed in double; then a
    frexp-style decomposition to a Q31 mantissa and a shift, as TFLM's per-channel
    QuantizeMultiplier does, with the mantissa-equals-2^31 case folded into the shift. The
    abstract says "round every scale to float32, then derive the multiplier in double, as TFLM
    does"; `mcugrad/quant/quantize.py` is the full specification.

11. *Why is 99.0% of multipliers changed not surprising, and what is the informative number?*
    A relative change of about 2^-24 in a scale moves a 31-bit mantissa by on the order of 2^7
    units, so almost every multiplier changes. The informative numbers are downstream: 17 of 24
    graphs with at least one differing logit, 0.44% of trained-model test images with a differing
    logit, and 6 class flips over 240,000 images.

12. *"2 change class at unchanged accuracy": one right-to-wrong and one wrong-to-right, or both wrong-to-wrong?*
    We do not know. `results/scale_rounding.csv` records accuracy under both derivations (83.08%
    both) and the flip count, not the direction of each flip. It is a one-line addition to the
    script for the full paper.

13. *Do the unfused captures match TFLM too?*
    No, and the abstract says "all fused captures". The unfused mcugrad graph has extra
    requantization steps, so it is a different integer program with a different hash (b4e89f46);
    its accuracy is 83.00% versus 83.25%. TFLM runs the fused graph.

14. *The fuzzer compares your emitter against your own simulator. What can it not catch?*
    Anything they share: the quantizer and the multiplier derivation. It catches emitter bugs
    (indexing, padding, layout, saturation) over 989 random graphs and 7,912 inputs. The class of
    bug in Section 3 is exactly what it cannot catch, which is why TFLM is the second oracle, and
    why the abstract says TFLM "checks the integer program, not the quantizer".

15. *Why did 11 of 1,000 fuzzed graphs not compile?*
    They were rejected before compilation by the generator's own validity checks (the fuzz note
    records "ok 989, rejected 11"); earlier in development the same fuzzer found and we fixed real
    compile failures and quantizer crashes. Say "rejected", not "failed to compile".

**The speed and footprint claims**

16. *CMSIS-NN has no SIMD path on a Cortex-M0+. Isn't beating it meaningless?*
    It is a weaker baseline than CMSIS-NN on an M4 or M55, and the abstract says "no SIMD path on
    the M0+". What the comparison shows is that on an in-order core without SIMD, removing the
    interpreter and dispatching straight-line code with compile-time shapes beats Arm's generic
    kernels inside TFLM, even though that build uses the second core for part of the work. It
    shows nothing about SIMD cores, and the ESP32-S3 shows the opposite result.

17. *Why does the TFLM CMSIS-NN build lose while using two cores?*
    pico-tflmicro's CMSIS-NN matrix-multiply kernel offloads to the second core (its
    `TF_LITE_PICO_MULTICORE` flag is on unconditionally), which helps the 1x1 and some general
    convolutions. The interpreter's per-op dispatch, the generic (non-SIMD) kernels and the
    runtime shape handling cost more than the second core recovers on these small models. We have
    not separated the two effects; tflmc (TFLM kernels without the interpreter) would be the right
    control and we have not run it.

18. *Where is the single-core CMSIS-NN number?*
    We do not have one; the flag is compiled in unconditionally in pico-tflmicro. Our registered
    latency leg is against TFLM's reference kernels (single-core), which we beat by 3.94x and
    3.28x.

19. *Is the registered claim the same as the headline?*
    No. The registered claim is: lower latency than TFLM's reference kernels, lower peak RAM and
    flash than TFLM with either kernel set, identical output. All 16 leg verdicts hold. The
    CMSIS-NN comparison is "reported, not registered", and the abstract says so.

20. *onnx2c in soft float on an M0+ is a strawman.*
    Agreed, as an int8 competitor. It is in the table as the only other code generator we could
    run on both boards and as a float32 reference point, which is what the abstract calls it. On
    the ESP32-S3, where the LX7 has an FPU, onnx2c's float build beats our scalar int8 C on
    CIFAR-10 (0.85x), which we report.

21. *Why is onnx2c's accuracy exactly the same as the int8 models' (98.20%, 83.25%)?*
    onnx2c compiles the QDQ (quantize-dequantize) form of the same quantized graph, so it runs the
    same int8 weights and activation ranges in float arithmetic; on the RP2040 that reproduces the
    same predictions. On the ESP32-S3 its output differs (fused multiply-add) and it scores
    83.50%; its output hash also differs between boards, which int8 output does not.

22. *Why is onnx2c's CIFAR-10 flash only 65 KB if it is float32?*
    The linker map attributes 46,336 B of model constants to onnx2c against our 46,712 B: the QDQ
    graph keeps int8 weight initializers and dequantizes at run time. Its runtime code is larger
    (20,136 vs 15,320 B) and its RAM is 6x ours (204 vs 32 KB peak).

23. *TFLM's RAM is reported with the shipped arena. Isn't that unfair?*
    The shipped arena was 4x our planned arena plus 16 KB, so Table 1 now prints both: the
    shipped figure and, in parentheses, the arena tightened to what TFLM reports using (29.4 and
    59.2 KB on the RP2040 against our 24 and 32 KB). The tightened figure is arithmetic on the
    logs, not a new measurement; the RAM leg holds in all 4 cells either way, by at least 6.8%
    (ESP32-S3 MNIST is the closest).

24. *What are the protocol details: clock, flags, runs, variance?*
    RP2040 at 125 MHz, ESP32-S3 at 240 MHz; `-O3 -DNDEBUG` on the RP2040 for every runtime; the
    latency is the median over five passes of each pass's per-image median after one warm-up
    image; run-to-run spread 0.0% for the mcugrad captures. TFLM's input copy is inside the timed
    region. Timing uses the RP2040's 1 MHz 64-bit timer (the M0+ has no cycle counter) and the
    ESP32-S3's `esp_timer`.

25. *What is wrong with the ESP32-S3 TFLM reference-kernel number, and why is it not on the page?*
    Those images were built from cached ESP-IDF configurations with assertions on, so TFLM's
    reference kernels bounds-checked every element; the ratios (10.07x, 8.61x) are upper bounds,
    not like-for-like. The abstract therefore quotes no ESP32-S3 reference-kernel ratio. The
    recapture recipe is in GATE_STATUS.md.

**Scope and limits**

26. *Why only two models and two boards?*
    Time and hardware. Two trained architectures (a small CNN and a MobileNet-v1-shaped network)
    were enough to see the finding; a ResNet-8 is in the scale study because it has a residual
    add, but its add has no TFLM check yet, so it is not on a board. A RISC-V board is the obvious
    next target.

27. *Why 400 CIFAR-10 images on the device but 1,000 on the host?*
    Flash. Each CIFAR-10 image is 3,072 bytes; 400 of them fill the budget we left for the test
    set on both boards after the firmware. The host checks use 1,000.

28. *Can anyone verify "committed three days before the first board capture"?*
    In the named version and the repository, yes: commit 34bd0a7 (2026-10-10, `docs/SPEC.md`)
    against the first capture logs dated 2026-10-13. The anonymised version cannot name the
    repository.

29. *Where is the artifact?*
    The named abstract does not link one yet; whether to publish the repository is the author's
    decision before submission. Every number regenerates from `results/*.csv` by
    `bench/make_tables.py`; the ledger lists the file and commit for each.

30. *What did AI tools do, and what did you do?*
    Claude (Anthropic) was used for code, experiment orchestration and drafting under my
    direction, and the abstract says so. The design decisions in Part 2, the measurements on the
    boards, and every claim in this brief are mine to defend; if I cannot explain a line of the
    generated C or a number in the table, that is my gap, not the tool's.

## Part 5. Weaknesses, stated plainly

- The speedup in the abstract is over a baseline without SIMD. On the board with vendor SIMD
  kernels we lose by 2 to 4x. (The title no longer leads with it.)
- The bit-identity test does not include the TFLite converter; it checks arithmetic given our own
  quantized graph.
- The fuzzer's oracle shares the quantizer with the thing under test.
- The float32-scale mechanism was reported elsewhere first; our contribution is the measurement,
  and the measured effect is small (0.44% of images, 6 class flips in 240,000).
- The direction of the class flips is not recorded.
- The ESP32-S3 reference-kernel latency was captured with assertions on, and TFLM's arena was
  not right-sized on the boards; both are disclosed, neither is fixed by a new measurement.
- The CMSIS-NN build's second-core use is not separated from interpreter overhead; tflmc would be
  the right control and was not run.
- Two models, two boards, no residual network on a board.
- No public artifact link yet.
