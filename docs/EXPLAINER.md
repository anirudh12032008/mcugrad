# mcugrad, explained from zero to expert

A companion to `paper/main.tex` ("mcugrad: A Verifiable Train-to-C99 Pipeline for Int8 CNNs on
Microcontrollers, and the Scale-Precision Rule for Cross-Runtime Bit-Exactness"). Every concept,
component, result and design decision below is given twice: **Simple** (what you would tell a
friend or a manager) and **Advanced** (what an expert or a hostile reviewer would want). Read the
Simple lines end to end first; come back for the Advanced lines when you need to defend a number.

Every number in this document comes from `paper/tables/numbers.tex` (the macros
`bench/make_tables.py` generates from `results/*.csv`), from `paper/tables/*.tex`, or from a
committed file under `results/`. Nothing is estimated. Where a value is not measured yet it says
PENDING, and the reason is stated.

## Two markers used throughout

- **[R]** after a number means: *current as of 2026-10-04; regenerated from `paper/tables/numbers.tex` and
  `results/*.csv`; may change if a measurement is re-run.* This applies to every flash and RAM size, every
  QEMU emulation instruction count and ratio, and the best-minus-final bound. Every training run (MNIST,
  the three CIFAR-10 seeds, ResNet-8) is complete and final. The scale-rounding numbers (`ScaleRnd*` macros)
  are final and stable and carry no marker. Volatile numbers carry an invisible
  `<!-- macro:NAME -->VALUE` annotation, and `python3 bench/check_doc_numbers.py` (`make check-docs`, part of
  `make lint`) fails if VALUE differs from `numbers.tex`.
- **PENDING** means no committed measurement supports the cell. Two families: **PENDING DEVICE**
  (needs a physical RP2040 or ESP32-S3; none was attached to the measurement host) and
  **PENDING (run in progress)** (a training run that has not logged its planned number of epochs;
  `bench/make_tables.py::run_complete` refuses to emit a macro until it has; no run is in that state now).

A note the campaign owner asked to be attached to every mention of the `cifar10-sgd-s1`,
`cifar10-sgd-s2` and `cifar10_resnet-sgd-s0` runs: **each was resumed after a host reboot,
with the optimizer (momentum) state reset** (seeds 1 and 2 once; ResNet-8 twice, per the paper footnote). `bench/train.py --resume` reloads the best-val `.mcg`
checkpoint, replays the augmentation RNG, and restarts SGD momentum from zero because optimizer
state is not checkpointed; it records `resumed_at_epoch`, `from_checkpoint_epoch` and
`optimizer_state: "reset"` in the run's header metadata (`tests/test_train_resume.py` covers it).
Their final numbers should be read with that caveat.

---

# 0. How to use this document, and the three pitches

**Simple:** If you have five minutes, read Section 0 and Section 3. If you have an hour, read
Sections 1 to 4. If you are about to present or be questioned, read Sections 6 and 9 the night
before. The Glossary (Section 8) is for looking up any word you do not recognise.

**Advanced:** Sections map onto the paper like this: Section 1 = Introduction background;
Section 2 = Sec. III "mcugrad" and Sec. IV "Experimental Setup"; Section 3 = Sec. V-A "Scale
precision and cross-runtime bit-exactness" (Table `tab:scale`); Section 4 = Sec. V-B to V-E (Tables
`tab:quant`, `tab:device`, `tab:ablations`, and the emulation section); Section 5 = Sec. II "Related
Work"; Section 6 = Sec. VI "Limitations and Threats to Validity" plus `paper/notes/REVIEW.md`;
Section 7 = the "Artifact" paragraph and `results/MILESTONE_*.md`.

## 0.1 The 30-second pitch (verbatim)

> mcugrad is a from-scratch deep-learning framework plus an ahead-of-time compiler. You train a
> small CNN in pure Python, and it emits one C99 file that runs the int8 model on a four-dollar
> microcontroller with no runtime library, no malloc, no floating point. Because every stage is
> checked against the previous one, the final check against TensorFlow Lite Micro caught a real
> portability hazard: if you derive the integer requantization multipliers from float64 scales
> instead of the float32 scales a `.tflite` file stores, 99.1% of the multipliers come out different
> by about one part in ten million, and on a CIFAR-10 MobileNet that flips int8 logits on 32 of
> 10,000 test images and the predicted class on 2, while accuracy stays identical. Round every scale
> to float32 first and the generated C agrees with TFLM on every logit of every image. As a bonus,
> the generated code needs 52 KB of flash on the RP2040 against 172 KB for TFLM.

## 0.2 The 2-minute pitch (verbatim)

> Running neural networks on microcontrollers usually means chaining three codebases: a training
> framework, a converter, and an interpreter runtime such as TensorFlow Lite Micro. Each has its
> own numerics, and nobody owns the whole chain. mcugrad puts the whole chain, training included,
> into one stdlib-only Python package with a small C kernel library. Tensors and autograd are
> checked by finite differences in float64. The traced graph IR is re-executed after each
> optimization pass against eager execution. The int8 quantizer is paired with a bit-exact
> simulator that implements exactly the integer arithmetic the generated C uses. The generated C
> is compared byte for byte with that simulator, and then with TFLM running the same int8 graph
> exported to a hand-written TFLite flatbuffer.
>
> That last comparison is where the paper's main result came from. The first host run agreed with
> TFLM on every predicted class but disagreed on 13 of 10,000 int8 logits. Dumping every
> intermediate tensor from both runtimes located the cause: not a kernel, but the requantization
> multiplier. mcugrad derived it from float64 calibration scales; TFLM re-derives it at Prepare()
> time from the float32 scales stored in the flatbuffer. We then measured how much this matters
> across 26 graphs and 98,000 images: 99.1% of multipliers in trained models differ, each by at most
> 1.2e-7 relative. That changes an output only when a product lands within that distance of a
> rounding boundary, which is rare per activation but common per image: 32 of 10,000 CIFAR-10
> images get a different logit, 2 change class, and accuracy does not move at all. So argmax
> agreement, the usual acceptance test for a port, hides the divergence. The rule that removes it:
> round every scale to float32 before deriving any multiplier. After adopting it, TFLM and the
> generated C agree on every logit of every image of both models.
>
> The footprint numbers say what you would expect of code generation versus an interpreter: on the
> RP2040 the MNIST model needs 52 KB of model-only flash against 172 KB for TFLM with CMSIS-NN and
> 149 KB for TFLM with reference kernels; static RAM is 23 KB against 65 KB. Against onnx2c, another
> code generator, flash is similar but RAM is 23 KB against 95 KB, because onnx2c had to fall back
> to float arithmetic for this graph. Under QEMU the generated code retires <!-- macro:EmuArmRatioCifarMobilenet -->3.05 to <!-- macro:EmuArmRatioMnistCnn -->3.64 times fewer
> instructions than TFLM with reference kernels on ARMv6-M (the paper's headline; on Xtensa the ratio is
> <!-- macro:EmuXtRatioCifarMobilenet -->7.49 to <!-- macro:EmuXtRatioMnistCnn -->8.41, but that image is built `-O2` against `-O3` on ARM and the
> gap is unexplained, so it stays out of the headline), with logits byte-identical to the host build; those
> are instruction counts, not latency. No board was available, so every on-device latency cell is
> pending.

## 0.3 The 10-minute pitch (verbatim)

> **The setting.** A microcontroller like the RP2040 has 264 KB of RAM, 2 MB of flash, a 32-bit
> integer core with no floating-point unit, no divide instruction and no SIMD. The standard way to
> run a neural network on it is TensorFlow Lite for Microcontrollers: you train in TensorFlow,
> convert to a `.tflite` flatbuffer, and an interpreter on the device parses that file, dispatches
> kernels from a registry, and plans tensor memory at initialization. The interpreter costs flash,
> RAM and cycles; the MCUNet authors attribute up to 65% of peak memory and 22% of latency to it.
> Per-model code generation with a static memory plan is the established alternative: uTensor,
> TinyEngine, DORY, EON, onnx2c, Deeploy, MicroFlow and microTVM's AOT executor all do it. Every one
> of them consumes a model from an external framework, so the chain from gradient to C spans
> several codebases with independent numerics.
>
> **What mcugrad is.** One stdlib-only Python package plus a small C kernel library that covers the
> whole path: Tensor and reverse-mode autograd over flat `array('f')` buffers; fp32 C training
> kernels through ctypes; a `.mcg` weight format; a tracer that turns a trained module into an SSA
> graph IR; five passes (constant folding, BatchNorm folding, conv-bias-ReLU fusion, NHWC layout
> normalization, dead-code elimination); a liveness-based memory planner (size-descending first-fit
> refined by a hill-climb that stops at the LOAD lower bound); post-training int8 quantization in
> TFLite's scheme (asymmetric per-tensor activations, symmetric per-channel weights, int32 biases,
> Q31 multiplier plus shift, gemmlowp rounding); a bit-exact int8 simulator; and an emitter that
> writes one C99 file with `static const` weights, one static `int8_t` arena at the planner's
> offsets, and a straight-line `model_run()`. It includes only `stdint.h` and `stddef.h`, has no
> malloc, no VLA, never links libm, exports one symbol, and builds warning-free under
> `-std=c99 -Wall -Wextra -pedantic -Werror -ffreestanding -nostdlib` with Apple clang,
> arm-none-eabi-gcc and xtensa-esp32s3-elf-gcc. None of these components is new. What the single
> codebase buys is a differential oracle at every stage: finite differences check gradients; a
> reference interpreter checks each pass against eager fp32; the simulator checks the C; TFLM checks
> the simulator.
>
> **The main finding.** The TFLM check is done by a hand-encoded TFLite flatbuffer exporter (no
> TensorFlow dependency) that serializes the same int8 graph, same weights, scales and zero
> points. Host TFLM and the generated C agreed on every argmax of `cifar_mobilenet` but differed on
> 13 of 10,000 logits by one LSB. Per-node dumps of both runtimes showed the first divergence in a
> plain CONV_2D, on one image in the very first operator, so no kernel was suspect. The int32
> accumulators were identical; the requantization multipliers were not. mcugrad computed
> `quantize_multiplier(s_x * s_w[c] / s_y)` from float64 scales; TFLM computes the same expression
> from the float32 scales in the flatbuffer. On the actual differing element, the multiplier was
> 1092331821 versus 1092331835, 14 counts out of 2^31, and the product landed at 6463.499949 versus
> 6463.500032: the double-rounding path rounded it to 50 on one side and 51 on the other. Rewriting
> only the multiplier arrays with TFLM's values, and nothing else, made all 10,000 logits and all 15
> intermediate tensors identical. The fix is one helper, `_f32()`, applied where scales are created.
>
> We then measured the phenomenon rather than just fixing it. `bench/bench_scale_rounding.py`
> quantizes each checkpoint twice from the same calibration ranges, float64 and float32 scales,
> diffs the two int8 graphs and runs both through the bit-exact simulator. Over 26 graphs (four
> trained checkpoints fused and unfused, 18 untrained controls) and 98,000 images: 0 biases, 0 zero
> points and 2 int8 weights differ; 13,860 of 17,564 multipliers differ (78.9%), 99.1% in the trained
> graphs, each by at most 1.3e-7 relative. 19 of 26 graphs produce at least one differing logit; 236
> images (0.24%) differ, by at most 2 LSB; 4 images change class. On the trained CIFAR-10 MobileNet:
> 32 of 10,000 images, 52 logits, 2 class flips, identical accuracy. Unfused, three times the
> requantization steps, 133 images. The deployed MNIST model had all 34 multipliers differ yet zero
> logits, while seeds 1 and 2 of the same recipe differ on 3 and 1 images, so the earlier MNIST
> agreement with TFLM was luck, not construction. Two conclusions: argmax agreement hides the
> divergence, and the fix is a rule, not a kernel change. The rule covers TFLite's double-rounding
> requantization scheme only.
>
> **Everything else, briefly.** Training: MNIST 98.70% at 5 epochs; the 5-epoch recipe is not
> seed-robust (3 seeds: 98.21 +/- 2.26%, seed 1 under-converged), the 10-epoch recipe is (5 seeds:
> 98.64 +/- 0.45%). CIFAR-10 MobileNet 83.34% at 40 epochs, 42.3 h on one core, adequate for a
> verification vehicle and not offered as a training framework. IR passes: the trace is bit-identical
> to eager; BN folding and fusion change last bits only (max relative logit error 7.2e-4 and 1.4e-4);
> argmax agreement 1000/1000 and 100/100 at every stage. Planner: all three strategies reach the LOAD
> bound on all three graphs including the residual one, so the meaningful ablation is planner on
> versus off: 41.2%, 69.3% and 57.2% arena savings. Quantization: int8 within 0.22 pp of fp32 on
> MNIST and 0.73 pp on CIFAR-10, the 95% binomial half-widths; per-channel versus per-tensor is not
> resolvable at n = 10,000 and is smaller than seed spread. Host bit-exactness: 0 mismatches on every
> emitted image, fused and unfused. Footprint on RP2040: 52 vs 172 KB flash, 23 vs 65 KB RAM against
> TFLM; against onnx2c flash is close (56 KB) but RAM is 95 KB because it runs float32 convolutions on
> weights dequantized into RAM. Fusion off costs +60% arena and 0.10 / 0.20 pp accuracy. QEMU
> emulation: logits byte-identical to the host on ARMv6-M and Xtensa for all 12 runs; <!-- macro:EmuArmRatioMnistCnn -->3.64x / <!-- macro:EmuArmRatioCifarMobilenet -->3.05x
> fewer instructions than TFLM-reference on ARMv6-M, <!-- macro:EmuXtRatioMnistCnn -->8.41x / <!-- macro:EmuXtRatioCifarMobilenet -->7.49x on Xtensa (`-O2` vs `-O3`, caveated); not latency, not
> comparable across ISAs. Every device latency cell is pending a board.

---

# 1. The problem in one page

## 1.1 What a microcontroller is

**Simple:** A microcontroller (MCU) is a complete tiny computer on one chip: processor, a little
memory, and pins to talk to sensors. Think of the chip inside a microwave or a smart light bulb. The
two used here cost a few dollars: the RP2040 (the Raspberry Pi Pico chip) and the ESP32-S3.

**Advanced:** RP2040: dual Cortex-M0+ (ARMv6-M), 264 KB SRAM, 2 MB flash on the Pico (executed in
place through a 16 KB XIP cache), 32-bit multiply only, no hardware divide, no SIMD, no
floating-point unit, no DWT cycle counter (cycles are derived from the 1 MHz timer x 125, so 125-cycle
granularity). ESP32-S3: dual Xtensa LX7 at 240 MHz, 512 KB SRAM, ESP-IDF toolchain, `RSR CCOUNT`
cycle counter, a PIE/SIMD extension that ESP-NN uses (mcugrad does not). Both are far below a phone
in every dimension, which is why every byte of flash and RAM in the results matters.

## 1.2 Why run neural nets on one

**Simple:** Because sending raw sensor data to the cloud costs power, bandwidth, latency and privacy.
If a $4 chip can decide "that was a wake word" or "that is a cat" on its own, the device can run for
months on a battery and never phone home.

**Advanced:** This is the TinyML setting formalised by MLPerf Tiny (keyword spotting, visual wake
words, CIFAR-10 image classification with ResNet-8, anomaly detection). Models are tens of thousands
of parameters, inference runs in milliseconds to seconds, and the binding constraints are SRAM for
activations, flash for weights plus code, and cycles. mcugrad uses MNIST and CIFAR-10 CNNs of 9,122
and 38,602 parameters, and the MLPerf Tiny ResNet-8 topology (78,042 parameters) for planner and
compiler coverage.

## 1.3 What int8 quantization is

**Simple:** A trained network stores its numbers as 32-bit floats. Quantization stores them as
8-bit integers instead: four times smaller, and the MCU can do integer arithmetic much faster than
floating point (it may not even have a float unit). You lose a little precision, usually almost no
accuracy. It is like recording a photo with 256 shades per channel instead of millions.

**Advanced:** Each real tensor value `r` is represented as `q` with `r ~= scale * (q - zero_point)`.
mcugrad follows TFLite's 8-bit scheme: activations asymmetric per-tensor int8 (scale and zero point
per tensor, zero point in [-128, 127]); weights symmetric per-output-channel int8 (zero point 0,
range [-127, 127]); biases int32 at scale `s_x * s_w[c]`; accumulation in int32; requantization to
the output scale by a fixed-point multiplier `M = s_x * s_w[c] / s_y` encoded as a Q31 integer plus a
shift and applied with gemmlowp's saturating rounding doubling high multiply and rounding divide by a
power of two. Section 2.9 has the formulas.

## 1.4 What TFLM is and why interpreters cost memory

**Simple:** TensorFlow Lite for Microcontrollers (TFLM) is Google's standard way to run models on
MCUs. It is an *interpreter*: the model is a data file, and a program on the chip reads that file
and works out at run time which operation to do next. That program, its table of every operation it
might need, and the bookkeeping for tensors all take up flash and RAM even though a given model only
ever uses a handful of operations.

**Advanced:** TFLM parses a flatbuffer at start-up, resolves each operator through a
`MicroMutableOpResolver`, runs each kernel's `Prepare()` (which is where requantization multipliers
are re-derived from the stored float32 scales), and plans the tensor arena once at
`AllocateTensors()` with a size-descending first-fit `GreedyMemoryPlanner`. The arena holds
activations plus per-tensor metadata, so its size is not a like-for-like planner comparison (host
`arena_used_bytes()` 10,368 B for `mnist_cnn` against mcugrad's 7,840 B arena). In the paper's RP2040
build, TFLM's `.text` is 136 KB against 36 KB for the straight-line C [R], and its model-only flash
is 172 KB (CMSIS-NN) or 149 KB (reference kernels) against 52 KB [R]. Published interpreter-overhead
figures: MCUNet up to 65% of peak memory and 22% latency; EON 25-55% SRAM and about 35% flash;
MLonMCU 15-30 kB ROM saved by tflmc.

## 1.5 What "code generation" means

**Simple:** Instead of shipping a generic program that reads a model file, you generate a program
specific to this one model: "call conv on these bytes, then pool, then conv, then the classifier."
No file parsing, no lookup tables, no run-time planning. Like printing the exact directions for one
trip instead of shipping a full atlas.

**Advanced:** Ahead-of-time (AOT) compilation of the graph to straight-line C with compile-time
shapes, `static const` weights in flash, and a single static arena whose offsets the planner fixed
at compile time. mcugrad's `model.c` contains the kernels it uses (pasted from `mg_int8.{h,c}`, made
`static`, unused ones dropped), the arena, the constant arrays `w_<i>`, `b_<i>`, `mult_<i>`,
`shift_<i>`, one `static void op_<i>_<op>()` per node, and `model_run(const int8_t*, int8_t*)`.
The same artifact shape is produced by uTensor, TinyEngine, DORY, EON, onnx2c, Deeploy, MicroFlow
and microTVM AOT; mcugrad differs in also owning the training side.

## 1.6 Why "bit-exact" matters

**Simple:** Two programs that are supposed to be the same model should give exactly the same
answer, not "close enough". If they differ by one unit in the last place on some inputs, you cannot
tell a real bug from noise, you cannot certify the deployed model against the one you tested, and
the predicted class can silently flip on a few inputs.

**Advanced:** In integer inference there is no rounding noise to hide behind: two implementations
of the same integer program must agree exactly or one of them is a different program. mcugrad
defines bit-exactness in a chain: generated C equals the int8 simulator byte for byte
(`results/host_bitexact.csv`, 0 mismatches on 1,000 + 1,000 + 200 + 1,000 + 1,000 images), the
simulator equals TFLM on every int8 logit of every emitted image (14,000 logits across both models
after the fix), and QEMU runs on ARMv6-M and Xtensa equal the host build on every image (12 runs).
Tolerance checks miss whole fault classes here: the multiplier bug moved logits by one LSB on 0.3% of
images and left accuracy identical, so it would have passed any accuracy-based acceptance test.

---

# 2. What mcugrad is, stage by stage

## 2.1 Tensor and autograd

**Simple:** A Tensor is a box of numbers with a shape. Autograd is the bookkeeping that remembers
every operation you did, so that after you compute the loss it can walk backwards and tell you how
to nudge every weight. mcugrad writes this from scratch in plain Python, no numpy.

**Advanced:** `mcugrad/tensor.py`: `Tensor` has `__slots__ = (data, shape, requires_grad, grad,
_ctx, layout)`. `data` is a flat row-major `array.array` of typecode `DTYPE` (`'f'` normally, `'d'`
during gradient checks); 4-D tensors carry an explicit `layout` (`"NCHW"` or `"NHWC"`). Every op
funnels through `tensor.result(data, shape, parents, backward, layout)`, which stores
`_ctx = (parents, backward_fn)` where `backward_fn(grad_out_array)` returns one flat gradient array
(or None) per parent. `backward()` is reverse-mode over that tape. `result()` is also the single
hook the tracer uses: when `tensor.TRACE` is a list it appends `(backward_fn, parents, out,
op_locals)`. Ops live one file per family in `mcugrad/ops/` (elementwise, matmul, conv, pool, norm,
loss, shape); the 23 exported ops include conv2d with stride, padding and groups (depthwise) in both
layouts, max/avg pool, batchnorm2d train and eval, softmax, log_softmax and a fused stable
cross_entropy. `mcugrad/nn.py` has `Module`, `Conv2d` (weights OIHW for NCHW, OHWI for NHWC),
`BatchNorm2d`, `Linear`, `ReLU`, pools, `Flatten`, `Sequential`, with Kaiming-uniform init.
`mcugrad/optim.py`: SGD with momentum and Nesterov, Adam, cosine and step schedules.

## 2.2 Finite-difference gradient tests

**Simple:** To check that the hand-written backward formulas are right, you wiggle each input by a
tiny amount, see how much the output moves, and compare with what autograd claims. If they agree
to a thousandth, the formula is right.

**Advanced:** `mcugrad/gradcheck.py::gradcheck(fn, inputs, eps=1e-6, rtol=1e-3, atol=1e-4)` flips
`DTYPE` to `'d'` (float64), copies inputs, evaluates `sum(fn(*inputs) * r)` for a fixed random `r`
so the output is a scalar, runs `backward()`, and compares with central differences. Every op has a
`gradcheck` call in `tests/test_grad_*.py`; conv and pool are parametrised over NCHW/NHWC, groups=2,
depthwise, stride 2 plus pad 1; batchnorm train and eval; cross_entropy; and a whole Sequential CNN
with respect to input and parameters (`results/MILESTONE_1.md`: 125 grad tests). Caveat the paper
states: the float64 check exercises the pure-Python path, because `use_c` returns False when
`DTYPE != 'f'`; the fp32 C kernels are separately tested against the Python path
(`tests/test_kernels_f32.py`, `tests/test_kernel_dispatch.py`). Forward values are also checked
against numpy, the only place numpy is allowed besides `mcugrad/data/`.

## 2.3 C fp32 training kernels via ctypes

**Simple:** Pure Python is too slow to train even a small CNN in reasonable time, so the heavy
loops (convolution, matrix multiply, pooling, forward and backward) are written in plain C and
called from Python. The Python path stays as the reference.

**Advanced:** `mcugrad/_kernels/kernels.c`, built by `make kernels` into `libmcugrad.{so,dylib}`,
loaded through ctypes; plain loops, no SIMD. Dispatch is `USE_C`. The C kernels accumulate in a
different order from the Python interpreter, so they are not bit-identical to it (max abs logit
difference 7.6e-6 on MNIST and 4.8e-6 on CIFAR, `tests/test_interp_c.py`); bit-identity of the IR
trace is therefore defined against the Python path. The same C path drives the fp32 IR interpreter
(`interp.run(..., use_c=True)`), which cut `bench_quant.py` from 2,475 s to 101 s on MNIST and from
5,509 s to 35 s on CIFAR-10 (n=1000) with every CSV row byte-identical.

## 2.4 The `.mcg` weight format

**Simple:** A trained model has to be saved to disk. `.mcg` is mcugrad's own tiny file format: a
magic word, a JSON header describing each tensor, then the raw bytes.

**Advanced:** `mcugrad/io.py`: `b"MCG1" | uint32 LE header_len | header JSON (utf-8) | pad to 16 |
tensor bytes`. Header `{"entries": [{name, shape, dtype, offset, nbytes}, ...], "meta": {...}}`;
each tensor starts 16-byte aligned; dtypes `f32`, `i8`, `i32`; little-endian on disk (byteswapped
on big-endian hosts). `meta` carries seed, git SHA, epoch, val_acc and the training recipe, which is
what `bench/train.py --resume` validates against before continuing a run.

## 2.5 Tracing to the IR

**Simple:** To compile a model you first need a map of it: which operation feeds which. Tracing
runs the model once on an example input while recording every operation, producing a graph.

**Advanced:** `mcugrad/ir/trace.py::trace(module, example_input)` sets `module.eval()`, registers
every parameter and running statistic as a `Const`, sets `tensor.TRACE = []`, runs the forward,
then replays the recorded `(backward, parents, out, op_locals)` tuples into `Node`s of a static
single-assignment `Graph` (`mcugrad/ir/nodes.py`). Op names come from `backward.__qualname__`;
attrs (stride, pad, groups, kernel, perm, eps, pad before/after) come from the op function's
locals. Ops whose inputs are all consts (parameter reshapes, `Linear`'s weight transpose) are
folded into consts at trace time. `add` of a const the size of one axis becomes `bias_add`; a
2-D `reshape` becomes `flatten`; `batchnorm2d` in training mode raises. After construction,
`infer_shapes` must reproduce every eager shape or tracing fails. Verification
(`results/ir.csv`, `tab:ir_passes`): the traced graph is byte-identical to eager fp32 on all
1,000 MNIST and 100 CIFAR-10 images (`max_ulp = 0`, 0 mismatching elements). Traced sizes:
`mnist_cnn` 11 nodes / 13 consts, `cifar_mobilenet` 43 nodes / 68 consts.

## 2.6 The five passes and how each is verified

All five run in order from `mcugrad/ir/passes/__init__.py`:
`PIPELINE = [fold_const, fold_bn, fuse, layout, dce]`. `bench/bench_ir.py` re-runs the graph after
each pass through the pure-Python reference interpreter and compares with eager fp32
(`results/ir.csv`; table below reproduces `paper/tables/ir_passes.tex`).

| Model | Stage | Nodes | Consts | Mismatching elements | Max rel. err | Argmax agree |
|---|---|---|---|---|---|---|
| mnist_cnn (n=1,000) | traced | 11 | 13 | 0 | 0 | 1,000/1,000 |
| | fold_const | 11 | 13 | 0 | 0 | 1,000/1,000 |
| | fold_bn | 11 | 17 | 7,544 | 5.7e-4 | 1,000/1,000 |
| | fuse | 6 | 17 | 7,310 | 7.2e-4 | 1,000/1,000 |
| | layout | 8 | 19 | 7,310 | 7.2e-4 | 1,000/1,000 |
| | dce | 8 | 6 | 7,310 | 7.2e-4 | 1,000/1,000 |
| cifar_mobilenet (n=100) | traced | 43 | 68 | 0 | 0 | 100/100 |
| | fold_const | 43 | 68 | 0 | 0 | 100/100 |
| | fold_bn | 43 | 94 | 896 | 7.6e-5 | 100/100 |
| | fuse | 16 | 94 | 909 | 1.4e-4 | 100/100 |
| | layout | 16 | 94 | 909 | 1.4e-4 | 100/100 |
| | dce | 16 | 28 | 909 | 1.4e-4 | 100/100 |

"Mismatching elements" counts output logits (10 per image) whose float32 value differs from eager
in any bit; "max rel. err" is on logits and is dominated by logits near zero (the max *absolute*
error is 7.6e-6 on MNIST and 5.5e-6 on CIFAR, `results/MILESTONE_3.md`).

### 2.6.1 Constant folding

**Simple:** If an operation's inputs are all fixed numbers (weights, not data), compute it once now
instead of every time on the device.

**Advanced:** `fold_const.py`: for nodes in `{reshape, flatten, transpose, add, mul, pad}` whose
inputs are all consts, evaluate with the reference interpreter and replace the node by a `Const`.
On both models it is a no-op (node counts unchanged) because the tracer already folds const-only
ops; it exists for graphs the tracer did not build. Verified bit-identical (0 mismatches).

### 2.6.2 BatchNorm folding

**Simple:** BatchNorm at inference time is just "multiply by a constant, add a constant" per
channel. You can bake that into the convolution before it, so the device never runs a BatchNorm.

**Advanced:** `fold_bn.py`, per output channel `c`:

```
w'_c = w_c * gamma_c / sqrt(var_c + eps)
b'_c = beta_c + (b_c - mean_c) * gamma_c / sqrt(var_c + eps)      (b_c = 0 if no bias)
```

Handles `conv -> bn` and `conv -> bias_add -> bn` single-user chains, both weight layouts (channel is
the outer dim of OIHW/OHWI conv weights, the inner dim of `[K, M]` matmul weights); the BN node is
rewritten into a `bias_add`. Verification: this is the only pass that perturbs bits, because it
re-associates `w * gamma / sqrt(var + eps)` in float32. MNIST: 7,544 of 10,000 logits differ in the
last bits, max relative error 5.7e-4, max absolute 7.6e-6, argmax 1,000/1,000. CIFAR: 896 of 1,000,
7.6e-5, 100/100. The paper's phrase: "BatchNorm folding and fusion change only last bits, as
reassociation must". Formula provenance: Ioffe and Szegedy for BN; Jacob et al. 2018 Sec. 3.2 and
Krishnamoorthi 2018 Sec. 3.2.2 for folding.

### 2.6.3 Fusion (conv/matmul + bias + ReLU)

**Simple:** "Convolve, add bias, clamp negatives to zero" are three steps that always come
together. Doing them as one step saves writing the intermediate result to memory twice and, in
int8, saves two extra roundings.

**Advanced:** `fuse.py`: a `conv2d`/`matmul` followed by a single-user `bias_add` on the channel
axis and/or a single-user `relu` becomes `conv2d_fused`/`matmul_fused` with `has_bias`, `has_relu`
attrs. A residual `add -> relu` becomes `add{has_relu}` (the int8 add kernel already clamps, so no
standalone relu kernel exists). Precision note the reviewer raised: because `fold_bn` runs first,
BN no longer exists when fusion runs; the paper says "BatchNorm folding into the preceding conv or
matmul ... fusion of conv/matmul-bias-ReLU chains", not "conv-BN-ReLU fusion". Node counts: MNIST
11 -> 6, CIFAR 43 -> 16. Verification: on MNIST `fuse` moves mismatches from 7,544 to 7,310 and max
rel err to 7.2e-4 (the fused accumulation order differs); on the trained CIFAR model 896 -> 909; on
the random-init CIFAR model fusion changes nothing (812 throughout), which `MILESTONE_3.md` reads
as the trained net's bias magnitudes making the accumulation order matter. Argmax never moves. In
int8 the fused node pays one requantization where the unfused chain pays three (Section 4.6).

### 2.6.4 NHWC layout normalization

**Simple:** A 4-D image tensor can be stored channel-first (NCHW) or channel-last (NHWC). The int8
kernels want channel-last, so this pass converts everything to that layout and inserts a transpose
only where the outside world (the input, the classifier head) expects the other order.

**Advanced:** `layout.py`: every 4-D activation becomes NHWC; conv/pool attrs get `layout=NHWC`;
OIHW weights are re-packed to OHWI consts; axis-carrying attrs (bias_add/softmax axis, pad
before/after) are remapped; an NCHW->NHWC `transpose` is inserted on NCHW graph inputs and an
NHWC->NCHW transpose before flatten/reshape/transpose and 4-D outputs, so semantics are unchanged.
The reviewer's objection ("layout selection per tensor") was accepted: the pass forces NHWC, it does
not choose. Effect: `mnist_cnn` (trained NCHW) goes from 6 to 8 nodes, the two extras being the
boundary transposes; `cifar_mobilenet` (trained NHWC) is unchanged at 16. Verified: mismatches and
max rel err identical to the `fuse` stage (a transpose moves bytes, not values).

### 2.6.5 Dead-code elimination

**Simple:** After folding, the original weights and BatchNorm statistics are no longer used by
anything. Throw them away so they do not end up in flash.

**Advanced:** `dce.py`: walk the topological order backwards from `graph.outputs`, keep nodes that
produce a live value, delete the rest and every unreferenced `Const`. Consts drop 19 -> 6 on MNIST
and 94 -> 28 on CIFAR. Final graphs: MNIST `transpose, conv2d_fused, maxpool2d, conv2d_fused,
maxpool2d, transpose, flatten, matmul_fused` (8 nodes); CIFAR 13 x `conv2d_fused`, `avgpool2d`,
`flatten`, `matmul_fused` (16 nodes). Verified: unchanged mismatches, argmax 1,000/1,000 and
100/100. Optimized graph vs eager: `verify_close` max abs err 7.6e-6 (MNIST) and 5.5e-6 (CIFAR).

## 2.7 Liveness intervals

**Simple:** Each intermediate result is born when an operation produces it and dies after the last
operation that reads it. Knowing those birth and death times tells you which results can share the
same memory.

**Advanced:** `mcugrad/planner/liveness.py`: `Buffer(name, size, first_use, last_use)` with
inclusive op indices; `lifetimes_overlap(a, b) = a.first_use <= b.last_use and b.first_use <=
a.last_use`. `mcugrad/codegen/emit.py::build_buffers` derives them from the int8 IR: one buffer per
activation (size = element count, 1 byte per int8 element), `first_use` = producer node index (graph
input -> 0), `last_use` = max consumer index (graph output -> `len(nodes)`); `reshape`/`flatten` are
aliases whose lifetimes merge into the source buffer; graph input and output are *not* in the arena
(kernels read `input` and write `output` directly, no memcpy). `check_plan` validates alignment,
bounds and that no two lifetime-overlapping buffers share addresses (an O(n^2) pair scan, fine at a
few hundred buffers, flagged in the code with a `ponytail:` comment). Buffer counts: `mnist_cnn` 6,
`cifar_mobilenet` 14, `cifar_resnet_tiny` 13.

## 2.8 The memory planner

**Simple:** Given all the intermediate results and their lifetimes, pack them into one block of RAM
(the arena) as small as possible, reusing space once a result is dead. Like Tetris where you know
in advance when each block will disappear.

**Advanced:** Three strategies in `mcugrad/planner/`, all placing into a single arena with 16-byte
alignment:

- `greedy_by_size` (`greedy.py`): TFLM's `GreedyMemoryPlanner` strategy, size-descending first-fit.
  Sort buffers by `(-size, first_use, name)`; for each, among already-placed buffers with
  overlapping lifetime, take the lowest-offset gap that fits, else append.
- `best_fit_by_lifetime` (`heuristic.py`): the same size-descending order, but the gap with the
  least slack. (The reviewer corrected the paper's earlier "best-fit by lifetime": nothing is
  ordered by lifetime.) This is Pisarchyk and Lee's Greedy-by-Size Algorithm 3.
- `hill_climb` (`heuristic.py`): start from the greedy order, do up to 2,000 seeded random pairwise
  swaps of *processing order*, accept a swap if the peak does not get worse (ties accepted to cross
  plateaus), and stop early as soon as `peak <= lower_bound`. Same idea as TVM USMP's
  `tir.usmp.algo.hill_climb`. This is the strategy codegen emits.
- `no_planner`: ablation baseline, one dedicated 16-byte-aligned slot per tensor, nothing reused.

**The LOAD bound.** `lower_bound(buffers) = max over op indices t of the sum of alignment-rounded
sizes of buffers live at t` (evaluated at each `first_use`, which is where the peak must occur).
This is the LOAD of Buchsbaum et al. (STOC 2003) and the "maximum operator breadth" of Pisarchyk and
Lee. No placement can use less, because those buffers must all be resident simultaneously.

**Results (`results/planner.csv`, `paper/tables/planner_peaks.tex`):**

| Model | Buffers | greedy | best_fit | hill_climb | LOAD bound | no_planner | Over bound |
|---|---|---|---|---|---|---|---|
| mnist_cnn | 6 | 7,840 | 7,840 | 7,840 | 7,840 | 13,328 | +70.0% |
| cifar_mobilenet | 14 | 20,480 | 20,480 | 20,480 | 20,480 | 66,688 | +225.6% |
| cifar_resnet_tiny (resnet8) | 13 | 49,152 | 49,152 | 49,152 | 49,152 | 114,752 | +133.5% |

Planner saving versus `no_planner`: 41.2%, 69.3%, 57.2% (`\PlannerSavingPct*`).

**Why reaching the bound makes "planner on vs off" the right ablation.** The two chain-shaped
networks never have more than two buffers live at once, so the bound is the largest adjacent pair
and any size-descending placement reaches it. `MILESTONE_4.md` predicted the residual graph would
separate the strategies; it did not: at its peak (the first block's `add`) three 16,384 B buffers are
live and every activation is a power-of-two multiple of the 16-byte alignment, so they tile the arena
exactly. Fragmentation, not concurrency, is what separates the strategies, and none of the three
graphs has any. Since greedy already meets the bound, `hill_climb` performs zero iterations on every
reported graph. Therefore the only planner comparison that carries information is planner versus no
planner, which is what `tab:ablations` and `results/ABLATIONS.md` report. That the three strategies
*are* distinct algorithms is pinned by `tests/test_planner.py::test_strategies_can_differ`: on a
9-buffer adversarial set greedy 2,096 / best_fit 2,272 / hill_climb 1,488 = bound; on a 3-block
skip-connection shape with non-power-of-two sizes 1,520 / 1,520 / 1,184 = bound.

**Reviewer objection and answer.** "Any sane placement attains the bound" is overstated in general:
first-fit on interval graphs has a performance ratio of at least 5 (Kierstead, Smith, Trotter 2016),
and Pisarchyk and Lee see greedy fall 8% short on DeepLab. The paper's claim is only that it reaches
the bound on the graphs studied, and the planner cannot go below LOAD because it keeps the
topological order and operator semantics; lowering the bound itself needs operator reordering
(SERENITY, Liberis and Lane) or semantic changes (TinyEngine's in-place depthwise, MCUNetV2 patch
inference), both out of scope.

## 2.9 Calibration

**Simple:** To turn floats into int8 you need to know the range each layer's outputs actually take.
Run a few hundred training images through the float model and record the smallest and largest value
seen at every layer.

**Advanced:** `mcugrad/quant/calibrate.py::collect_ranges(graph, batches, n_samples=512,
moving_average=False, use_c=False)`: runs the fp32 IR interpreter node by node over the first 512
*training* images in dataset order (not a random sample) and records the global `(min, max)` of every
non-const value. `moving_average=True` gives an EMA of per-batch min/max with momentum 0.9 (not used
for reported numbers). Global min/max is the baseline calibration of Krishnamoorthi 2018 Sec. 3.1;
KL/entropy, percentile, MSE, ACIQ and AdaRound are the standard alternatives and none is implemented
(stated in Limitations). Graph inputs are ranged like any activation. `use_c=True` runs the same
pass on the C kernels, about 40-110x faster, with ranges moving by less than 1e-5 relative.

## 2.10 The int8 quantization scheme

**Simple:** Every layer's output gets one scale and one zero point; every output channel's weights
get their own scale; the bias is a 32-bit integer; and the awkward "multiply by a fraction" step
between layers is done with an integer multiply and a shift, following exactly the recipe TensorFlow
Lite uses so the two agree.

**Advanced:** `mcugrad/quant/quantize.py`, scheme fixed in `mcugrad/quant/QUANT.md`:

| Tensor | dtype | Granularity | Formula |
|---|---|---|---|
| activation | int8 | per-tensor asymmetric | `lo = min(min, 0)`, `hi = max(max, 0)`, `scale = f32((hi - lo) / 255)` (0 -> 1.0), `zp = clamp(round(-128 - lo / scale), -128, 127)`, `round(v) = floor(v + 0.5)` |
| weight | int8 | per-output-channel symmetric | `scale_c = f32(max\|w_c\| / 127)` (0 -> 1.0), `q = clamp(round(w / scale_c), -127, 127)`, zp 0. `per_channel=False`: one scale = max over channels, replicated per channel (ablation) |
| bias | int32 | per channel | `bscale_c = x_scale * w_scale_c` (float64 product of two float32-exact scales, deliberately unrounded), `q = clamp(round(b / bscale_c), int32)` |
| requant | | per channel | `(mult, shift) = quantize_multiplier(x_scale * w_scale_c / y_scale)`; `y = clamp(requant(acc, mult, shift) + y_zp, act_min, act_max)` |
| ReLU fusion | | | `act_min = y_zp`, `act_max = 127` (else -128..127); also for `add{has_relu}` |
| add | | TFLite PrepareAdd | `twice_max = 2 * max(s1, s2)`, `x1_real = s1 / twice_max`, `x2_real = s2 / twice_max`, `out_real = twice_max / (2^20 * s_out)`, each through `quantize_multiplier`; `left_shift = 20` |
| softmax | int8 | fixed output | `exp_lut[d] = round(exp(-d * x_scale) * 2^16)`, d in 0..255; output scale 1/256, zp -128 (tests only; neither trained model ends in softmax) |
| pool / pad / transpose / reshape / flatten | int8 | pass-through | output quant = input quant; `pad.value` becomes the zp |
| affine (unfused `bias_add` / `relu`) | | per channel (last axis) | `(mult, shift) = quantize_multiplier(x_scale / y_scale)`; `bias_add`: `bias_q_c = round(b_c / y_scale)`, `act_min = -128`; `relu`: bias 0, `act_min = y_zp` |

**Requant multiplier encoding.** `quantize_multiplier(real)` is a line-for-line copy of TFLite's
`QuantizeMultiplier` non-`TFLITE_SINGLE_ROUNDING` path: `q, shift = frexp(real)`;
`q_fixed = round(q * 2^31)`; if `q_fixed == 2^31` then `q_fixed //= 2, shift += 1`; if `shift < -31`
return `(0, 0)`. So `real ~= mult * 2^(shift - 31)` with `mult` a Q31 integer in [2^30, 2^31).
Deliberately *no* `shift > 30` clamp (TFLite applies it only under single rounding; see the latent
item in Section 6).

**Applying it: gemmlowp arithmetic** (`mcugrad/codegen/kernels/mg_int8.h`, mirrored line for line in
`mcugrad/quant/int8ops.py`):

```
SRDHM(a, b)   SaturatingRoundingDoublingHighMul:
              if a == b == INT32_MIN: INT32_MAX
              else (a*b + nudge) / 2^31, truncating int64 division,
                   nudge = 2^30 if a*b >= 0 else 1 - 2^30
              (= round-half-up of a*b / 2^31; "doubling" because 2^31 not 2^32)
RDBPOT(x, e)  RoundingDivideByPOT: mask = 2^e - 1; rem = x & mask;
              thr = (mask >> 1) + (x < 0); (x >> e) + (rem > thr)
              (= round-half-away-from-zero of x / 2^e)
requant(acc, mult, shift): ls = max(shift, 0); rs = max(-shift, 0);
              RDBPOT(SRDHM(acc << ls, mult), rs)
y = clamp(requant(acc, mult[c], shift[c]) + y_zp, act_min, act_max)
```

**Double rounding.** `requant` rounds twice: once in SRDHM (the high 32 bits of the 64-bit product)
and once in RDBPOT (the right shift). This is TFLite's `MultiplyByQuantizedMultiplier` "double
rounding" path, as opposed to `TFLITE_SINGLE_ROUNDING`, which rounds once. The scale-precision rule
(Section 3) is measured for this path only. Conv/fc accumulate `acc = bias[o] + sum (x - x_zp) * w`
in int32; padded taps are skipped, which equals padding with `x_zp`. avgpool rounds
`round-half-away-from-zero(acc / count)` over in-bounds taps, as TFLite does.

**Design decision and its answer.** Why TFLite's scheme and not something simpler? Because the
only external integer oracle available without a board is TFLM, and agreeing with it bit for bit is
only meaningful if the arithmetic is the same program. The int32 bias scale is left as the float64
product because TFLM never computes with the stored bias scale; the multiplier is derived from
`x_scale` and `w_scale_c` in double on both sides, so only those two need to be float32-exact.

## 2.11 The bit-exact simulator

**Simple:** Before generating any C, mcugrad runs the int8 model in Python using exactly the same
integer arithmetic the C will use. If Python and C agree byte for byte, the accuracy you measure in
Python is the accuracy of the C.

**Advanced:** `mcugrad/quant/sim.py::run_int8(graph, inputs, ops=int8ops)` executes every node
with the integer-only functions in `int8ops.py` (`conv2d_nhwc_s8`, `fc_s8`, `affine_s8`,
`maxpool2d/avgpool2d_nhwc_s8`, `add_s8`, `softmax_s8`, `pad_s8`, `transpose_nchw_to_nhwc_s8`);
reshape/flatten are index shuffles. `ops=int8ops.load_c()` runs the identical node sequence through
the C library via ctypes; `tests/test_quant.py` asserts the two are byte-identical and
`tests/test_int8_kernels.py` asserts each kernel, including SRDHM/RDBPOT at their edge cases, is
identical to `mg_int8.c` on random inputs. `quantize_input(x, scale, zp) = clamp(floor(x/scale +
0.5) + zp, -128, 127)` quantizes the graph input on the host. The paper's sentence: "A bit-exact
simulator implements exactly the integer arithmetic emitted in C, so simulator accuracy is the
accuracy of the C artifact." The cross-check that this holds is `results/host_bitexact.csv`
(Section 4.4).

## 2.12 The C99 emitter

**Simple:** The compiler's last step writes one C file. It contains the kernels, the weights as
constant arrays, one block of scratch memory, and a function `model_run(input, output)` that calls
the kernels in order. That is the whole runtime.

**Advanced:** `mcugrad/codegen/emit.py::emit(graph_int8, plan_strategy="hill_climb",
alignment=16)` returns `{"model.h", "model.c"}`; `emit_testset(images, labels, n)` returns
`{"testset.h", "testset.c"}` with `testset_images[N][MODEL_INPUT_BYTES]` and `uint8_t
testset_labels[N]` (labels, not logits: the board computes its own accuracy). Contents of `model.c`
in order (`mcugrad/codegen/CODEGEN.md`): `#include "model.h"` (which pulls `<stdint.h>`;
`<stddef.h>` comes with the kernels); `mg_int8.h` pasted verbatim minus prototypes; only the kernel
definitions this model calls, made `static`; the arena `static int8_t
mg_arena[MODEL_ARENA_BYTES] __attribute__((aligned(16)))` (a union with an `int64_t` member
outside GCC/clang); `static const` arrays `w_<i>`, `b_<i>`, `mult_<i>`, `shift_<i>`, `exp_lut_<i>`
so they live in flash/XIP; one `static void op_<i>_<op>()` per executed node with compile-time
shapes and `mg_arena + OFFSET`, `input` or `output` pointers; `void model_run(const int8_t *input,
int8_t *output)` calling them in graph order. `model.h` exposes `MODEL_ARENA_BYTES`,
`MODEL_INPUT_BYTES`, `MODEL_OUTPUT_BYTES`, `MODEL_NUM_OPS`, `MODEL_INPUT_SCALE/ZP`, etc.

Constraints and how each is enforced:

| Constraint | Enforcement |
|---|---|
| C99, `-Wall -Wextra -pedantic -Werror` clean | `hosttest.py` builds with these flags; `bench/check_generated_c.sh` and CI cross-compile every `firmware/generated/*/model.c` |
| no malloc/free, no `float`/`double` | `tests/test_codegen.py` greps `model.c` for `malloc|float|double|math.h` (hits only comment lines) |
| no VLA | kernels use compile-time constants and `size_t` index math only; not enforced by `-Werror=vla` (reviewer note) |
| one static arena | `MODEL_ARENA_BYTES == plan.peak` over intermediates only; graph I/O outside |
| never links libm | `nm -u` on `-ffreestanding -nostdlib` objects: empty on the host; on cross targets only libgcc integer helpers (below) |
| one exported symbol | `nm -g` shows `T model_run` only |
| three toolchains | Apple clang 21 (host), Arm GNU Toolchain 15.3.Rel1 (`arm-none-eabi-gcc` 15.3.1, `-mcpu=cortex-m0plus -mthumb`), xtensa-esp-elf-gcc 14.2.0 (ESP-IDF v5.5.5 pinned) and 16.1.0 (`-mlongcalls`); all six model x cross-compiler builds clean under `-Werror` (`results/MILESTONE_7.md`) |

The honest symbol statement, corrected from M6's "0 undefined symbols" after cross-compiling
(`MILESTONE_7.md`): **zero libc/libm symbols; four libgcc integer helpers.** `__aeabi_lmul` and
`__aeabi_llsl` (ARM) and `__ashldi3` (Xtensa) are the 64-bit multiply and shift in `mg_mul_hi32`
(SRDHM) because Cortex-M0+ has no 64-bit ALU; `__aeabi_idiv` (ARM) is the integer division for
`g = o / OG` (group index) and output-shape arithmetic, because Cortex-M0+ has no divide
instruction. arm64/x86-64 do these in hardware, which is why the host `nm -u` is empty. Sizes of the
freestanding objects: `mnist_cnn` text 10,588 B / bss 7,840 B (ARM), `cifar_mobilenet` 48,472 /
20,480 B; bss equals the arena exactly.

## 2.13 The hand-written TFLite flatbuffer exporter

**Simple:** To compare against TensorFlow Lite Micro you need a `.tflite` file. Instead of
installing TensorFlow (forbidden by the project's rules), mcugrad writes the file format by hand
from the same int8 graph, so both runtimes see identical weights, scales and zero points.

**Advanced:** `bench/export_tflite.py` runs the *same* pipeline as `bench/bench_codegen.py`
(`load .mcg -> trace -> optimize -> collect_ranges(512) -> quantize(per_channel=True)`) and
serializes the int8 IR into a flatbuffer via `bench/tflite_export/` (pip `flatbuffers` 25.12.19 for
the schema only). Output per model in `firmware/tflm/models/`: `<m>.tflite` plus `<m>_model.{h,c}`
(the bytes as a 16-byte-aligned C array, `MODEL_*` macros and the exact `MicroMutableOpResolver`
op list). `mnist_cnn`: 13,296 B, 10 ops, 22 tensors, builtins TRANSPOSE, PAD, CONV_2D, MAX_POOL_2D,
RESHAPE, FULLY_CONNECTED. `cifar_mobilenet`: 68,000 B, 23 ops, 60 tensors, PAD, CONV_2D,
DEPTHWISE_CONV_2D, AVERAGE_POOL_2D, RESHAPE, FULLY_CONNECTED. Structure is verified by reflection
(`bench.tflite_export.export.inspect`) because no TFLite interpreter may be installed
(`tests/test_tflite_export.py`; 2 tests skip for that reason). Two silent exporter bugs the real
models exposed and their regression tests: FC weights must be transposed `[K,N] -> [N,K]` with
per-channel axis 0 (`test_fc_weights_are_transposed_not_reshaped`); depthwise weights
`[C,KH,KW,1] -> [1,KH,KW,C]` must be transposed, not reshaped (the reshape bug made TFLM predict
class 8 for all 1000 images, 106/1000 correct; `test_depthwise_weights_are_transposed_not_reshaped`).
The exporter is deterministic (byte-identical files on re-export). Both firmwares compile the same
`firmware/generated/<m>/testset.c`, so the test images are identical by construction.

## 2.14 The firmware harness and the MLPerf Tiny median protocol

**Simple:** The same small C program runs on both boards and for both runtimes: it loops over the
test images baked into flash, times each inference, checks the predicted class against the label,
and prints a machine-readable summary over the serial port.

**Advanced:** `firmware/common/bench_main.c::mcugrad_bench_run()`: prints `MCUGRAD_BEGIN`, board,
model, quant, `clock_hz`; one untimed warm-up inference (XIP cache); then `BENCH_RUNS` (default 5)
passes over `TESTSET_N` images, each `model_run(testset_images[i], s_out)` bracketed by
`bench_cycles()` and `bench_micros()`; run 0 counts `argmax8(s_out) == testset_labels[i]`. Per key
(`cycles`, `us`) it prints min/mean/max of the last pass, the per-pass medians `*_run_medians`, and
`*_median` = **median over runs of each run's per-image median**, which is the MLPerf Tiny-style
protocol (MLPerf: five runs, report the median). Also `arena_bytes`, `stack_high_water_bytes`
(0xA5 stack painting on RP2040, `uxTaskGetStackHighWaterMark` on ESP32-S3), `static_ram_bytes`,
`flash_bytes` (or `SEE_IDF_SIZE`), `MCUGRAD_DONE`. `firmware/parse_uart.py` turns the log into one
`results/device.csv` row; `bench/collect_static.py` merges it with the ELF `size -A` numbers.
`firmware/tflm/common/tflm_main.cc` is the drop-in TFLM version with the same keys; it copies the
input into the interpreter's arena *before* starting the timer, so TFLM is if anything flattered
(`MILESTONE_8.md`). Board hooks: `firmware/rp2040/main.c` (pico-sdk 2.1.1, `-O3`),
`firmware/esp32s3/main/main.c` (ESP-IDF v5.5.5, `-O2`, custom 3 MB `factory` partition,
`CONFIG_ESPTOOLPY_FLASHSIZE_4MB`). Every latency, on-device accuracy, stack and clock cell is
**PENDING DEVICE**; the procedure is in `results/MILESTONE_7.md` and `MILESTONE_8.md` (Section 7.5).

---

# 3. The main finding: the scale-precision rule

Paper section: V-A "Scale precision and cross-runtime bit-exactness", Table `tab:scale`
(`paper/tables/scale_rounding.tex`), macros `\ScaleRnd*`. Sources: `results/notes/tflm_mismatch.md`,
`results/scale_rounding.csv`, `bench/bench_scale_rounding.py`, `results/MILESTONE_8.md`. All numbers
in this section are final and stable (no [R] marker).

## 3.1 The story of how the mismatch was found

**Simple:** After the generated C matched mcugrad's own simulator perfectly, the team exported the
same model to TFLite and ran Google's runtime on the same 1,000 images. Every predicted class
matched. But 13 of the 10,000 individual output numbers were off by one. That should be impossible
for two programs that claim to do the same integer arithmetic, so somebody dug in.

**Advanced:** `results/MILESTONE_8.md` (first run): `cifar_mobilenet` host TFLM vs generated C,
n=1,000, argmax agree 1,000/1,000, identical images 995/1,000, differing elements 13/10,000, max
abs 1 (`mnist_cnn` was 0/10,000). The 13 elements sat on images 300, 385, 456, 468 and 479. M8's
first guess was the depthwise requant. The diagnosis (`results/notes/tflm_mismatch.md`, "diagnosis
only, no source file was changed") went in four steps:

1. **Reproduce exactly.** Same TFLM `libtensorflow-microlite.a`, same `cifar_mobilenet_model.o`,
   `-DTFLM_DUMP_ARGMAX` printing `MCUGRAD_ARGMAX <i> <pred> <label> <10 logits>`; a 20-line driver
   around `firmware/generated/cifar_mobilenet/model.c` printing the same lines. The 13/10,000
   reproduced to the element.
2. **Localise per node.** A standalone program constructed `tflite::MicroInterpreter(...,
   preserve_all_tensors=true)` and dumped every int8 intermediate; on the mcugrad side a
   `mg_node_dump()` call was inserted after each `op_<k>()`. Image 300: nodes 0-5 identical; node 6
   (CONV_2D 1x1, 32->64) has **1** differing element out of 4,096; the count then grows through the
   graph (3, 11, 2, 11, 15, 84, 2, and 2 of the 10 logits). First differing node across the five
   images: node 6 (CONV_2D) for 300 and 479, node 0 (the very first CONV_2D 3x3) for 385, node 5 and
   node 7 (DEPTHWISE) for 456 and 468. So the depthwise guess was wrong (depthwise is simply most of
   the remaining ops), and avgpool and PAD were innocent.
3. **The arithmetic on the single first-differing element.** Image 300, node 6, flat index 3394 =
   (oy=6, ox=5, channel 2), `x_zp = y_zp = -128`. The input `relu_5` is identical on both sides, so
   the int32 accumulator is identical: `acc = 12707`. Shifts are identical (`-7`) everywhere. The
   multipliers are not: mcugrad `mult = 1092331821` (real 0.0039738800151098985), TFLM `mult =
   1092331835` (real 0.0039738800660416018), a delta of +14 counts = 1.282e-8 relative (float32
   epsilon is 1.192e-7). Trace:

   ```
   mcugrad: acc*mult = 13880260449447   /2^31 = 6463.499949   SRDHM = 6463
            RDBPOT(6463, 7): rem 63, thr 63, 63 > 63 false  -> 50   + y_zp(-128) = -78
   TFLM   : acc*mult = 13880260627345   /2^31 = 6463.500032   SRDHM = 6464
            RDBPOT(6464, 7): rem 64, thr 64 > 63 true       -> 51   + y_zp(-128) = -77
   ```
   The element straddles a rounding boundary twice: `6463.499949` versus `6463.500032`. That is the
   whole bug.
4. **Prove the cause, then the decisive experiment.** TFLM's `PopulateConvolutionQuantizationParams`
   (`kernel_util.cc`) computes `effective_output_scale = (double)input_scale * filter_scale /
   (double)output_scale` from the **float32** scales in the flatbuffer and calls
   `QuantizeMultiplier`; mcugrad's `quantize.py` computed the same association `(s_in * s_w) /
   s_out` with the same algorithm from **float64** scales. Two checks: for all 810 channels,
   `float32(s_w_double[c])` is bit-equal to the scale in the `.tflite` (the exporter adds nothing);
   and the ratio `m_mcugrad / m_TFLM` per channel is predicted by `K * s_w_double / float32(s_w_double)`
   with `K` constant per node to within 8e-10 to 1.6e-9, exactly the Q31 quantization noise of two
   multipliers (2^-31 = 4.7e-10). Refitting reproduces 789/810 of the baked multipliers exactly.
   Then `patch_model.py` rewrote **only** the `mult_*[]` arrays of `model.c` with TFLM's values:
   patched vs TFLM = 1,000/1,000 identical images, 0/10,000 differing elements, and every one of the
   15 intermediate tensors bit-identical on all five images. The requantization multiplier accounts
   for 100% of the discrepancy.

Scope found at the same time: 803 of 810 multipliers in `cifar_mobilenet` and **34 of 34** in
`mnist_cnn` differed from TFLM's recomputation. `mnist_cnn`'s "bit-exact 1000/1000" was therefore
luck: its 34 channels simply never put an SRDHM result within ~3e-8 of a `.5`.

## 3.2 The mechanism

**Simple:** Rounding turns a fraction into a whole number. If the fraction is 6463.49 you get 6463;
if it is 6463.51 you get 6464. Changing the multiplier by one part in ten million barely moves the
fraction, so it only matters when the fraction was already sitting almost exactly on the `.5` line.
That is rare for any single number, but a network computes millions of numbers per image, so on
some images one of them will sit on the line, and the difference propagates.

**Advanced:** Let `M` be the real multiplier and `M'` its float32-scale-derived counterpart with
`|M' - M| / M <= 1.3e-7`. For accumulator `acc`, `SRDHM` computes `round(acc * M_q31 / 2^31)`; the
product moves by at most `1.3e-7 * acc * M_q31 / 2^31`, which for the example above is about 8e-5 of
one unit. The result changes only when the exact product lies within that distance of a half-integer
boundary, and then again only if the second rounding (`RDBPOT`) does not absorb it. Per activation
this is a probability of order 1e-4 to 1e-7 (the sweep measured 0.0 to 180 differing activations per
million, `acts_diff / acts_total` in `results/scale_rounding.csv`, e.g. 23.2 ppm on the trained
fused CIFAR model and 169.2 ppm unfused). Per image, `cifar_mobilenet` computes about 66,826 int8
activations, so a difference somewhere is common (0.3% of images fused), and a one-LSB change in
an early activation propagates into later layers (image 300: 1 element at node 6 became 131 across
the graph). Because the divergence is symmetric noise, it cancels in accuracy: `acc_f64 == acc_f32`
on every trained row except one unfused CIFAR row where they differ by 0.01 pp.

Why float32 rounding of the scales is the specific cause and not, say, the double rounding itself:
both runtimes use the same double-rounding `SRDHM + RDBPOT` kernel, byte-identical weights, biases
and zero points, and identical shifts. The only input that differs is the precision of the three
scales `s_x, s_w[c], s_y` fed to `QuantizeMultiplier`. A `.tflite` can store only float32, so TFLM
can only ever see float32 scales.

## 3.3 The 26-graph sweep design

**Simple:** Fixing one bug is not a result. The team asked "how often does this happen, on how many
models, and does it ever change a prediction?" and built a benchmark that quantizes each model both
ways and compares them on every test image.

**Advanced:** `bench/bench_scale_rounding.py` (`results/logs/scale_rounding.stdout`,
`results/scale_rounding.csv`, schema in `results/schema.md`):

- **Two variants from the same calibration ranges.** `quantize_both(g, ranges)` patches
  `quantize._f32` to the identity to produce the legacy float64-scale graph `g64`, then restores it
  to produce `g32` (the shipped quantizer, bit-identical to TFLM on the host). Same fp32 graph, same
  512 calibration images, `per_channel=True`.
- **Graph diff.** `diff_graphs` counts every `(mult, shift)` pair (`out_mult`, `x1_mult`, `x2_mult`
  with their shifts), how many differ and the largest relative difference of the real multipliers;
  differing int8 weights, int32 biases and zero points (all expected 0).
- **Run both through the bit-exact simulator** (C kernels via ctypes) on the test set: images with
  any differing int8 logit, total differing logits, max |diff| in LSB, argmax flips, accuracy of each
  variant. On the first `--act-n 100` images every node output is compared (`acts_total`,
  `acts_diff`) and the differing elements at the first divergent node are summed.
- **Controls.** Trained checkpoints: `mnist-sgd-s0/s1/s2` (5-epoch recipe) and `cifar10-sgd-s0`,
  each fused and unfused, full 10,000-image test sets = 8 graphs, 80,000 images. Untrained
  (random-init, `mcugrad.seed(seed)`) controls: three seeds each of `mnist_cnn`, `cifar_mobilenet`
  and `cifar_resnet_tiny`, fused and unfused, first 1,000 test images = 18 graphs, 18,000 images.
  Total 26 graphs, 98,000 images. Trained vs untrained separates "this happens to real weight
  distributions" from "this happens to any int8 graph"; fused vs unfused varies the number of
  requantization steps (3x for the unfused chain) with weights held fixed.
- **Fusion off** removes `ir.passes.fuse` from the pipeline; the quantizer then lowers bare
  conv/matmul plus `affine` nodes (Section 2.10).

## 3.4 Every number in the scale-rounding table

`paper/tables/scale_rounding.tex` (trained graphs only; controls are summarized in the text):

| Checkpoint | Fusion | Mult. diff | Img. diff | Logits | Max (LSB) | Flips | Delta acc (pp) |
|---|---|---|---|---|---|---|---|
| mnist-sgd-s0 | on | 34 / 34 | 0 / 10,000 | 0 | 0 | 0 | +0.00 |
| mnist-sgd-s0-nofuse | off | 84 / 92 | 3 / 10,000 | 3 | 1 | 0 | +0.00 |
| cifar10-sgd-s0 | on | 803 / 810 | 32 / 10,000 | 52 | 1 | 2 | +0.00 |
| cifar10-sgd-s0-nofuse | off | 2,403 / 2,420 | 133 / 10,000 | 352 | 2 | 1 | +0.01 |
| mnist-sgd-s1 | on | 34 / 34 | 3 / 10,000 | 5 | 1 | 0 | +0.00 |
| mnist-sgd-s1-nofuse | off | 92 / 92 | 0 / 10,000 | 0 | 0 | 0 | +0.00 |
| mnist-sgd-s2 | on | 34 / 34 | 1 / 10,000 | 1 | 1 | 0 | +0.00 |
| mnist-sgd-s2-nofuse | off | 90 / 92 | 1 / 10,000 | 1 | 1 | 0 | +0.00 |

Column by column:

- **Mult. diff** = `mults_diff / n_mults`: `(mult, shift)` pairs whose values differ between the
  float64 and float32 derivations. `mnist_cnn` fused has 34 (8 + 16 conv channels + 10 fc); unfused
  92 (34 + one per channel of each `affine` node). `cifar_mobilenet` fused 810 (sum of output channels
  of 13 convs + 10); unfused 2,420. Nearly all differ because almost no scale is exactly
  representable in float32: **99.1%** across trained graphs (3,574 of 3,608), 78.9% across all 26
  (13,860 of 17,564; the untrained controls' unfused `affine` multipliers differ less often, 73.7%).
  Max relative multiplier difference: 1.2e-7 (trained), 1.3e-7 (all).
- **Img. diff** = images with at least one differing int8 logit. Trained total 173 of 80,000
  (0.22%); controls 63 of 18,000 (0.35%); all 236 of 98,000 (0.24%). 6 of the 8 trained graphs and 13
  of the 18 controls, 19 of 26 in total, produce at least one differing logit.
- **Logits** = differing logit elements: 52 on the fused CIFAR model, 352 unfused; 414 trained, 634
  overall.
- **Max** = largest |difference| in LSB: 1 on every fused trained graph, 2 on the unfused CIFAR
  model and some controls; never more than 2.
- **Flips** = images whose argmax changes: 2 (fused CIFAR), 1 (unfused CIFAR), 0 on all MNIST
  rows; 3 trained, 1 control, 4 total.
- **Delta acc** = `acc_f64 - acc_f32`: +0.00 everywhere except +0.01 pp on the unfused CIFAR row
  (0.8268 vs 0.8267). The two CIFAR flips cancel (one image gained, one lost).

Consistency check: `acc_f32` on `cifar10-sgd-s0` is 0.8308, the same 83.08% as the per-channel row
of `tab:quant`; on `mnist-sgd-s0` it is 0.9869 = 98.69%. The seed-1 MNIST checkpoint (97.14% here,
97.16% fp32) is the under-converged seed of Section 4.1.

The controls' extra facts: 0 zero points and 0 biases differ anywhere; **2 int8 weights** differ,
which is one weight of one untrained checkpoint (`mnist_cnn-randinit-s2`) counted in its fused and
unfused graph, where `round(w / scale)` crossed a boundary because `scale` moved by one float32
ulp. The blast-radius measurement in `tflm_mismatch.md` predicted ~30 of 810 CIFAR biases might move
by +/-1; the sweep found 0 across all graphs.

## 3.5 Why argmax agreement is a bad acceptance test

**Simple:** If you only check "did both programs pick the same class?", you would have passed this
bug 99.98% of the time and declared the port correct. The disagreement lives in the numbers behind
the class, and it occasionally does change the class, just not on your test day.

**Advanced:** Of the 236 divergent images, 232 keep their class; of the 80,000 trained-graph images,
3 flip. A 1,000-image spot check has an expected 0.04 flips on the fused CIFAR model, so "1000/1000
argmax agreement" carries almost no evidence about integer equivalence. The MNIST case is sharper:
all 34 multipliers differed and the port still produced identical logits on 10,000 images, while
seeds 1 and 2 of the same recipe differ on 3 and 1 images. Agreement was a property of one
checkpoint, not of the construction. This is why the paper defines bit-exactness on every int8 logit
of every image, and why Chen (2026) argues on GPU kernels that tolerance-based conformance misses
whole fault classes.

## 3.6 The rule

**Simple:** Before you compute any integer multiplier, round every scale to the 32-bit float the
model file will store. Then your multipliers are the ones every other reader of that file will
compute, and you agree with them exactly.

**Advanced:** `mcugrad/quant/quantize.py::_f32(v) = struct.unpack("<f", struct.pack("<f", v))[0]`
applied in `act_qparams` (activation scales) and `_weight_scales` (weight scales) at creation. Then
`quantize_multiplier(s_x * s_w[c] / s_y)` is evaluated on exactly the three doubles TFLM's
`Prepare()` will see, so identical arithmetic is by construction rather than by measurement.
Locked in by `tests/test_quant_scales.py`: every stored `quant["scale"]` must be float32-exact, and
recomputing `(mult, shift)` from the float32 scales read back out of the exported flatbuffer must
reproduce the baked ones exactly. Blast radius, measured: 0 of 9,064 MNIST and 0 of 36,992 CIFAR int8
weight bytes changed; activation zero points unaffected; every `firmware/generated/*/model.c`
constant block changed slightly (6 lines in `mnist_cnn/model.c`); no measured accuracy, arena or
mismatch count moved (`MILESTONE_5.md` "Nothing moved", `MILESTONE_6.md` "Re-run after the
float32-scale fix"). After the rule: host TFLM agrees with the generated C on every logit of every
emitted image, 1,000/1,000 MNIST (0/10,000 elements) and 400/400 CIFAR (0/4,000 elements), accuracy
98.20% and 83.25% on the emitted sets for both runtimes, through pad, conv-ReLU, depthwise and
pointwise conv, pooling, reshape and fully-connected.

## 3.7 What the rule does not cover

**Simple:** This rule makes you agree with TensorFlow Lite's particular way of rounding. Runtimes
that round differently will still disagree, for a different reason.

**Advanced:** The result covers one requantization scheme, TFLite's double-rounding
`MultiplyByQuantizedMultiplier` path, and the models in `tab:scale` (three architectures). It does
not address: implementations that use `TFLITE_SINGLE_ROUNDING` (which also carries a `shift > 30`
clamp mcugrad deliberately omits; unexercised, since every shift in both models is <= 0); float
requantization such as onnx2c's `roundf(acc * s) + zp` (Section 4.5: 144/10,000 differing MNIST
logits, 1,951/4,000 CIFAR, 5 argmax flips on 400 images); vendor kernels with different accumulation
orders or saturation (CMSIS-NN, ESP-NN were not run under emulation); or `add` and `softmax`, whose
float32-scale behaviour is argued from TFLite's source, not measured (neither trained model contains
them). Prior reports: the TFLite specification disclaims cross-implementation bit-exactness;
TensorFlow issue #104605 shows the same last-bit symptom on a CONV_2D re-implementation without
naming the cause; Shin (2026) finds int8 outputs agree exactly only between targets sharing an
integer kernel. The paper says "we are not aware of a prior report naming this cause", not "unknown".

---

# 4. Every other result, table by table

## 4.1 Training and seed variance (Sec. V-B)

**Simple:** The MNIST model reaches 98.70% after 5 epochs, but re-running with different random
seeds shows that 5 epochs is not enough for every seed (one seed only reached 97.16%). With 10
epochs, five seeds land tightly around 98.64%. The CIFAR-10 model reaches 83.34% after 40 epochs,
which took 42 hours because the trainer is a Python loop over C kernels on one CPU core; that is
fine for a system whose job is to be verified, not to be fast. Two more CIFAR-10 seeds reached
84.41% and 83.90%, so the three seeds average 83.88%, and the deployed seed happens to be the
lowest of the three: the int8 numbers later in the paper were not measured on a lucky draw.

**Advanced:** Recipe for all models (`bench/train.py`): SGD, momentum 0.9, lr 0.05, batch 64,
per-step cosine schedule; MNIST no weight decay, no augmentation; CIFAR-10 weight decay 5e-4, random
crop from a 4-pixel pad and horizontal flip, 40 epochs. Seed 0 checkpoints are deployed. Logs record
seed, git SHA and dataset SHA-256 (`results/logs/<run>.jsonl`, `results/train_curves.csv`).

| Run | Epochs | Best val | Best epoch | Final train acc | Wall | Macro |
|---|---|---|---|---|---|---|
| mnist-sgd-s0 (deployed) | 5 | 98.70% | 5 | 99.09% | 1.1 h | `\TrainMnistSgdSZeroBestVal` |
| mnist-sgd-s1 | 5 | 97.16% | 5 | 96.83% | 2.2 h | |
| mnist-sgd-s2 | 5 | 98.77% | 5 | 98.78% | 2.2 h | |
| 5-epoch spread, N=3 | | mean 98.21 +/- 2.26% (95% t), std 0.91 pp | | | | `\SeedsMnistSgd*` |
| mnist-sgd-e10-s0..s4 | 10 | 98.88 / 98.01 / 98.86 / 98.72 / 98.75% | 8,8,8,8,9 | 99.47 / 98.15 / 99.12 / 99.02 / 99.24% | 3.3-3.4 h each | `\TrainMnistSgdEOneZero*` |
| 10-epoch spread, N=5 | | mean 98.64 +/- 0.45%, std 0.36 pp, min 98.01, max 98.88 | | | | `\SeedsMnistSgdEOneZero*` |
| cifar10-sgd-s0 (deployed) | 40 | 83.34% | 40 | 84.47% | 42.3 h | `\TrainCifarOneZeroSgdSZero*` |
| cifar10-sgd-s1 (resumed once, momentum reset) | 40 | 84.41% | 40 | 85.65% | 56.5 h | `\TrainCifarOneZeroSgdSOne*` |
| cifar10-sgd-s2 (resumed once, momentum reset) | 40 | 83.90% | 39 | 85.48% | 56.5 h | `\TrainCifarOneZeroSgdSTwo*` |
| CIFAR-10 spread, N=3 | | mean 83.88 +/- 1.33% (95% t), std 0.54 pp, min 83.34 (seed 0, deployed), max 84.41 | | | | `\SeedsCifarOneZeroSgd*` |
| cifar10_resnet-sgd-s0 (resnet8, resumed twice, momentum reset) | 40 | <!-- macro:TrainCifarOneZeroResnetSgdSZeroBestVal -->86.11% (epoch <!-- macro:TrainCifarOneZeroResnetSgdSZeroBestEpoch -->38) | 40 | <!-- macro:TrainCifarOneZeroResnetSgdSZeroFinalTrainAcc -->88.05% | <!-- macro:TrainCifarOneZeroResnetSgdSZeroWallHours -->101.7 h | `\TrainCifarOneZeroResnetSgdSZero*` |

Why 5-epoch MNIST is not seed-robust: seed 1's first logged batch loss was 3.90 against 3.02 for
seed 2 (ln 10 = 2.30 is chance), its epoch-1 mean loss (0.536) is 3x the other seeds' (0.168, 0.185),
and after 5 epochs its training accuracy is still 96.83%: it is under-converged under the fixed
5-epoch cosine schedule, not converged to a worse minimum (`MILESTONE_2.md`). With 10 epochs the
same recipe gives std 0.36 pp and worst seed 98.01%, so the short schedule, not seed 1 itself, caused
most of the spread. The 95% interval is a t-interval: `t_{0.975, N-1} * std / sqrt(N)`, with
t = 4.303 for N=3 (hence the wide +/- 2.26) and 2.776 for N=5 (`bench/make_tables.py`).

**The checkpoint-selection bound.**
**Simple:** Every run keeps whichever epoch scored best on the test images, and those same test
images are the only "validation" set there is. Picking the best of many tries on the exam you report
can make a score look better than it is. Here it cannot matter much: on every finished run the best
epoch and the last epoch are within <!-- macro:TrainBestFinalMaxGap -->0.11 percentage points of each other.
**Advanced:** `bench/train.py` has no separate validation split; `val_acc` in `results/logs/*.jsonl`
is the 10,000-image test split, and the deployed `.mcg` is the best-`val_acc` epoch. To bound the
optimism of that selection, `bench/make_tables.py` computes, for every run that `run_complete`
accepts, `best_val_acc - final_epoch_val_acc`, and emits the maximum over all completed runs as
`\TrainBestFinalMaxGap` (currently <!-- macro:TrainBestFinalMaxGap -->0.11 pp, from ResNet-8). The paper's sentence (Sec. V-B, and the journal
version's training subsection): "Every run keeps the checkpoint with the best accuracy on the test
split, which also serves as the validation set; on every completed run, best and final-epoch
accuracy differ by at most 0.11 pp, so this selection does not inflate the reported numbers." A
reviewer's residual objection is legitimate and small: the bound says the *epoch choice* is worth at
most 0.11 pp, not that the recipe was tuned blind to the test set. Compare the sizes involved: the
seed spread is 0.36 to 0.91 pp std, and the binomial half-width at n = 10,000 is 0.22 pp (MNIST) and
0.73 pp (CIFAR), so the selection effect is below everything else the paper already refuses to
resolve.

The CIFAR-10 seed spread (completed 2026-09-27): seeds 0, 1, 2 reach 83.34, 84.41 and 83.90%,
mean 83.88 +/- 1.33% (95% t-interval, t = 4.303 for N=3), std 0.54 pp. Two points to make when
presenting it. First, the deployed seed 0 is the lowest of the three, so every int8, footprint and
bit-exactness result downstream was measured on the least favourable checkpoint, not a lucky one.
Second, seeds 1 and 2 were interrupted by a host reboot after epoch 29 and each resumed once from
its epoch-29 best-validation checkpoint with the learning-rate schedule and data order replayed
exactly and SGD momentum reset to zero (the paper footnotes this). Their wall-clock (56.5 h each)
is therefore not comparable with seed 0's 42.3 h. Seed 1's best epoch is its last (40); seed 2 peaks
at epoch 39 and ends 0.01 pp lower, within the checkpoint-selection bound above.

ResNet-8 finished (best val 86.11% at epoch 38 of 40, fp32, one seed, selected on the test split; it is
not quantized or deployed, and the paper makes no MLPerf Tiny claim). Its best-minus-final gap is the
0.11 pp that sets `\TrainBestFinalMaxGap`. `bench/make_tables.py::run_complete` still emits a `Train*` or
`Seeds*` macro only when `results/logs/<run>.jsonl` has logged as many epochs as its header planned,
which is why ResNet-8 was PENDING while it ran. It was interrupted by host reboots twice (after epochs 13
and 32), resumed from its epoch-10 and epoch-32 best-validation checkpoints (epochs 11 to 13 discarded and
re-run), and momentum was reset at each resume; the run log has the original header plus two resume
headers. Wall-clock: MNIST epochs took 600-940 s
on a shared machine; CIFAR-10 about 3,800-7,800 s per epoch for `cifar_mobilenet` and 8,300-15,000 s
for the ResNet-8 run. Those times are not the current speed: the fp32 training kernels were later
rewritten with bit-identical fast paths (per-element Python loops in BatchNorm and relu moved to C, conv
loops reordered; `bench/profile_train.py` profiles a step, and `tests/test_train_bitexact.py` pins
identical parameter digests), so a re-run would be faster and produce the same numbers. No committed CSV
records the speed-up. The paper's sentence: "adequate for a verification vehicle and inadequate as a
training framework, and we make no claim for it as one."

## 4.2 IR pass verification numbers (Sec. III "Graph IR")

Covered in Section 2.6. The headline sentence: "On both trained models the trace is bit-identical
to eager, and after all passes every image keeps its eager argmax; BatchNorm folding and fusion
change only last bits, as reassociation must (maximum relative logit error 7.2e-4 and 1.4e-4)."
`\IrMnistCnnDceMaxRelErr` = 7.2e-4, `\IrCifarMobilenetDceMaxRelErr` = 1.4e-4.

## 4.3 Planner numbers (Sec. III "Memory planner", Sec. V-D ablations)

Covered in Section 2.8. Headline: arena 7,840 / 20,480 / 49,152 B = LOAD bound on all three graphs;
without the planner 13,328 / 66,688 / 114,752 B; savings 41.2% / 69.3% / 57.2%. The residual graph is
random-init only (no accuracy is reported for it in the planner context); its training run is the
PENDING ResNet-8 result above.

## 4.4 Quantization accuracy and host bit-exactness (Sec. V-C, `tab:quant`)

**Simple:** Turning the models into int8 costs essentially nothing: 98.69% vs 98.70% on MNIST,
83.08% vs 83.34% on CIFAR-10, and those differences are smaller than the noise you would get from
just retraining with a different seed or testing on a different 10,000 images. The generated C
gives exactly the same answers as the simulator on every image, so these are the C program's
accuracies.

**Advanced (`paper/tables/quant.tex`, `results/quant.csv`, `results/host_bitexact.csv`):**

| Model | Scheme | Calib. n | fp32 | int8 | Drop (pp) | C != sim / n |
|---|---|---|---|---|---|---|
| mnist_cnn | per_channel | 512 | 98.70 | 98.69 | 0.01 | 0 / 1,000 |
| mnist_cnn | per_tensor | 512 | 98.70 | 98.71 | -0.01 | 0 / 1,000 |
| cifar_mobilenet | per_channel | 512 | 83.34 | 83.08 | 0.26 | 0 / 1,000 |
| cifar_mobilenet | per_tensor | 512 | 83.34 | 83.21 | 0.13 | 0 / 1,000 |

Full 10,000-image test sets, seed 0, int8 through the bit-exact simulator with C kernels
(`bench/bench_quant.py`, `make m5-quant`, `make m5-quant-cifar`). 95% binomial half-widths at
n=10,000: 0.22 pp for MNIST (p ~ 0.987) and 0.73 pp for CIFAR-10 (p ~ 0.83)
(`\QuantIntPerChannelAccCi`, `\QuantCifarMobilenetIntPerChannelAccCi`); the binomial standard error
at p=0.83 is 0.38 pp. Every drop in the table is inside its half-width, and all are smaller than the
seed spread of Section 4.1 (0.36 pp std even for the well-converged 10-epoch MNIST recipe). Hence
the exact claim: "the int8 artifacts lose no accuracy that one seed and one test set can detect."
Per-channel vs per-tensor: per-tensor came out 2 images ahead of per-channel on MNIST (and 1 image
ahead of fp32) and 13 images ahead on CIFAR, both inside noise; the expected depthwise collapse of per-tensor weights (Krishnamoorthi Table 3:
MobileNet-v1 per-layer 0.001 vs per-channel 0.591 on ImageNet) does not appear because the published
collapses are on 1.0x-width ImageNet MobileNets with 1,024 channels and BN gamma spread over orders
of magnitude, and this network is 16-128 channels wide. The paper does *not* claim per-tensor is
free in general. Per-layer weight-only sensitivity (`layer_sensitivity`: round only that node's
weights, keep everything else fp32): largest |drop| 0.15 pp (`relu_10`, per-channel, CIFAR); MNIST
head 0.05 pp; signs mixed; no depthwise layer stands out.

Host bit-exactness (`bench/bench_codegen.py`, `make m6-codegen`): the generated `model.c`, built
with `cc -O2 -std=c99 -Wall -Wextra -pedantic -Werror`, versus `mcugrad.quant.sim.run_int8`:

| Model | Images | Mismatches | int8 acc (emitted C) |
|---|---|---|---|
| mnist_cnn | 1,000 | 0 | 98.20% (982/1000) |
| cifar_mobilenet_randinit | 200 | 0 | 9.50% (chance, kernel coverage only) |
| cifar_mobilenet | 1,000 | 0 | 82.90% (829/1000) |
| mnist_cnn_nofuse | 1,000 | 0 | 98.10% |
| cifar_mobilenet_nofuse | 1,000 | 0 | 82.70% |

"Mismatch" = an image whose argmax or any int8 logit differs. Three independent paths agree on
CIFAR: `bench_quant` simulator 0.8290 on the first 1,000 test images, `bench_codegen` host C
`int8_acc=0.829` with 0 byte mismatches, and the firmware host harness `correct=829`
(`MILESTONE_5.md`, "Cross-check against M6"). The 82.90% (first 1,000 images) and 83.08% (all
10,000) are different subsets, not a discrepancy. Note `cifar_mobilenet`'s emitted flash test set
is 400 images (`--emit-n 400`) because 1,000 CIFAR images (3,073,000 B of const data) fit neither
board; verification still covers 1,000.

## 4.5 Footprint (Sec. V-D, `tab:device`)

**Simple:** How much flash and RAM does each approach need on each board? mcugrad's generated C is
the smallest on both counts against TFLM; against onnx2c (another code generator) flash is about the
same but RAM is a fraction, because onnx2c had to compute in float for this model.

**Advanced (`paper/tables/device.tex`, KB, from linked ELFs via `size -A` in `results/sizes/`,
`bench/collect_static.py`; all values [R]):**

| Board | Runtime | Model | Model-only flash | Static RAM | Arena |
|---|---|---|---|---|---|
| rp2040 | mcugrad | cifar_mobilenet | <!-- macro:FlashModelOnlyRpCifarMobilenet -->100 | <!-- macro:StaticRamRpCifarMobilenet -->31 | 20 |
| rp2040 | mcugrad | mnist_cnn | <!-- macro:FlashModelOnlyRpMnistCnn -->54 | <!-- macro:StaticRamRpMnistCnn -->23 | 8 |
| esp32s3 | mcugrad | cifar_mobilenet | 238 | 37 | 20 |
| esp32s3 | mcugrad | mnist_cnn | 200 | 29 | 8 |
| rp2040 | tflm (CMSIS-NN) | cifar_mobilenet | 222 | 110 | (run-time) |
| rp2040 | tflm (CMSIS-NN) | mnist_cnn | 172 | 65 | |
| esp32s3 | tflm (ESP-NN) | cifar_mobilenet | 359 | 113 | |
| esp32s3 | tflm (ESP-NN) | mnist_cnn | 287 | 68 | |
| rp2040 | tflm_ref | cifar_mobilenet | 187 | 110 | |
| rp2040 | tflm_ref | mnist_cnn | 149 | 65 | |
| esp32s3 | tflm_ref | cifar_mobilenet | 325 | 113 | |
| esp32s3 | tflm_ref | mnist_cnn | 272 | 68 | |
| rp2040 | onnx2c (QDQ float) | cifar_mobilenet | 103 | 203 | 192 |
| rp2040 | onnx2c (QDQ float) | mnist_cnn | 56 | 95 | 80 |
| esp32s3 | onnx2c (QDQ float) | cifar_mobilenet | 242 | 209 | 192 |
| esp32s3 | onnx2c (QDQ float) | mnist_cnn | 200 | 101 | 80 |

Definitions, each a reviewer point that was fixed:

- **Model-only flash** = whole-image `flash_bytes` minus the embedded test set
  (`TESTSET_N * (MODEL_INPUT_BYTES + 1)`: 785,000 B for 1,000 MNIST images, 1,229,200 B for 400
  CIFAR images). The reviewer caught that the raw flash column (818 KB for mcugrad MNIST, 939 KB for
  TFLM) was dominated by 767 KB of test images and made the runtimes look comparable. The test set is
  identical across runtimes, so subtracting it isolates code plus weights, the MicroNets convention.
  Limitation stated: derived by subtraction rather than from a linker map.
- **Static RAM** = `.data + .bss` plus the small RAM sections beside them (`.ram_vector_table` on
  RP2040; `.dram0.data + .dram0.bss + .noinit` on ESP32-S3); excludes heap and stack reservations
  and ESP32 IRAM code (55,479 B mcugrad / 55,563 B TFLM, IDF runtime, identical across models).
- **Arena** = `MODEL_ARENA_BYTES` for mcugrad (7,840 / 20,480 B). TFLM's arena is a compile-time
  *capacity* (shipped as `4 * planner_peak + 16 KiB`: 47,744 / 98,304 B) and its actual requirement
  is only known at run time (`arena_used_bytes()` 10,368 / 46,800 B on the host, which also holds
  per-tensor metadata, so not a planner comparison). onnx2c's "arena" is the sum of its static
  tensor unions (81,600 / 197,120 B), already inside its static RAM.
- **`.text`** on RP2040 `mnist_cnn`: 36 KB straight-line C vs 136 KB interpreter plus kernels
  (`\TextRpMnistCnn`, `\TextRpTflmMnistCnn`). "The difference is code."

Reading the RP2040 rows: <!-- macro:FlashModelOnlyRpMnistCnn -->54 vs <!-- macro:FlashModelOnlyRpTflmMnistCnn -->173 KB (3.3x) model-only flash and <!-- macro:FlashModelOnlyRpCifarMobilenet -->100 vs <!-- macro:FlashModelOnlyRpTflmCifarMobilenet -->224 KB for CIFAR; static RAM
23 vs 65 KB and 31 vs 110 KB. With TFLM's arena tightened to its host-measured 10,368 B, static RAM is
28 KB (`\StaticRamRpTflmMnistCnnTightArena`; 29,160 B), the fairest RAM comparison, with the caveat
that the 32-bit device requirement may differ and must be confirmed on a board. **TFLM with
reference kernels** instead of CMSIS-NN/ESP-NN is smaller (149 / 187 KB on RP2040), so the vendor
kernels account for only part of the gap (23 KB of the 120 KB on MNIST) and the interpreter for the
rest; static RAM barely moves (it is the arena). The ESP32-S3 rows show the same ordering with
larger absolute figures on both sides (IDF runtime). All 16 images link; the ESP32-S3 TFLM
`cifar_mobilenet` image needed a custom 3 MB `factory` partition because it overflowed the default
1,536,000 B `SINGLE_APP_LARGE` partition by 61,120 B, while the mcugrad build of the same model and
images fit with 64,573 B to spare (`results/notes/esp32s3_build.md`).

Raw bytes for the record (RP2040 `mnist_cnn`): mcugrad flash 837,952 / RAM 23,880; TFLM 961,368 /
66,536; tight-arena TFLM 29,160 RAM; model-only 52,952 vs 176,368 B. CIFAR: 1,325,640 / 31,720 vs
1,456,800 / 112,296; model-only 96,440 vs 227,600 B. ESP32-S3 `mnist_cnn`: 989,187 / 29,956 vs
1,079,351 / 69,924; CIFAR 1,471,427 / 37,796 vs 1,597,003 / 115,708. Published interpreter-overhead
context: MCUNet, EON, MLonMCU, MicroFlow (Section 1.4); no published figure exists for a Cortex-M0+.

**onnx2c and why it had to use QDQ float (`results/notes/onnx2c_baseline.md`).** onnx2c (commit
`a037acc`, ONNX v1.19.0) compiles ONNX to a single C file, AOT, no allocator, so it is the natural
"other code generator" baseline. But its integer operators cannot express this graph: `QLinearConv`
rejects non-scalar (per-channel) weight scales (`// TODO: Support per-channel quantization`), and
`ConvInteger` rejects `group != 1`, so no depthwise. Re-quantizing to per-tensor would be a different
model and depthwise would still be missing. So `bench/export_onnx.py` (hand-encoded protobuf, no
`onnx` package) exports the identical int8 weights, biases, scales and zero points in ONNX
quantize-dequantize form: `DQ(int8 act) -> Conv(f32, DQ(w), DQ(b)) -> [Relu] -> Q(y_scale, y_zp)`.
onnx2c compiles that to **float32 convolutions over weights dequantized into RAM at run time**, with
requant `roundf(x / y_scale) + zp`, linking libm. Consequences: storage matches mcugrad (int8 weights
in flash, int8 at every requant point, int8 I/O) so flash is close (+4.6 KB MNIST, +9.2 KB CIFAR on
RP2040), but static RAM is 3.3x to 6.6x mcugrad's and above TFLM's, because f32 intermediates are 4x
the int8 bytes and the dequantized f32 weights need RAM buffers; even a perfect planner could not
recover the 4x. Rows are labelled `quant=int8_qdq`, not `int8`. Host cross-check
(`bench/compare_onnx2c_host.py`): MNIST 1,000/1,000 argmax, 873/1,000 identical logit vectors,
144/10,000 differing elements (max 1); CIFAR 395/400 argmax, 1/400 identical, 1,951/4,000 elements
(max 3), top-1 333 vs 334. The paper's reading: "the same portability hazard as Sec. V-A, with a
larger cause. Against a code generator, the footprint advantage of mcugrad is therefore in RAM, from
integer kernels and a planned arena, not in flash." onnx2c's C is not `-Werror`-clean under the
repo's flags (one `-Wunused-parameter`).

## 4.6 Fusion and planner ablations (Sec. V-D, `tab:ablations`, `results/ABLATIONS.md`)

**Simple:** Turn each optimization off and measure what it cost. Without the planner the scratch
memory grows 1.7x to 3.4x. Without fusion the scratch memory grows 60%, flash grows, and accuracy
drops a tenth or two of a point because the int8 model rounds three times per layer instead of once.

**Advanced (`paper/tables/ablations.tex`, KB, [R] for flash):**

| Board | Model | Fusion | Planner | Arena | Model-only flash |
|---|---|---|---|---|---|
| rp2040 | cifar_mobilenet | on | on | 20 | 102 |
| rp2040 | cifar_mobilenet | off | on | 32 | <!-- macro:FlashModelOnlyRpCifarMobilenetNofuse -->124 |
| rp2040 | mnist_cnn | on | on | 8 | 52 |
| rp2040 | mnist_cnn | off | on | 12 | 54 |
| esp32s3 | cifar_mobilenet | on | on | 20 | 238 |
| esp32s3 | cifar_mobilenet | off | on | 32 | 259 |
| esp32s3 | mnist_cnn | on | on | 8 | 200 |
| esp32s3 | mnist_cnn | off | on | 12 | 201 |

**Planner off** = `no_planner` (one 16-byte-aligned slot per tensor): arena 13,328 B (MNIST) and
66,688 B (CIFAR), +70.0% and +225.6%, i.e. planning saves 41.2% and 69.3%, and 57.2% on resnet8.
Same buffer list, so this is purely the planner's doing.

**Fusion off** = the same pipeline with `ir.passes.fuse` removed, so `conv2d`/`matmul`, `bias_add`
and `relu` survive as separate int8 nodes, each with its own calibrated output scale and its own
per-channel requantization table, as an unfused runtime would execute them. Both variants are
emitted, host bit-exact against the simulator (0 mismatches, Section 4.4) and cross-built for both
boards, so a real binary stands behind every row. Structural cost (`results/ABLATIONS.md`):

| Model | Fusion | Nodes | C ops | Buffers | Arena (B) | Weights (B) | Biases (B) | Requant tables (B) | model.c (B) |
|---|---|---|---|---|---|---|---|---|---|
| mnist_cnn | on | 8 | 7 | 6 | 7,840 | 9,064 | 136 | 272 | 52,425 |
| mnist_cnn | off | 13 | 12 | 11 | 12,544 | 9,064 | 368 | 736 | 55,629 |
| cifar_mobilenet | on | 16 | 15 | 14 | 20,480 | 36,992 | 3,240 | 6,480 | 207,011 |
| cifar_mobilenet | off | 43 | 42 | 41 | 32,768 | 36,992 | 9,680 | 19,360 | 245,038 |

Fusion changes no weight bytes. The arena grows by exactly 60.0% on both models
(`\Codegen*NofuseArenaPct`), and RP2040 static RAM grows by exactly that delta (+4,704 and +12,288 B:
the arena is `.bss`, nothing else changed). Flash grows by the extra bias and `(mult, shift)` tables
plus the `mg_affine_s8` code: +1,840 / +24,520 B on RP2040. **Accuracy** on identical 1,000 images:
MNIST 98.20 -> 98.10% (-0.10 pp), CIFAR 82.90 -> 82.70% (-0.20 pp), from the extra rounding to int8
at each unfused node (three requants where the fused node pays one). Small, in the direction the
arithmetic predicts, and honestly reported: "It is not free to skip fusion." Latency for every
ablation row is PENDING DEVICE; the emulated instruction ratios (next section) are the only work
measure available.

## 4.7 QEMU emulation (Sec. V-E, `results/notes/emulation.md`, `results/emulated.csv`)

**Simple:** With no board, the team ran the real cross-compiled firmware inside QEMU, a CPU
emulator, on both instruction sets. Two things came out: every image produced exactly the same
int8 outputs as on the laptop, and the generated code executes 2 to 4 times fewer instructions than
TFLM. Instruction counts are not time; a real chip's memory speed and pipeline could change the
ratio, so this is evidence of less work, not a latency claim.

**Advanced (all counts [R]):**

*Machines.* ARMv6-M: QEMU 11.1.1 `-M microbit` (nRF51, Cortex-M0 CPU model) with flash and SRAM
raised to the Pico's 2 MB / 264 KB (`-global nrf51-soc.flash-size=0x200000 -global
nrf51-soc.sram-size=0x42000`). The M0 model faults on any ARMv7-M instruction (a probe executing
`udiv` hard-faulted, while the `mps2-an385` Cortex-M3 machine ran it silently), so completing every
run is direct evidence the binaries (model, newlib-nano, libgcc `__aeabi_lmul`, `__aeabi_uldivmod`,
`__udivsi3`, `__clzdi2`) are ARMv6-M-only. Bare-metal port in `firmware/qemu/armv6m/` (vector table,
0xA5 stack paint, semihosting output), RP2040 Release flags `-mcpu=cortex-m0plus -mthumb -O3`. TFLM
build: pico-tflmicro `dfea53b` filtered as the RP2040 `TFLM_KERNELS=reference` build filters it
(no `cmsis_nn/`, upstream reference `conv/depthwise_conv/fully_connected/pooling.cc` from tflite-micro
`87d5152`, SHA-256 pinned). Xtensa: the actual ESP-IDF v5.5.5 application images (bootloader,
FreeRTOS, both cores) under Espressif `qemu-system-xtensa` 9.2.2 `-M esp32s3 -icount shift=0`, at
`-O2` (`CONFIG_COMPILER_OPTIMIZATION_PERF`).

*How instructions were counted.* ARM: a 100-line TCG plugin (`firmware/qemu/insn_count.c`, API v7)
with an inline per-instruction counter written into `r0` when the guest executes `emu_icount`'s `bx
lr`; `bench_cycles()` is `emu_icount()`, so the harness's unmodified `c1 - c0` is an exact retired
instruction count. Self-check before every batch on a loop of exactly 2n instructions:
`d2 - d1 = 1,998,000 = expected`, harness overhead 6 instructions, exact and repeatable. Xtensa: no
plugin support in Espressif's QEMU, so `bench_cycles()` = `RSR CCOUNT`; under `-icount shift=0` the
virtual clock advances 1 ns per guest instruction, and `-DBENCH_EMU_CALIBRATE` measured **one CCOUNT
tick = 25 instructions** (2,000,000 instructions -> 80,000-80,001 ticks; 8,000,000 -> 320,043). So
`instr = 25 x CCOUNT delta`, +/-25 quantisation, both cores counted (core 1's FreeRTOS tick ISR,
about 0.02% of the count), and not bit-reproducible run to run (tens to hundreds of instructions).
CCOUNT is therefore *not* cycles here.

*Correctness.* All 12 (ISA x runtime x model) runs: every image's int8 logit vector identical to
the host build (`logits_identical_vs_host` = n/n): mcugrad `mnist_cnn` 1000/1000 and
`cifar_mobilenet` 400/400 on both ISAs, fused and unfused, and TFLM-reference likewise. Accuracies
equal the host's: 982/1000, 981/1000 (nofuse), 333/400, 332/400 (nofuse). So the 64-bit
requantization path, including the libgcc helpers on Cortex-M0, is exact on both targets.

*Work counts (median per inference, millions of instructions):*

| | ARMv6-M mcugrad | ARMv6-M TFLM-ref | ratio | Xtensa mcugrad | Xtensa TFLM-ref | ratio |
|---|---|---|---|---|---|---|
| mnist_cnn | <!-- macro:EmuArmMcugradMnistCnnMInstr -->2.7 (2,732,632) | <!-- macro:EmuArmTflmMnistCnnMInstr -->10.0 (9,951,694) | <!-- macro:EmuArmRatioMnistCnn -->3.64x | <!-- macro:EmuXtMcugradMnistCnnMInstr -->2.9 (2,889,975) | <!-- macro:EmuXtTflmMnistCnnMInstr -->24.3 (24,290,625) | <!-- macro:EmuXtRatioMnistCnn -->8.41x |
| cifar_mobilenet | <!-- macro:EmuArmMcugradCifarMobilenetMInstr -->16.1 (16,101,414) | <!-- macro:EmuArmTflmCifarMobilenetMInstr -->49.2 (49,151,339) | <!-- macro:EmuArmRatioCifarMobilenet -->3.05x | <!-- macro:EmuXtMcugradCifarMobilenetMInstr -->19.0 (19,031,475) | <!-- macro:EmuXtTflmCifarMobilenetMInstr -->142.6 (142,616,525) | <!-- macro:EmuXtRatioCifarMobilenet -->7.49x |
| mnist_cnn nofuse | <!-- macro:EmuArmMcugradMnistCnnNofuseMInstr -->4.0 | | <!-- macro:EmuArmNofuseRatioMnistCnn -->1.48x vs fused | <!-- macro:EmuXtMcugradMnistCnnNofuseMInstr -->3.6 | | <!-- macro:EmuXtNofuseRatioMnistCnn -->1.26x vs fused |
| cifar_mobilenet nofuse | <!-- macro:EmuArmMcugradCifarMobilenetNofuseMInstr -->24.5 | | <!-- macro:EmuArmNofuseRatioCifarMobilenet -->1.52x vs fused | <!-- macro:EmuXtMcugradCifarMobilenetNofuseMInstr -->24.3 | | <!-- macro:EmuXtNofuseRatioCifarMobilenet -->1.28x vs fused |

`\EmuRatioMin` = <!-- macro:EmuRatioMin -->3.1, `\EmuRatioMax` = <!-- macro:EmuRatioMax -->8.4, `\EmuRuns` = <!-- macro:EmuRuns -->12. The low end is ARMv6-M, the
high end Xtensa; the Xtensa ratios are the ones to caveat, because that image is the ESP-IDF `-O2` build
and the paper does not explain why the ratio is larger there (`results/notes/emulation.md`, caveat 4).
Stack high-water: ARM 560 B mcugrad `mnist_cnn` and 604 B `cifar_mobilenet` (568 B cifar nofuse) vs 1,128 B
TFLM; ESP main task 1,528 vs 2,128 B (neither is the device figure; `results/emulated.csv`
`stack_bytes`).

*Why the mcugrad counts fell.* Only the mcugrad rows changed (TFLM rows were not re-run and reproduce
exactly): `mg_srdhm` now uses the closed form `floor((a*b + 2^30) >> 31)` (equivalence argued in
`mg_int8.h`; on ARMv6-M four 16x16 products in 32-bit arithmetic replace `__aeabi_lmul`), per-channel
requant parameters are computed once per channel, and conv/1x1/fc run output-channel pairs outer. Logits
stayed identical to the host on every image of every run (commit `5f51cf3`; ARMv6-M `mnist_cnn`
3,917,679 -> 2,732,632 and `cifar_mobilenet` 18,213,356 -> 16,101,414 instructions per image, from that
commit message and `results/emulated.csv`). That is why the ratios moved from 2.2-4.3x to the values
above.

*Why not comparable across ISAs, and why not latency.* Different ISAs and different flags (`-O3`
ARM vs `-O2` ESP-IDF), so compare only within an ISA (mcugrad itself executes about 1.06x and 1.18x the
instructions on LX7 that it does on ARMv6-M, fused; derived from `results/emulated.csv`). QEMU models no flash wait states, no XIP cache (which
dominates real RP2040 latency for weights and the test set), no pipeline, no bus contention, no
second core on ARM; Cortex-M0+ spends 1 cycle on most ALU ops, 2 on loads/stores and taken branches,
so CPI differs between runtimes and an instruction ratio is not a latency ratio. The ARM machine is
QEMU's Cortex-M0 model, not an RP2040: it links libgcc instead of pico-sdk's hardware-divider,
int64 and ROM-memcpy wrappers. TFLM here means portable reference kernels, so the comparison isolates
interpreter and kernel-structure overhead from vendor SIMD; CMSIS-NN and ESP-NN latency still needs a
board. These numbers never enter `results/device.csv`.

---

# 5. Baselines and related work, explained

Paper section II. Sources: `paper/notes/research_runtimes.md`, `research_planner_quant.md`,
`research_methodology.md`, `research_round2.md`, `paper/refs.bib`.

## 5.1 Runtimes and code generators

| System | Simple | Advanced (what it is, how mcugrad differs) |
|---|---|---|
| **TFLM** (TensorFlow Lite for Microcontrollers, David et al. MLSys 2021) | Google's standard MCU runtime: a model file plus an interpreter on the chip. | Parses a flatbuffer at start-up, dispatches through an op resolver, plans the arena once at `AllocateTensors()` with size-descending first-fit; optional vendor kernels. Reference (portable C) and vendor builds both used as baselines here. mcugrad has no interpreter and no model file on the device; it agrees with TFLM bit for bit after the scale rule. |
| **CMSIS-NN** (Lai et al. 2018) | Arm's hand-tuned math kernels for Cortex-M. | Fixed-point kernels, now TFLite-int8-compatible, using DSP/SIMD instructions; the 4.6x speed-up is on a Cortex-M7 with SIMD. On the M0+ (no SIMD, no MLA) no figure is published; the RP2040 `tflm` rows link CMSIS-NN through pico-tflmicro. mcugrad emits scalar C, so a CMSIS-NN latency gap would mix kernel quality with interpreter overhead, which is why `tflm_ref` exists. |
| **ESP-NN** (Espressif) | Espressif's optimised kernels for its chips. | Xtensa assembly using the S3's PIE/SIMD extension; the `esp-tflite-micro` component pulls it in. Vendor README reports 2300 -> 54 ms on person detection. Not exercised under QEMU; the ESP32-S3 `tflm` rows link it. |
| **onnx2c** (Kraiskil) | Another tool that turns a model into one C file. | ONNX-to-C AOT generator, no allocator, static tensor unions, links libm. Cannot express per-channel `QLinearConv` or depthwise `ConvInteger`, so it compiled the QDQ float form: flash close to mcugrad, RAM 3.3-6.6x, logits not bit-exact (Section 4.5). |
| **TinyEngine / MCUNet** (Lin et al. NeurIPS 2020, 2021, 2022) | MIT's co-designed network search plus a code-generating runtime. | Compile-time codegen with in-place depthwise convolution and patch-based inference, which lower peak memory by changing operator semantics (the bound itself), later extended to on-device training. Source of the "up to 65% of peak memory and 22% of latency" interpreter-overhead figure. mcugrad keeps operator semantics and trains on the host. |
| **DORY** (Burrello et al. IEEE TC 2021) | Deployer for RISC-V PULP multicore MCUs. | Constraint-programmed tiling over L1/L2 with DMA, emitting C over PULP-NN kernels. mcugrad has a single address space, no tiling. |
| **Deeploy** (Scherer et al. TCAD 2024) | Compiler for heterogeneous RISC-V MCUs. | Emits C with a fully static offline memory layout, tiling and double-buffering, targets accelerators; same static-layout goal at much larger scope. |
| **EON** (Edge Impulse, Hymel et al. 2022) | Commercial compiler that removes the TFLM interpreter. | Generates code that calls TFLM kernels directly; reports 25-55% SRAM and about 35% flash savings vs TFLM. Keeps TF training and TFLM kernels; mcugrad replaces both. |
| **MicroFlow** (Carnelos et al. 2024) | A Rust inference engine that compiles the model at build time. | Reads TFLite, static memory via Rust macros, runs on 8-bit MCUs; smaller footprint than TFLM on classic ESP32. C99 output and own training distinguish mcugrad. |
| **microTVM AOT** (Liu et al. CODAI 2022; TVM) | TVM's bare-metal mode without a graph interpreter. | AOT executor emitting C from TVM's IR; the microTVM paper reports no footprint numbers. mcugrad has no TVM/LLVM dependency. TVM's USMP is the precedent for the hill-climb planner. |
| **uTensor** (2017) | The earliest TF-to-C++ generator for Mbed. | Establishes that model-to-source generation for MCUs predates TFLM; mcugrad claims no novelty for AOT codegen. |
| **Glow** (Rotem et al. 2018), **TinyIREE** (Liu et al. IEEE Micro 2022) | General ML compilers that can reach bare metal. | Glow's low-level IR enables static memory allocation; TinyIREE is MLIR-based IREE scaled down (static library, EmitC). mcugrad's IR is a single level, one C file. |
| **NNoM**, **TinyMaix** | Lighter-weight C inference libraries. | Interpreters that build the graph at run time (NNoM) or load a `.tmdl` blob (TinyMaix, "5 files, no CMSIS-NN"). Still read a model at run time; mcugrad emits straight-line code. |
| **micrograd, tinygrad, llm.c, llama2.c** | Tiny from-scratch frameworks. | Not papers; the "small dependency-free codebase" tradition. tinygrad renders per-kernel C for a clang JIT, not a whole-model file; none has an MCU backend. llama2.c is the nearest "train in Python, infer in one C file" precedent (fp32, no MCU). |

Positioning sentence to memorise: "None of its components is new. What the single codebase buys is
a differential oracle for every stage, and one of those oracles produced the paper's main result."
Never claim "first interpreter-free" or "first static-arena" MCU codegen.

## 5.2 Memory planning literature

**Simple:** Packing tensors into one memory block is an old, hard problem (it is NP-complete). The
theoretical floor is "the most memory ever live at one instant"; simple greedy rules often reach it
on straight-line networks and can miss it badly on adversarial cases.

**Advanced:** The problem is offline dynamic storage allocation (DSA), equivalent to strip packing
with fixed x-intervals; NP-complete. **LOAD** (Buchsbaum et al. STOC 2003): the max total live size,
a lower bound; OPT = LOAD + O((h_max/LOAD)^{1/7}) LOAD, so OPT/LOAD -> 1 only when every buffer is
small relative to the load, which is *not* the MCU case (two or three tensors alive at once), yet the
bound is trivially reached for the specific chain structures here. Pisarchyk and Lee 2020 ("Efficient
memory management for deep neural net inference", the analysis behind TFLite's planners): the lower
bound is the max operator breadth; size-descending best-fit ("Greedy by Size for Offset
Calculation", their Algorithm 3) reaches it on five of six mobile CNNs and falls 8% short on DeepLab.
TFLM's own paper describes its planner as first-fit decreasing (Garey et al. 1972), so mcugrad's
`greedy` matches TFLM and its `best_fit` matches Pisarchyk-Lee. First-fit on interval graphs has a
bounded (Kierstead 1988, <= 40 omega) but at least five-fold (Kierstead, Smith, Trotter 2016) ratio,
so greedy's optimality here is a property of the graphs. Other directions: reorder the schedule
(Ahn et al. SERENITY MLSys 2020, 1.68x lower peak on irregular graphs; Liberis and Lane 2019 for
TFLite models on 512 KB), solve placement exactly (MODeL/OLLA ILP, TelaMalloc, MiniMalloc), or change
operator semantics (TinyEngine in-place depthwise, MCUNetV2 patches, vMCU, fused depthwise tiling).
TVM's USMP ships `tir.usmp.algo.hill_climb` (PR #9704, 2022), the precedent for mcugrad's
hill-climb. The paper's planner section is a correctness check, not an optimization result.

## 5.3 Quantization literature

**Simple:** The int8 recipe is TensorFlow Lite's, which descends from Google's 2018 integer-only
inference paper. Per-channel weight scales exist because big MobileNets fall apart with one scale per
layer; smarter ways to pick ranges exist and are not used here.

**Advanced:** Scheme = TFLite/LiteRT 8-bit spec: asymmetric per-tensor int8 activations, symmetric
per-channel int8 weights in [-127, 127], int32 bias at `s_x s_w`, fixed-point requant `M = 2^-n M_0`
(Jacob et al. CVPR 2018 Sec. 2.2; gemmlowp `SaturatingRoundingDoublingHighMul` "equivalent to
VQRDMULH" and `RoundingDivideByPOT`). Krishnamoorthi 2018 motivates per-channel weights (Table 3:
MobileNet-v1 8-bit per-layer 0.001 vs per-channel 0.591 vs float 0.709 top-1) and attributes the
per-layer collapse to BatchNorm-spread ranges across depthwise kernels; Sheng et al. 2018 diagnose the
same outlier-channel effect and fix it architecturally. Remedies: cross-layer equalisation and bias
correction (Nagel et al. DFQ ICCV 2019), clipping calibration (Migacz TensorRT 2017 KL; Wu et al.
2020 max/entropy/percentile/MSE; Banner et al. ACIQ NeurIPS 2019), AdaRound (Nagel et al. ICML 2020);
surveys Nagel et al. 2021 white paper and Gholami et al. 2021. mcugrad uses global min/max on 512
images and none of the remedies (Limitations). BN folding formulas: Jacob 2018 Sec. 3.2 /
Krishnamoorthi Sec. 3.2.2. Closest published small-CNN int8 MCU number: CMSIS-NN's 3-conv CIFAR-10
net at 79.9% on a Cortex-M7. Portability: Shin 2026 (int8 outputs agree exactly only between targets
sharing an integer kernel), Chen 2026 (scale representation decides cross-kernel bit-exactness on
GPUs; power-of-two scales as the fix), TF issue #104605 (same symptom, unnamed cause), TFLite spec
disclaimer. Neither Shin nor Chen measures the float64/float32 scale choice on MCU runtimes.

## 5.4 Benchmarking and differential testing

**Simple:** MLPerf Tiny defines the standard tiny-ML workloads and how to time them (median of
five runs). Differential testing means running two implementations of the same thing and treating
any disagreement as a bug; that is the tradition mcugrad's TFLM comparison sits in.

**Advanced:** MLPerf Tiny (Banbury et al. 2021): KWS DS-CNN, VWW MobileNet, IC ResNet-8 on
CIFAR-10 (85% target), AD autoencoder; latency = five runs of >= 10 s and >= 10 iterations, report the
median. mcugrad reports MNIST and CIFAR-10, not MLPerf Tiny workloads, but uses the ResNet-8 topology
(`cifar_resnet_tiny`, 78,042 params) and the median-of-runs protocol in `bench_main.c`. MLonMCU
(van Kempen et al. CODAI 2023) and EdgeMark (Hasanpour et al. JSA 2025) automate cross-toolchain
comparison; MicroNets (Banbury et al. MLSys 2021) reports model flash separately from binary size,
the convention the model-only flash column follows; Hoefler and Belli (SC'15) for medians and
stating repetitions. Differential compiler testing: NNSmith (ASPLOS 2023), Tzer (OOPSLA 2022),
DeepDiffer (QRS 2023) fuzz TVM/ONNXRuntime/TensorRT on random graphs and treat numerical mismatch as
a bug; mcugrad's TFLM check is a two-implementation differential test on hand-built models, far from
that scale, and the paper says so.

---

# 6. Limitations and honest answers (reviewer Q&A)

More questions (77, grouped by asker, with live demos and a "things NOT to claim" list): `docs/QA.md`; adversarial two-reviewer report: `paper/notes/review_internal.md`.

Sources: `paper/notes/REVIEW.md` (an adversarial external review of an earlier draft, tree at
`ea719dc`), the paper's Sec. VI, and this document's own reading. Each answer is grounded in a
committed result. The review's items that were pure factual corrections (e.g. "uint8 arena",
"best-fit by lifetime", "expected int8 logits in the test set", "conv-BN-ReLU fusion", "layout
selection per tensor", stale PENDING claims about CIFAR-10 and toolchains) have been fixed in the
current `main.tex` and are noted where relevant above.

**Q1. There are no on-device latency numbers. Is this a systems paper at all?**
Every latency, cycle-count, on-device accuracy, stack and clock cell is PENDING DEVICE because no
RP2040 or ESP32-S3 was attached to the measurement host. What *is* measured without a board: cross-
compiled, linked ELFs and their section sizes on both boards for four runtimes (`results/sizes/`),
host bit-exactness, host TFLM agreement, and QEMU runs that prove target-ISA correctness and give
deterministic instruction counts (<!-- macro:EmuRatioMin -->3.1-<!-- macro:EmuRatioMax -->8.4x fewer than TFLM-reference; ARMv6-M <!-- macro:EmuArmRatioCifarMobilenet -->3.05-<!-- macro:EmuArmRatioMnistCnn -->3.64x, Xtensa end caveated as `-O2` vs `-O3`). The paper states the gap in
the abstract, setup, results and limitations, frames the footprint and bit-exactness as the results,
and calls latency "the next measurement". The harness, parsers and flashing procedure exist and are
documented (`MILESTONE_7.md`, `MILESTONE_8.md`); Section 7.5.

**Q2. Instruction counts under QEMU are basically latency, aren't they?**
No, and the paper says so three ways: no flash wait-state, XIP-cache or pipeline model, so CPI can
differ between runtimes; counts are not comparable across ISAs (`-O3` vs `-O2`, different
instruction sets); the Cortex-M0 model links libgcc rather than pico-sdk's hardware divider and ROM
wrappers. Xtensa counts additionally include about 0.02% FreeRTOS ISR work and are quantised to 25
instructions. They are "a deterministic work count", never entered in `device.csv`.

**Q3. The main result is a bug in your own quantizer. Why is that a contribution?**
Because it was measured, not just fixed, and because the mechanism applies to any converter or
runtime that keeps float64 scales (a Python quantizer, an ONNX float64 initializer) while the
consumer reads float32 from a `.tflite`. The measurement: 26 graphs, 98,000 images, 99.1% of trained
multipliers differ, 0.22% of images change a logit, 3 change class, accuracy unchanged. The
conclusions (argmax agreement hides it; the fix is a rule) are general to TFLite's double-rounding
scheme. No prior report names the cause (TF #104605 shows the symptom; the spec disclaims
bit-exactness; Chen 2026 shows the same lever on GPUs).

**Q4. Isn't 1 LSB on 0.3% of images negligible?**
For accuracy, yes: no accuracy moved. For equivalence, no: 2 of 10,000 CIFAR-10 predictions
changed, and a deployed program that is not the program you tested cannot be certified against it.
The scale of the effect is the point: small enough to pass every accuracy and argmax test, large
enough to change predictions.

**Q5. Do the float64 vs float32 variants really differ only in the multipliers?**
Yes: across all 26 graphs, 0 biases and 0 zero points differ, and 2 int8 weights (one weight of one
untrained checkpoint, counted twice). The decisive experiment in `tflm_mismatch.md` rewrote only the
`mult_*[]` arrays and obtained 1,000/1,000 identical images and identical intermediates at all 15
tensors.

**Q6. Two models, one dataset each, tiny. Why should anyone care?**
The paper claims only what it measured: "the models in Table `tab:scale`", "three architectures and
one requantization scheme". The untrained controls (18 graphs including the MLPerf Tiny ResNet-8
topology) show the mechanism is not a property of one checkpoint. The models are verification
vehicles; mcugrad is "inadequate as a training framework, and we make no claim for it as one".

**Q7. Your accuracy claims are single-seed and single-test-set.**
Agreed, and quantified: MNIST 5-epoch spread across 3 seeds is 98.21 +/- 2.26% (seed 1
under-converged); 10-epoch across 5 seeds 98.64 +/- 0.45%. Every fp32-to-int8 and per-channel vs
per-tensor difference (0.01 to 0.26 pp) is inside the 95% binomial half-width at n=10,000 (0.22 pp
MNIST, 0.73 pp CIFAR) and smaller than seed spread, so the paper claims only "no accuracy loss that
one seed and one test set can detect". CIFAR-10 seed spread across 3 seeds is 83.88 +/- 1.33% (std
0.54 pp), again larger than any quantization difference, and the deployed seed is the lowest.
`bench_quant.py` records counts, not per-image predictions, so a paired McNemar test is not possible
from the CSV (`MILESTONE_5.md`).

**Q8. Per-tensor weights are known to collapse MobileNets. Your table says they are fine. Which is it?**
Both, at different scales. The published collapse is on ImageNet MobileNet-v1 (1,024 channels,
ReLU6, BN gamma spread over orders of magnitude). This CIFAR-10 MobileNet is 16-128 channels with
ReLU, and no depthwise layer stands out in the per-layer sensitivity (max |drop| 0.15 pp). The paper
explicitly does not claim per-tensor is free in general.

**Q9. The planner "reaches the lower bound", but so does plain greedy. Where is the planner result?**
There is none, and the paper says so: all three strategies reach LOAD on all three graphs, so the
planner section is a correctness check, and the ablation that carries information is planner on vs
off (41.2% / 69.3% / 57.2% savings). `hill_climb` performs zero iterations on every reported graph
because greedy already meets the bound. The strategies are shown to differ on adversarial lifetimes
in `tests/test_planner.py`.

**Q10. Is your greedy planner really "TFLM's planner"?**
It implements the same size-descending first-fit heuristic, re-implemented from scratch; it is not
shown to produce TFLM's placements (TFLM's host arena is 10,368 B vs mcugrad's 7,840 B, and TFLM's
arena holds metadata and separate PAD outputs). The paper says "TFLM's size-descending first-fit",
not "reproduces TFLM's planner".

**Q11. The flash numbers include a 785 KB test set. Are the runtimes really comparable?**
That was true of an earlier draft and was the review's third "must fix". `tab:device` now reports
model-only flash (ELF total minus the identical embedded test set): 52 vs 172 KB on RP2040 MNIST,
not 818 vs 939. The subtraction is stated as a limitation ("derived by subtraction rather than from a
linker map").

**Q12. TFLM's RAM number is inflated by a huge arena capacity.**
Yes: the shipped capacity is `4 * planner_peak + 16 KiB` because TFLM's requirement is only known at
`AllocateTensors()`. The paper reports it as shipped (65 KB) *and* tightened to the host-measured
10,368 B (28 KB), and notes the tightened build must be confirmed by the board's own `arena_bytes`
line because 32-bit metadata may be smaller. Static RAM is identical for `tflm` and `tflm_ref`.

**Q13. You compare scalar C against CMSIS-NN. That is not fair for latency.**
Correct, which is why the `tflm_ref` builds exist on both boards (reference kernels; 0 `arm_*` and
0 `esp_nn*` symbols verified with `nm`): `tflm_ref` vs `mcugrad` isolates interpreter overhead,
`tflm` vs `tflm_ref` isolates kernel quality. Under QEMU only `tflm_ref` was run, and the paper
says CMSIS-NN and ESP-NN latency "still needs a board".

**Q14. onnx2c is a code generator like yours, and its flash is about the same. So the flash win is just "no interpreter"?**
Yes, and the paper says exactly that: "Against a code generator, the footprint advantage of mcugrad
is therefore in RAM, from integer kernels and a planned arena, not in flash." onnx2c's RAM (95 / 203
KB) comes from float32 intermediates and run-time dequantized weights because it cannot express
per-channel or depthwise integer convs; it is labelled `int8_qdq` and is not bit-exact (5 argmax
flips on 400 CIFAR images).

**Q15. Bit-exactness against what? You wrote both sides.**
Against TFLM, an external integer oracle written by Google, on every int8 logit of every emitted
image (14,000 logits), after a hand-written flatbuffer export whose structure is verified by
reflection and whose two real bugs (FC and depthwise weight layout) were caught by that comparison.
The internal chain (simulator = C) is verified byte for byte on 4,200 images. The paper's Limitations
call this "a two-implementation differential test, far from NNSmith-style fuzzing".

**Q16. Why not just use TensorFlow / PyTorch / numpy?**
Project rule: core imports only the stdlib plus its own C kernels; numpy only under `tests/` and
`mcugrad/data/`; no torch/tf/jax/tinygrad/onnx anywhere including tests. The point is
verifiability: every stage can be tested against the previous one inside one codebase, and the
Flashlight authors' argument that framework complexity keeps internals out of reach of systems
researchers. The cost is 42.3 h for one CIFAR-10 training run.

**Q17. What about the `shift > 30` clamp?**
A second, latent spec divergence, stated in `README.md` and `tflm_mismatch.md`:
`int8ops.quantize_multiplier` deliberately omits the clamp because TFLite applies it only under
`TFLITE_SINGLE_ROUNDING`; every shift in both models is <= 0, so it is unexercised today. `add` and
`softmax` float32-scale behaviour is argued from TFLite's source, not measured (neither model has
them).

**Q18. Calibration on 512 training images with global min/max is primitive.**
Agreed and stated: it is the baseline of Krishnamoorthi and Jacob; KL, percentile, MSE, ACIQ, bias
correction and AdaRound are cited in Limitations as the standard remedies if a larger model shows a
drop. It cost nothing detectable here.

**Q19. Wall-clock numbers vary by 2x between runs.**
All wall times are on a shared machine and are labelled indicative throughout `results/`; the paper
reports only the 42.3 h CIFAR-10 figure to make the "not a training framework" point.

**Q20. The CIFAR seed runs and ResNet-8 were resumed after a reboot. Doesn't that invalidate them?**
It changes the optimizer trajectory: `--resume` reloads the best-val checkpoint and restarts momentum
from zero (optimizer state is not checkpointed); augmentation RNG state is replayed and no epoch is
logged twice. The runs are still one seed of one recipe, but their final numbers must be read with
that caveat, which is why it is attached to every mention here. They are PENDING until complete.

**Q21. The generated C has "no undefined symbols"?**
Only on the host. Cross-compiled, `nm -u` shows exactly four libgcc integer helpers (`__aeabi_lmul`,
`__aeabi_llsl`, `__aeabi_idiv` on Cortex-M0+; `__ashldi3` on Xtensa): 64-bit multiply and shift for
SRDHM and an integer divide in shape arithmetic. Zero libc, zero libm. The paper says "references
only libgcc integer helpers (64-bit multiply and shift; division on the Cortex-M0+)".

**Q22. Is the tracer fragile? Does it handle real models?**
It traced both trained checkpoints bit-identically with no fix needed (`MILESTONE_3.md`), plus the
residual model (three `add` nodes) through trace, passes, calibration, quantization, emission and a
byte-exact C check (`tests/test_codegen.py::test_traced_residual_model_c_matches_sim`). It supports
static-shape CNNs only, one input and one output.

**Q23. Fusion-off "cannot be emitted", the review said.**
That was true at review time and was fixed: the quantizer now lowers bare conv/matmul and an
`affine` op for `bias_add`/`relu`; both `_nofuse` models are emitted, host bit-exact (0/1,000 each),
cross-built for both boards, and run under QEMU. The fusion ablation now has real binaries behind
every row (only latency is pending).

**Q24. Why 400 CIFAR images in flash and not the 1,000 you verify?**
1,000 CIFAR-10 images are 3,073,000 B of const data, which exceeds the RP2040's 2 MB flash and the
ESP32-S3's default 1,536,000 B app partition; 400 (1,229,200 B) is the largest round figure that fits
the tighter of the two. Host verification against the simulator still covers 1,000 images; the TFLM
and onnx2c comparisons cover the 400 the firmware compiles.

**Q25. You select the checkpoint on the test set. Are the accuracies inflated?**
Yes, the test split is also the validation split, and the paper says so. The inflation is bounded,
not assumed away: over every completed run, the best-epoch accuracy exceeds the final-epoch accuracy
by at most <!-- macro:TrainBestFinalMaxGap -->0.11 pp (`\TrainBestFinalMaxGap`, computed by `bench/make_tables.py` from
`results/train_curves.csv`). That is smaller than the binomial half-width on 10,000 images (0.22 pp
MNIST, 0.73 pp CIFAR) and than the seed spread, so it changes no claim. What the bound does not cover
is recipe tuning against the test set; the recipe (SGD, momentum 0.9, lr 0.05, cosine, 5/10/40
epochs) was fixed before the seed sweeps and is the same for every model. Section 4.1.

---

# 7. How everything was produced and how to reproduce it

## 7.1 The pipeline from checkpoint to paper

**Simple:** Scripts write CSV files; one script turns the CSVs into the LaTeX tables and every
number in the paper; the paper contains no hand-typed measurement. Rerun the scripts and the paper
updates itself.

**Advanced:**

```
bench/train.py            -> results/logs/<run>.jsonl, results/train_curves.csv, results/weights/<run>.mcg
bench/bench_ir.py         -> results/ir.csv
bench/bench_planner.py    -> results/planner.csv, results/figures/memmap_*.svg
bench/bench_quant.py      -> results/quant.csv
bench/bench_codegen.py    -> firmware/generated/<model>[_nofuse]/{model,testset}.{h,c},
                             results/host_bitexact.csv, results/codegen.csv
bench/bench_ablations.py  -> results/ABLATIONS.md
bench/export_tflite.py    -> firmware/tflm/models/<m>.tflite, <m>_model.{h,c}
bench/export_onnx.py      -> firmware/onnx2c/models/<m>/{model.onnx, onnx2c.c}
bench/compare_tflm_host.py, bench/compare_onnx2c_host.py -> results/logs/host/*_vs_mcugrad_<m>.log
firmware builds + size -A -> results/sizes/**.size, .idfsize
bench/collect_static.py   -> results/device.csv (both static columns from .size files,
                             device columns from results/logs/device/*.log or PENDING DEVICE)
bench/bench_scale_rounding.py -> results/scale_rounding.csv
bench/run_emulated.py     -> results/emulated.csv, results/logs/emu/*
bench/make_tables.py      -> paper/tables/*.tex and paper/tables/numbers.tex (\newcommand macros)
bench/make_figures.py     -> results/figures/*.png|pdf
```

`paper/main.tex` does `\input{tables/numbers}` and `\input{tables/<table>}`; every scalar in the
prose is a macro (`\FlashModelOnlyRpMnistCnn`, `\ScaleRndTrainedMultsDiffPct`, ...). Missing data
yields a PENDING macro or a one-row PENDING table so the paper always compiles. `make -C paper tables`
regenerates the tables and macros (`README.md`: "Paper tables are regenerated from the CSVs, not
typed by hand"); see 7.2 for the `make results` naming caveat.
Schemas for every CSV are in `results/schema.md`; header order is a contract.

## 7.2 Make targets

```
make kernels          # build mcugrad/_kernels/libmcugrad.{so,dylib} (fp32 training kernels)
make test             # pytest -q   (1,070 passed, 7 skipped, 1 failed only because this worktree has no cached MNIST download; skips need a TFLite interpreter)
make m2-mnist         # python3 bench/train.py --dataset mnist --epochs 5  (1.1 h on one core)
make m5-quant         # bench_quant.py mnist_cnn, n=10000, calib 512   -> results/quant.csv
make m5-quant-cifar   # --model cifar_mobilenet --n 10000 --calib 512 --batch 50 (242 s on C kernels)
make ablations        # bench_ablations.py -> results/ABLATIONS.md
make m6-codegen       # bench_codegen.py: emit + host bit-exact check, fusion on and off (~45 min)
make m7-firmware      # RP2040 cross-builds for every firmware/generated/*, size -A, compile-only proofs, device.csv
make m8-tflm          # export .tflite, cross-build TFLM firmware, host TFLM build + compare_tflm_host.py
make -C paper tables  # bench/make_tables.py -> paper/tables/*.tex + numbers.tex
make -C paper figures # bench/make_figures.py
make -C paper         # tables, then main.pdf (tectonic / latexmk / pdflatex)
```

Two documented names are not root-Makefile targets in the 2026-09-26 snapshot: `make results`
(named in `CLAUDE.md`, `README.md` and the paper's Artifact paragraph) and `make emu` (named in
`results/notes/emulation.md`). The root `Makefile` has exactly `test, kernels, m2-mnist, m5-quant,
m5-quant-cifar, ablations, m6-codegen, m7-firmware, m8-tflm`; regenerate tables with
`make -C paper tables` and run `python3 bench/run_emulated.py` and `python3
bench/bench_scale_rounding.py` directly.

Environment: `ARM_TOOLCHAIN`, `XTENSA_TOOLCHAIN`, `PICO_SDK_PATH`, `PICOTOOL_DIR`, `TFLM_ROOT`
(a `tflite-micro` checkout with `libtensorflow-microlite.a` built via `gmake ... microlite`),
`IDF_PATH`, `PICO_TFLMICRO_PATH`, `ONNX2C`. Without a toolchain the targets run what they can and
leave the rest PENDING DEVICE. CI (`.github/workflows/ci.yml`) runs pytest on Python 3.12/3.13/3.14,
`ruff check`, and cross-compiles every generated `model.c` with `arm-none-eabi-gcc` asserting the
only undefined symbols are the libgcc helpers.

## 7.3 What PENDING means, precisely

- **PENDING DEVICE** in `results/device.csv` / `paper/tables/device_latency.tex`: `n`, `acc`,
  `cycles_median`, `us_median`, `stack_bytes`, `clock_hz` for every board/runtime/model, and TFLM's
  `arena_bytes` (run-time only). Filled by flashing (7.5) and re-running `bench/collect_static.py`.
- Training macros are gated by `run_complete()` (planned epochs logged); all of them, including ResNet-8's
  and the CIFAR-10 seed macros, are now resolved.
- Nothing else in the paper is PENDING. The rule from `CLAUDE.md`: "Never fabricate a measurement.
  If it can't run here, write the harness + exact on-device instructions in results/ and mark the
  cell PENDING DEVICE."

## 7.4 Determinism and provenance

`mcugrad.seed(n)` seeds everything. Each training log header records seed, git SHA, dataset SHA-256
(MNIST `d18cfd466eb143ac...`, CIFAR-10 `67e12c2a5906880a...`), model, param count, layout, optimizer,
lr, weight decay, batch, epochs, augment flag and argv; each epoch line records
`{epoch, train_loss, train_acc, val_acc, wall_s}`. `.mcg` files carry the same meta. Third-party
pins: tflite-micro `9f638f1` (host TFLM), pico-tflmicro `dfea53b`, reference kernels from tflite-micro
`87d5152` (SHA-256 checked), flatbuffers 25.12.19, pico-sdk 2.1.1, ESP-IDF v5.5.5 (`b774170`),
esp-tflite-micro 1.3.8, esp-nn 1.4.1, onnx2c `a037acc`, QEMU 11.1.1 / Espressif 9.2.2, Arm GNU
15.3.Rel1, xtensa-esp-elf 14.2.0 and 16.1.0, Apple clang 21. The exporters are deterministic
(byte-identical files on re-export, `shasum -a 256`). `tests/test_bench.py::
test_static_cells_match_the_committed_size_files` re-derives every static cell of `device.csv` from
the committed `.size` files.

## 7.5 Flashing procedure pointers (when a board arrives)

RP2040: build with `cmake -B build-<model> -DMCUGRAD_MODEL_DIR=... -DPICO_SDK_PATH=...`, hold BOOTSEL
and copy `mcugrad_bench.uf2` to `/Volumes/RPI-RP2/` (or `picotool load -f`), capture USB CDC at
115200 with `miniterm` into `results/logs/device/rp2040_<model>.log` until `MCUGRAD_DONE`, then
`python3 firmware/parse_uart.py <log>` and `python3 bench/collect_static.py`. Cycles are the 1 MHz
timer x 125 (no DWT), so `us_median` is the primary number there. ESP32-S3: `. ~/esp/esp-idf/export.sh`,
`idf.py -B build-<model> -DSDKCONFIG=build-<model>/sdkconfig -p /dev/tty.usbmodem* flash`, then
`monitor | tee results/logs/device/esp32s3_<model>.log`; `flash_bytes=SEE_IDF_SIZE` in the log is
normal. TFLM variants: `firmware/tflm/{rp2040,esp32s3}` with `-DMCUGRAD_TFLM_MODEL=<m>` and
optionally `-DTFLM_KERNELS=reference` (separate build dir; the flag is cached), logs under
`results/logs/device/tflm[_ref]/`; after the board prints `arena_bytes=<n>`, rebuild with
`-DMCUGRAD_TFLM_ARENA_BYTES=<n>` for the fair static-RAM row. onnx2c: `firmware/onnx2c/{rp2040,esp32s3}`.
Full command listings: `results/MILESTONE_7.md` "On-device procedure", `results/MILESTONE_8.md`
"Exact on-device procedure", `results/notes/esp32s3_build.md` "On a real board". The reviewer bar
for latency (`research_methodology.md`): >= 5 power cycles per configuration, report median and
spread, state clock and flags for both runtimes.

---

# 8. Glossary

Each entry: **Simple** / **Advanced**.

1. **Microcontroller (MCU).** A whole computer on one chip with kilobytes of RAM. / Here RP2040
   (Cortex-M0+, 264 KB SRAM, 2 MB flash) and ESP32-S3 (Xtensa LX7, 512 KB SRAM); no FPU, no SIMD
   on the M0+.
2. **RP2040 / Raspberry Pi Pico.** The $4 Raspberry Pi chip. / Dual Cortex-M0+ at 125 MHz
   (set by `main.c`, reported by the PLL), ARMv6-M, no divide, no DWT, XIP flash through a 16 KB
   cache; built with pico-sdk 2.1.1 at `-O3`.
3. **ESP32-S3.** Espressif's Wi-Fi MCU. / Dual Xtensa LX7 at 240 MHz, ESP-IDF v5.5.5, custom
   3 MB `factory` partition here, `RSR CCOUNT` cycle counter, PIE/SIMD used by ESP-NN only.
4. **Cortex-M0+ / ARMv6-M.** The smallest Arm core family. / Thumb-only 16-bit-dominant ISA;
   any ARMv7-M instruction (e.g. `udiv`) faults, which QEMU's M0 model enforces.
5. **Xtensa LX7.** Cadence's configurable core in the ESP32-S3. / `-mlongcalls`, libgcc
   `__ashldi3` for 64-bit shifts.
6. **Flash / SRAM.** Permanent storage for code and weights / working memory for activations. /
   Flash = `.text + .rodata + .data image + boot/metadata`; static RAM = `.data + .bss` (+ small RAM
   sections); heap and stack reservations excluded.
7. **XIP (execute in place).** Running code straight out of flash. / On RP2040 via a 16 KB
   cache and QSPI; dominates real latency for weights and test data; not modelled by QEMU.
8. **TinyML.** Machine learning on MCUs. / MLPerf Tiny workloads: KWS, VWW, IC (ResNet-8 on
   CIFAR-10, 85% target), AD.
9. **CNN.** A network of convolutions for images. / Here `mnist_cnn` (two conv3x3-BN-ReLU-maxpool
   stages + linear), `cifar_mobilenet` (stem + six depthwise-separable blocks), `cifar_resnet_tiny`.
10. **Depthwise-separable convolution.** A cheap convolution split into a per-channel spatial
    filter and a 1x1 mixing filter. / `groups = C` depthwise 3x3 followed by pointwise 1x1;
    weights `[C, KH, KW, 1]` in OHWI; six such blocks in `cifar_mobilenet`.
11. **Residual block.** A layer whose input is added back to its output. / `ResBlock`:
    conv3x3-BN-ReLU-conv3x3-BN plus identity or 1x1-conv-BN projection skip, then ReLU; fused to
    `add{has_relu}`; three concurrently live buffers at the peak.
12. **Parameter count.** How many learned numbers the model has. / 9,122 / 38,602 / 78,042.
13. **Tensor.** A box of numbers with a shape. / `mcugrad.Tensor`: flat row-major `array.array`,
    shape tuple, strides, explicit 4-D layout.
14. **Autograd / reverse-mode.** Automatic bookkeeping that computes gradients by replaying the
    recorded ops backwards. / Tape of `(parents, backward_fn)` per result; `backward()` walks it.
15. **Finite-difference gradient check.** Verify a derivative by wiggling the input. / Central
    differences, float64, eps 1e-6, rtol 1e-3, atol 1e-4, scalarised by a random projection.
16. **fp32 / float64.** 32-bit and 64-bit floating point. / Python `float` is float64; a
    `.tflite` stores scales as float32; the gap between them is the paper's main finding.
17. **ULP / LSB.** The smallest step between two representable numbers / the last bit of an
    integer. / Logit differences are counted in int8 LSB (max 2 in the sweep); IR bit-identity uses
    `max_ulp = 0`.
18. **NCHW / NHWC.** Two orders for storing images: channels first or channels last. / All int8
    kernels are NHWC; the `layout` pass converts and inserts boundary transposes; OIHW vs OHWI for
    conv weights.
19. **BatchNorm (BN).** A layer that normalises activations during training. / At inference a
    per-channel affine map; folded into the preceding conv by `fold_bn` with
    `w' = w gamma / sqrt(var + eps)`, `b' = beta + (b - mean) gamma / sqrt(var + eps)`.
20. **ReLU.** Clamp negatives to zero. / Fused into the int8 output clamp via `act_min = y_zp`.
21. **Softmax / logits.** Turning scores into probabilities / the raw scores before that. /
    Neither trained model ends in softmax; the int8 outputs compared everywhere are the 10 logits of
    the final `matmul_fused`.
22. **Argmax.** The index of the largest score, i.e. the predicted class. / Agreement on argmax is
    shown to be a weak acceptance test (Section 3.5).
23. **SGD with momentum / cosine schedule.** The training algorithm and its learning-rate decay. /
    momentum 0.9, lr 0.05, batch 64, per-step cosine; wd 5e-4 on CIFAR-10 only.
24. **Seed / seed spread.** The random starting point / how much results vary across starting
    points. / `mcugrad.seed(n)`; MNIST 5-epoch std 0.91 pp (N=3), 10-epoch std 0.36 pp (N=5).
25. **95% t-interval.** A confidence interval for a mean from few samples. /
    `t_{0.975,N-1} std / sqrt(N)`: +/- 2.26 pp (N=3), +/- 0.45 pp (N=5).
26. **Binomial confidence interval / standard error.** The uncertainty of an accuracy measured on
    a finite test set. / 95% half-width 0.22 pp (MNIST, n=10,000) and 0.73 pp (CIFAR); SE 0.38 pp at
    p=0.83; every quantization difference is inside it.
27. **Under-converged.** Training stopped before the model settled. / MNIST seed 1 at 5 epochs:
    train acc 96.83%, epoch-1 loss 3x the others.
28. **`.mcg`.** mcugrad's weight file. / `MCG1` magic, JSON header, 16-byte-aligned tensors,
    little-endian, meta with seed/git/epoch/val_acc.
29. **Tracing.** Recording a model's operations by running it once. / `tensor.result` appends to
    `tensor.TRACE`; const-only ops folded at trace time; shapes re-inferred and checked.
30. **IR (intermediate representation) / SSA.** The compiler's internal graph of the model, each
    value defined once. / `mcugrad/ir/nodes.py` `Graph`, `Node`, `Value`, `Const`.
31. **Pass.** One graph-to-graph rewrite. / `fold_const, fold_bn, fuse, layout, dce`, in that order.
32. **Constant folding.** Precomputing operations on fixed values. / No-op on both models (the
    tracer already folds).
33. **Fusion.** Merging conv, bias and ReLU into one operation. / `conv2d_fused` / `matmul_fused`
    with `has_bias`, `has_relu`; one requant instead of three in int8.
34. **Dead-code elimination (DCE).** Removing unused nodes and constants. / Consts 19 -> 6 and
    94 -> 28.
35. **Reference interpreter.** A slow, simple executor of the IR used as the truth. / Pure Python
    (`ir/interp.py`), bit-identical to eager for the trace; also has a `use_c` path for speed.
36. **Bit-identical / bit-exact.** Every bit equal, not just close. / Trace vs eager: `max_ulp 0`;
    C vs simulator: 0 mismatches; TFLM vs C: 0/14,000 logit elements; QEMU vs host: n/n images.
37. **verify_close.** A tolerance check for graphs that legitimately re-associate floats. / Max
    abs logit error 7.6e-6 (MNIST) and 5.5e-6 (CIFAR) after all passes.
38. **Liveness / lifetime interval.** When a value is born and when it dies. /
    `[first_use, last_use]` op indices; input at 0, output at `len(nodes)`.
39. **Arena.** One fixed block of scratch RAM holding all intermediate tensors. /
    `static int8_t mg_arena[MODEL_ARENA_BYTES]`, 16-byte aligned; 7,840 / 20,480 / 49,152 B; graph
    I/O outside it.
40. **Memory planner.** The algorithm that assigns arena offsets. / greedy (size-descending
    first-fit), best_fit (least slack), hill_climb (2,000 seeded order swaps, stops at the bound),
    no_planner (ablation).
41. **First-fit / best-fit.** Take the first gap that fits / the tightest gap that fits. / Both
    in size-descending order; greedy = TFLM's `GreedyMemoryPlanner`, best-fit = Pisarchyk-Lee Alg. 3.
42. **LOAD bound / lower bound.** The most memory ever live at one instant; no plan can beat
    it. / `max_t sum(aligned sizes live at t)` (Buchsbaum et al. 2003); reached on all three graphs.
43. **Hill climbing.** Try random changes, keep the ones that do not hurt. / Over placement
    *order*, as in TVM USMP; zero iterations here because greedy already meets the bound.
44. **Dynamic storage allocation (DSA).** The general packing problem the planner solves. /
    NP-complete; first-fit ratio on interval graphs >= 5.
45. **Quantization / post-training quantization (PTQ).** Converting a float model to integers
    after training, without retraining. / `collect_ranges` then `quantize`; no QAT.
46. **Scale / zero point.** The two numbers that map an int8 code back to a real value:
    `r = scale * (q - zp)`. / Activation `scale = f32((hi - lo)/255)`, `zp = round(-128 - lo/scale)`;
    weights symmetric, zp 0.
47. **Per-tensor vs per-channel.** One scale for the whole tensor vs one per output channel. /
    Activations per-tensor; weights per-channel (per-tensor for ablation, one scale replicated).
48. **Symmetric vs asymmetric.** Whether zero maps to code 0. / Weights symmetric in [-127, 127];
    activations asymmetric in [-128, 127].
49. **Calibration.** Measuring activation ranges on sample data. / Global min/max over the first
    512 training images.
50. **int32 accumulator / int32 bias.** The wider integer used while summing products. /
    `acc = bias[o] + sum (x - x_zp) w`; bias scale `s_x s_w[c]`.
51. **Requantization.** Rescaling an int32 sum back to int8 at the next layer's scale. /
    `M = s_x s_w[c] / s_y`, applied as `requant(acc, mult, shift) + y_zp`, clamped.
52. **Q31 fixed point / multiplier and shift.** Representing a fraction as a 31-bit integer times
    a power of two. / `real ~= mult * 2^(shift - 31)`, `mult` in [2^30, 2^31); `QuantizeMultiplier`.
53. **gemmlowp.** Google's low-precision matrix library whose rounding rules TFLite adopted. /
    `SaturatingRoundingDoublingHighMul` (SRDHM) and `RoundingDivideByPOT` (RDBPOT).
54. **SRDHM.** "Multiply two 32-bit numbers, keep the high half, round, double." /
    `(a*b + nudge) / 2^31` truncating, nudge = +/- 2^30; saturates `INT32_MIN * INT32_MIN`.
55. **RDBPOT.** Divide by a power of two with rounding. / Round half away from zero via
    `(x >> e) + (rem > thr)`.
56. **Double rounding.** Rounding twice (SRDHM then RDBPOT). / TFLite's default
    `MultiplyByQuantizedMultiplier`; the scale rule is measured for this path only.
57. **TFLITE_SINGLE_ROUNDING.** TFLite's alternative single-rounding path. / Carries a `shift > 30`
    clamp mcugrad omits; not used here.
58. **Rounding boundary.** The `.5` line where rounding flips. / A 1e-7 multiplier change flips
    a result only when the product is within that distance of it (6463.499949 vs 6463.500032).
59. **Scale-precision rule.** Round every scale to float32 before deriving any multiplier. /
    `_f32()` in `act_qparams` and `_weight_scales`; makes TFLM agreement hold by construction.
60. **`Prepare()`.** The TFLM kernel step that computes per-op constants at initialization. /
    Where `PopulateConvolutionQuantizationParams` re-derives `(mult, shift)` from float32 scales.
61. **Flatbuffer / `.tflite`.** The binary file format TFLite models are stored in. / Hand-encoded
    by `bench/tflite_export/`; stores scales as float32; 13,296 B and 68,000 B here.
62. **Interpreter (runtime).** A program that reads a model file and executes it. / TFLM; costs
    `.text` (136 vs 36 KB [R]) and arena metadata.
63. **Ahead-of-time (AOT) compilation / code generation.** Producing model-specific code before
    deployment. / `mcugrad.codegen.emit`; one C99 translation unit.
64. **C99 / freestanding / `-nostdlib`.** The C standard and a build mode with no standard
    library. / Only `stdint.h`, `stddef.h`; `nm -u` shows libgcc helpers only.
65. **libgcc / libm / libc.** Compiler helper routines / the math library / the C standard
    library. / mcugrad's int8 path links libgcc integer helpers only, never libm or libc.
66. **VLA / malloc.** Variable-length arrays and heap allocation, both banned. / One static arena
    instead; grep-tested.
67. **`model_run()`.** The single exported function of the generated C. /
    `void model_run(const int8_t *input, int8_t *output)`.
68. **Simulator (bit-exact).** The Python int8 executor that matches the C byte for byte. /
    `quant/sim.py::run_int8` over `int8ops.py`; also runnable on the C library via ctypes.
69. **Host bit-exactness.** C matches the simulator on the development machine. /
    `results/host_bitexact.csv`: 0 mismatches on 4,200 images.
70. **Differential testing.** Running two implementations and treating any difference as a bug. /
    Generated C vs TFLM (and vs onnx2c); the NNSmith/Tzer/DeepDiffer tradition at toy scale.
71. **Oracle.** The reference you test against. / Eager fp32 for the IR; the simulator for the C;
    TFLM for the simulator.
72. **TFLM reference kernels vs CMSIS-NN / ESP-NN.** Portable C kernels vs vendor-optimised
    ones. / `tflm_ref` isolates interpreter overhead; `tflm` adds kernel quality; only `tflm_ref` was
    run under QEMU.
73. **onnx2c / ONNX / QDQ.** Another model-to-C tool, the ONNX model format, and its
    quantize-dequantize way of writing int8. / onnx2c compiles QDQ to float32 convs; labelled
    `int8_qdq`; not bit-exact.
74. **Model-only flash.** Flash for code plus weights, excluding the embedded test images. /
    ELF total minus `TESTSET_N * (MODEL_INPUT_BYTES + 1)`; 52 vs 172 KB on RP2040 MNIST [R].
75. **Static RAM / `.data` / `.bss`.** RAM fixed at link time: initialised and zero-initialised
    globals. / The arena is `.bss`; fusion-off RAM delta equals the arena delta exactly.
76. **Stack high-water mark.** The deepest the stack ever got. / 0xA5 painting on RP2040,
    `uxTaskGetStackHighWaterMark` on ESP32-S3; PENDING DEVICE on hardware; 560 B (ARM `mnist_cnn`) and 1,528 B
    (ESP main task) under QEMU [R].
77. **`size -A`.** The tool that lists every section of a linked binary. / Verbatim outputs under
    `results/sizes/`; parsed by `bench/collect_static.py`; Berkeley format deliberately not used.
78. **MLPerf Tiny median protocol.** Time the whole test set several times, report the median of
    the run medians. / `BENCH_RUNS = 5`; `*_run_medians` and `*_median` keys in the UART log.
79. **QEMU / TCG plugin / `-icount`.** A CPU emulator, its instrumentation API, and its
    instruction-counting virtual clock. / ARM: exact retired instructions via a plugin; Xtensa:
    `CCOUNT` at 25 instructions per tick under `-icount shift=0`.
80. **Retired instructions vs cycles vs latency.** Instructions completed / clock ticks / wall
    time. / QEMU gives the first only; CPI and memory stalls make the others differ.
81. **PENDING DEVICE.** A cell whose measurement needs a board. / All latency, on-device
    accuracy, stack, clock and TFLM arena cells.
82. **Ablation.** Turning one feature off to measure its effect. / Planner on/off (arena +70% /
    +226% / +134%), fusion on/off (arena +60%, accuracy -0.10 / -0.20 pp).
83. **`affine` op.** mcugrad's int8 lowering of an unfused `bias_add` or `relu`. / Per-channel
    requant on the last axis with an int32 bias const; kernel `mg_affine_s8`.
84. **Randinit / control model.** An untrained, randomly initialised model used for coverage. /
    `cifar_mobilenet_randinit` (kernel coverage; 9.50% accuracy is chance and not a result) and the
    18 scale-rounding controls.
85. **Test set in flash.** The images compiled into the firmware so the board can score itself. /
    1,000 MNIST (785,000 B) and 400 CIFAR-10 (1,229,200 B) images plus labels.
86. **Dataset hash.** A fingerprint of the exact data used. / SHA-256 in every log header (MNIST
    `d18cfd46...`, CIFAR-10 `67e12c2a...`); md5 checked on download.
87. **`--resume`.** Continuing an interrupted training run. / Reloads the best-val `.mcg`, replays
    augmentation RNG, momentum restarts at zero; records `resumed_at_epoch` and
    `optimizer_state: reset`; applies to the CIFAR seed 1/2 and ResNet-8 runs.
88. **Milestone (m1..m9).** The project's sequential deliverables, each with tests green and a
    `results/MILESTONE_N.md`. / m1 autograd, m2 training, m3 IR, m4 planner, m5 quantization,
    m6 codegen, m7 firmware sizes, m8 TFLM baseline; "M9" in the notes = fusion-off, seeds,
    scale-rounding, emulation, onnx2c work.
89. **Checkpoint-selection bound (`\TrainBestFinalMaxGap`).** How much picking the best epoch on the
    test set could flatter the reported accuracy. / `max over completed runs of (best val_acc -
    final-epoch val_acc)`, from `bench/make_tables.py`; currently 0.11 pp, below the binomial CI and
    the seed spread. Section 4.1, Q25.

---

# 9. Numbers cheat-sheet

Memorise the first block. "Stable?" = **yes** for final numbers; **no** means [R]: current as of
2026-09-26, regenerated from results/\*.csv, will change after the training campaign lands.

| Number | Value | Source (macro or file) | Stable? |
|---|---|---|---|
| Multipliers differing, trained graphs | 3,574 / 3,608 = 99.1% | `\ScaleRndTrainedMultsDiff`, `\...NMults`, `\...MultsDiffPct` | yes |
| Multipliers differing, all 26 graphs | 13,860 / 17,564 = 78.9% | `\ScaleRndAllMultsDiff*` | yes |
| Max relative multiplier change | 1.2e-7 trained, 1.3e-7 all | `\ScaleRndTrainedMaxRelMult`, `\ScaleRndAllMaxRelMult` | yes |
| Graphs in the sweep / images | 26 / 98,000 (8 trained, 80,000; 18 controls, 18,000) | `\ScaleRndAllModels`, `\ScaleRndAllNImages`, `\ScaleRndTrained*`, `\ScaleRndRandinit*` | yes |
| Biases / zero points / weights differing | 0 / 0 / 2 | `\ScaleRndAllBiasDiff`, `\...ZpDiff`, `\...WeightsDiff` | yes |
| CIFAR-10 MobileNet, fused: images with a differing logit | 32 / 10,000 (52 logits, max 1 LSB) | `\ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff` etc. | yes |
| CIFAR-10 MobileNet, fused: class flips | 2 | `\ScaleRndCifarOneZeroSgdSZeroArgmaxFlips` | yes |
| CIFAR-10 MobileNet, unfused: images / logits / max / flips | 133 / 352 / 2 / 1 | `\ScaleRndCifarOneZeroSgdSZeroNofuse*` | yes |
| MNIST s0: multipliers / logits differing | 34 / 34 and 0 / 10,000 | `\ScaleRndMnistSgdSZero*` | yes |
| MNIST s1, s2 images differing | 3, 1 | `\ScaleRndMnistSgdSOneImagesLogitDiff`, `\...STwo...` | yes |
| Graphs with any differing logit | 6 / 8 trained, 13 / 18 controls, 19 / 26 | `\ScaleRnd*GraphsWithDiff` | yes |
| Images differing overall / flips overall | 236 (0.24%) / 4 | `\ScaleRndAllImagesLogitDiff`, `\ScaleRndAllArgmaxFlips` | yes |
| Original TFLM mismatch | 13 / 10,000 logits on 5 images, max 1 LSB; 803/810 and 34/34 multipliers | `results/notes/tflm_mismatch.md` | yes |
| The one element | acc 12707; mult 1092331821 vs 1092331835 (+14 counts); 6463.499949 vs 6463.500032; -78 vs -77 | `tflm_mismatch.md` Sec. 3 | yes |
| After the rule: TFLM vs C | 0 / 10,000 (MNIST, 1,000 imgs) and 0 / 4,000 (CIFAR, 400 imgs) elements; acc 98.20% / 83.25% | `MILESTONE_8.md`; `\HostTflmAccMnistCnn`, `\HostTflmAccCifarMobilenet` | yes |
| Params | <!-- macro:ParamsMnistCnn -->9,122 / <!-- macro:ParamsCifarMobilenet -->38,602 / <!-- macro:ParamsCifarResnetTiny -->78,042 | `\ParamsMnistCnn`, `\ParamsCifarMobilenet`, `\ParamsCifarResnetTiny` | yes |
| MNIST 5-epoch fp32 | <!-- macro:TrainMnistSgdSZeroBestVal -->98.70% (s1 97.16, s2 98.77); 3 seeds <!-- macro:SeedsMnistSgdBestValMean -->98.21 +/- <!-- macro:SeedsMnistSgdBestValCi -->2.26%, std <!-- macro:SeedsMnistSgdBestValStd -->0.91 | `\TrainMnistSgdSZeroBestVal`, `\SeedsMnistSgd*` | yes |
| MNIST 10-epoch, 5 seeds | <!-- macro:SeedsMnistSgdEOneZeroBestValMean -->98.64 +/- <!-- macro:SeedsMnistSgdEOneZeroBestValCi -->0.45%, std <!-- macro:SeedsMnistSgdEOneZeroBestValStd -->0.36, min 98.01, max 98.88 | `\SeedsMnistSgdEOneZero*` | yes |
| Checkpoint-selection bound (best minus final epoch, max over completed runs) | <!-- macro:TrainBestFinalMaxGap -->0.11 pp | `\TrainBestFinalMaxGap` | no (grows only if a new completed run has a larger gap) |
| CIFAR-10 MobileNet fp32 | <!-- macro:TrainCifarOneZeroSgdSZeroBestVal -->83.34% at epoch 40 of 40; <!-- macro:TrainCifarOneZeroSgdSZeroWallHours -->42.3 h; final train 84.47% | `\TrainCifarOneZeroSgdSZero*` | yes |
| CIFAR-10 3-seed spread | <!-- macro:SeedsCifarOneZeroSgdBestValMean -->83.88 +/- <!-- macro:SeedsCifarOneZeroSgdBestValCi -->1.33% (95% t), std <!-- macro:SeedsCifarOneZeroSgdBestValStd -->0.54; seeds 83.34 (s0, deployed, lowest) / 84.41 / 83.90; s1, s2 resumed once, momentum reset | `\SeedsCifarOneZeroSgd*`, `\TrainCifarOneZeroSgdS{One,Two}*` | yes |
| ResNet-8 best val | <!-- macro:TrainCifarOneZeroResnetSgdSZeroBestVal -->86.11% at epoch <!-- macro:TrainCifarOneZeroResnetSgdSZeroBestEpoch -->38 of 40; <!-- macro:TrainCifarOneZeroResnetSgdSZeroWallHours -->101.7 h; fp32 only; resumed twice, momentum reset | `\TrainCifarOneZeroResnetSgdSZero*` | yes |
| IR: traced mismatches / after passes | 0; MNIST 7,310 elements, max rel 7.2e-4; CIFAR 909, 1.4e-4; argmax 1,000/1,000, 100/100 | `results/ir.csv`, `\Ir*` | yes |
| IR node counts | MNIST 11 -> 8 (6 consts), CIFAR 43 -> 16 (28 consts) | `\Ir*Nodes*`, `\Ir*Consts*` | yes |
| Arena = LOAD bound | <!-- macro:ArenaMnistCnn -->7,840 / <!-- macro:ArenaCifarMobilenet -->20,480 / <!-- macro:ArenaCifarResnetTiny -->49,152 B | `\ArenaMnistCnn`, `\ArenaCifarMobilenet`, `\ArenaCifarResnetTiny`, `\Bound*` | yes |
| No-planner arena | 13,328 / 66,688 / 114,752 B (+70.0 / +225.6 / +133.5%) | `\ArenaNoPlanner*`, `planner_peaks.tex` | yes |
| Planner saving | 41.2% / 69.3% / 57.2% | `\PlannerSavingPct*` | yes |
| Calibration images / test images | 512 / 10,000 | `\QuantCalibN`, `\QuantTestN` | yes |
| MNIST int8 | per-channel 98.69 (drop 0.01), per-tensor 98.71 (-0.01); CI 0.22 pp | `\QuantIntPerChannelAcc`, `\QuantIntPerTensorAcc`, `\QuantIntPerChannelAccCi` | yes |
| CIFAR int8 | per-channel 83.08 (0.26), per-tensor 83.21 (0.13); CI 0.73 pp | `\QuantCifarMobilenetInt*Acc`, `\...AccCi` | yes |
| Largest per-layer weight-only drop | 0.15 pp (CIFAR relu_10, per-channel); MNIST head 0.05 | `\QuantCifarMobilenetLayerPerChannelReluOneZeroDrop`, `\QuantLayerPerChannelBiasaddDrop` | yes |
| Host bit-exact C vs sim | 0 / 1,000 (MNIST), 0 / 1,000 (CIFAR), 0 / 200 (randinit), 0 / 1,000 x2 (nofuse) | `\Bitexact*`, `results/host_bitexact.csv` | yes |
| Emitted C accuracy, 1,000 imgs | 98.20% / 82.90%; nofuse 98.10% / 82.70% (-0.10 / -0.20 pp) | `\Codegen*IntAcc`, `\Codegen*NofuseAccDrop` | yes |
| Fusion-off arena | 12,544 / 32,768 B (+60.0% both) | `\Codegen*NofuseArena`, `\...NofuseArenaPct` | yes |
| RP2040 model-only flash, KB | mcugrad <!-- macro:FlashModelOnlyRpMnistCnn -->54 / <!-- macro:FlashModelOnlyRpCifarMobilenet -->100; TFLM 172 / 222; TFLM-ref 149 / 187; onnx2c 56 / 103 | `\FlashModelOnlyRp*` | no |
| RP2040 static RAM, KB | mcugrad <!-- macro:StaticRamRpMnistCnn -->23 / <!-- macro:StaticRamRpCifarMobilenet -->31; TFLM 65 / 110 (tight arena 28); onnx2c 95 / 203 | `\StaticRamRp*`, `\StaticRamRpTflmMnistCnnTightArena` | no |
| RP2040 `.text`, KB | <!-- macro:TextRpMnistCnn -->38 (mcugrad) vs <!-- macro:TextRpTflmMnistCnn -->137 (TFLM) | `\TextRpMnistCnn`, `\TextRpTflmMnistCnn` | no |
| ESP32-S3 model-only flash / RAM, KB | mcugrad 200 / 238 and 29 / 37; TFLM 287 / 359 and 68 / 113; TFLM-ref 272 / 325; onnx2c 200 / 242 and 101 / 209 | `paper/tables/device.tex` | no |
| Fusion-off flash, RP2040 / ESP32-S3, KB | 54 / 123 and 201 / 259 | `paper/tables/ablations.tex` | no |
| Whole-image flash RP2040, KB | mcugrad <!-- macro:FlashRpMnistCnn -->820 / <!-- macro:FlashRpCifarMobilenet -->1,300; TFLM 939 / 1,423; test set 767 / 1,200 | `\FlashRp*`, `\TestsetFlashRp*` | no |
| TFLM host arena used | 10,368 / 46,800 B (capacity shipped 47,744 / 98,304) | `\HostTflmArena*`, `MILESTONE_8.md` | no |
| `.tflite` sizes | 13,296 B (10 ops, 22 tensors) / 68,000 B (23 ops, 60 tensors) | `MILESTONE_8.md` | no |
| onnx2c host cross-check | MNIST 1,000/1,000 argmax, 144/10,000 elements; CIFAR 395/400, 1,951/4,000, max 3 | `results/notes/onnx2c_baseline.md` | no |
| QEMU ARMv6-M instructions (M) | mcugrad <!-- macro:EmuArmMcugradMnistCnnMInstr -->2.7 / <!-- macro:EmuArmMcugradCifarMobilenetMInstr -->16.1; TFLM-ref 10.0 / 49.2; ratios <!-- macro:EmuArmRatioMnistCnn -->3.64x / <!-- macro:EmuArmRatioCifarMobilenet -->3.05x | `\EmuArm*` | no |
| QEMU Xtensa instructions (M) | mcugrad <!-- macro:EmuXtMcugradMnistCnnMInstr -->2.9 / <!-- macro:EmuXtMcugradCifarMobilenetMInstr -->19.0; TFLM-ref 24.3 / 142.6; ratios <!-- macro:EmuXtRatioMnistCnn -->8.41x / <!-- macro:EmuXtRatioCifarMobilenet -->7.49x (`-O2` vs `-O3`, caveat) | `\EmuXt*` | no |
| QEMU fusion-off cost | <!-- macro:EmuArmNofuseRatioMnistCnn -->1.48x / <!-- macro:EmuArmNofuseRatioCifarMobilenet -->1.52x (ARM), <!-- macro:EmuXtNofuseRatioMnistCnn -->1.26x / <!-- macro:EmuXtNofuseRatioCifarMobilenet -->1.28x (Xtensa) | `\Emu*NofuseRatio*` | no |
| QEMU range / runs / correctness | <!-- macro:EmuRatioMin -->3.1-<!-- macro:EmuRatioMax -->8.4x fewer (ARM 3.05-3.64x; Xtensa end caveated); <!-- macro:EmuRuns -->12 runs; every image byte-identical to host | `\EmuRatioMin`, `\EmuRatioMax`, `\EmuRuns`, `\Emu*Identical` | no |
| Xtensa CCOUNT calibration | 25 instructions per tick; ~0.02% ISR | `results/notes/emulation.md` | no |
| libgcc helpers | `__aeabi_lmul`, `__aeabi_llsl`, `__aeabi_idiv` (ARM); `__ashldi3` (Xtensa); zero libc/libm | `MILESTONE_7.md` | yes |
| Test suite | 1,070 passed, 7 skipped; 1 failure (`test_train_resume.py::test_resume_from_best_checkpoint`) from a missing MNIST download in a fresh worktree, not a code defect | `make test` on this branch, 2026-10-04 | no |
| Boards | RP2040: 264 KB SRAM, 2 MB flash; ESP32-S3: 512 KB SRAM | `paper/main.tex` Sec. IV | yes |
| Device latency, on-device accuracy, stack, clock | PENDING DEVICE, every row | `results/device.csv` | n/a |

---

*End of explainer. If a number here disagrees with `paper/tables/numbers.tex` after
`make -C paper tables`, the macro file wins; regenerate this document's [R] rows from it.*
