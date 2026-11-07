# LEARN: everything you need to understand mcugrad

For a first-year ECE student. You need school maths and physics, basic C and basic Python. Each concept below has: what it is, an analogy, a tiny worked example (toy numbers, clearly marked), how mcugrad uses it, one free source, and two self-check questions.

How to read it: Part 1 gives the concepts in learning order. Part 2 walks the project in the order the data flows. Part 3 has five speaking drills. Part 4 has 15 questions a professor might ask. Part 5 is a glossary.

Numbers written like `<!-- macro:Name -->value` are measured results copied from `paper/tables/numbers.tex`. Anything labelled "toy" is invented to make the arithmetic easy and is not a result.

---

# Part 1. Concepts in learning order

## 1. Microcontroller, flash and SRAM
**What it is.** A microcontroller (MCU) is a whole small computer on one chip: a processor, a little memory and pins for sensors. It has two kinds of memory. Flash keeps its contents with the power off and holds the program and constant data (slow to write, read-only while running). SRAM is fast working memory that forgets when power is lost and holds variables and the stack. Typical MCUs have kilobytes of SRAM, not gigabytes.
**Analogy.** Flash is a printed cookbook on the shelf; SRAM is the counter space where you actually chop. A tiny kitchen means you must plan the counter very carefully.
**Worked example (toy).** A chip with 256 KB SRAM and a 1,000 KB program: the program sits in flash, and only variables compete for the 256 KB. If one layer's output needs 300 KB, the model cannot run at all.
**In this project.** The two boards are the RP2040 (Raspberry Pi Pico: two Cortex-M0+ cores, 264 KB SRAM, no SIMD, no floating-point unit) and the ESP32-S3 (two Xtensa LX7 cores at 240 MHz, 512 KB SRAM, has SIMD). Every footprint result in `results/` is a flash or RAM count. The RP2040 runs at <!-- macro:DevRpMcugradMnistCnnClockMhz -->125 MHz in the paper's runs. Board harness: `bench/device_run_rp2040.py`, `bench/device_run_esp32s3.py`.
**Source.** RP2040 datasheet: https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf ; background: https://en.wikipedia.org/wiki/Microcontroller
**Self-check.**
1. Which memory holds the model weights, and which holds the intermediate activations?
<details><summary>Answer</summary>Weights are constants, so they live in flash. Activations change at run time, so they live in SRAM.</details>
2. Why does a runtime that costs 80 KB of extra flash matter on a chip with 2 MB of flash?
<details><summary>Answer</summary>It may not matter for flash on that chip, but SRAM is the tighter limit; the same logic applies to RAM overhead. On smaller chips, and when comparing runtimes, the overhead is a large share of the whole footprint.</details>

## 2. Binary numbers, two's complement and integer overflow
**What it is.** Computers store whole numbers in bits. An int8 is 8 bits and holds -128 to 127 using two's complement (negative numbers are stored so that adding works the same as for positives). Overflow means the true result does not fit and the stored value wraps around. Saturation means clamping to the largest or smallest value instead.
**Analogy.** A car odometer that rolls from 999999 to 000000: overflow. A volume knob that stops at maximum: saturation.
**Worked example (toy).** int8: 100 + 50 = 150, which does not fit. Wrapping gives 150 - 256 = -106. Saturating gives 127. In binary, -1 is 11111111, because 11111111 + 1 = 100000000 and the top bit falls off, leaving 0.
**In this project.** int8 multiplications are summed into a 32-bit accumulator (int32) so they cannot overflow, and results are clamped (saturated) back to int8 at the end. The kernels are in `mcugrad/codegen/kernels/mg_int8.c`; the Python mirror is `mcugrad/quant/int8ops.py`.
**Source.** https://en.wikipedia.org/wiki/Two%27s_complement and https://en.wikipedia.org/wiki/Integer_overflow
**Self-check.**
1. What is the largest product of two int8 values, and does it fit in int8?
<details><summary>Answer</summary>(-128) x (-128) = 16384. It does not fit in int8 (max 127) but fits in int16, which is why sums go into int32.</details>
2. Why saturate instead of wrap when converting back to int8?
<details><summary>Answer</summary>A too-large activation should stay "very large", not become a large negative value; wrapping would flip the meaning.</details>

## 3. Floating point: float32 versus float64
**What it is.** Floating point stores a number as a sign, an exponent and a mantissa (the significant digits), like scientific notation in binary. float32 uses 32 bits and keeps about 7 decimal digits; float64 uses 64 bits and keeps about 16. Most decimals, such as 0.1, cannot be stored exactly, so they are rounded to the nearest representable value.
**Analogy.** Measuring with a ruler marked to 1 mm versus one marked to 0.01 mm. Both round, to different grids.
**Worked example.** 0.1 stored in float32 is 0.100000001490116..., whereas float64 gives 0.1000000000000000055...; they differ by about 1.5 parts in a hundred million. Toy consequence: multiply 25 by 0.49999999 (a "float64-like" value) to get 12.49999975, which rounds to 12; multiply by 0.50000001 (a "float32-like" value) to get 12.5000003, which rounds to 13. Same maths, different integer.
**In this project.** This is the heart of the finding. A `.tflite` file stores scales as float32. If your quantizer keeps float64 scales, the integer multipliers differ from TFLM's in their last bits. Across <!-- macro:ScaleRndTrainedModels -->24 trained graphs, <!-- macro:ScaleRndTrainedMultsDiffPct -->99.0% of multipliers changed when computed both ways, yet only a small number of outputs moved. Study script: `bench/bench_scale_rounding.py`; rule implemented in `mcugrad/quant/quantize.py`.
**Source.** https://floating-point-gui.de/ ; https://en.wikipedia.org/wiki/Single-precision_floating-point_format
**Self-check.**
1. Why can almost all multipliers change while accuracy stays put?
<details><summary>Answer</summary>Each change is a few parts in ten million. An output changes only if the product sits that close to a rounding boundary, which is rare per value, so accuracy barely moves even though most multipliers are different.</details>
2. Is float64 "more correct" than float32 here?
<details><summary>Answer</summary>It is more precise, but not what the file format stores. Matching TFLM means using what the file stores, so float32 is the contract, not the better arithmetic.</details>

## 4. Tensors and data layout
**What it is.** A tensor is a block of numbers with a shape: a vector has 1 dimension, a matrix 2, an image batch 4 (batch, channels, height, width). It is stored in memory as one flat list; the shape and strides say how to find element (i, j, ...). Layout is the order of the dimensions: NCHW (channels before pixels) or NHWC (pixels with channels together).
**Analogy.** A multi-storey car park numbered by one running slot number; shape tells you the floor, row and bay.
**Worked example (toy).** A 2x3 matrix stored row by row as [a,b,c,d,e,f]: element (1,0) is at index 1*3+0 = 3, which is d.
**In this project.** `mcugrad/tensor.py` holds data as a flat `array.array('f')` plus shape and strides; 4-D tensors carry an explicit layout tag. Training uses NCHW; the `layout` pass converts to NHWC, which TFLite uses. See `mcugrad/ir/passes/layout.py`.
**Source.** https://cs231n.github.io/convolutional-networks/ (explains image volumes) ; https://en.wikipedia.org/wiki/Row-_and_column-major_order
**Self-check.**
1. Where is element (2,1) of a 3x4 row-major matrix?
<details><summary>Answer</summary>Index 2*4+1 = 9.</details>
2. Why does mcugrad convert NCHW to NHWC at all?
<details><summary>Answer</summary>To match TFLite's layout so the same weights and arithmetic order can be compared with TFLM.</details>

## 5. Neural networks and CNN layers
**What it is.** A neural network is a chain of simple functions with adjustable numbers (weights). A convolution layer slides a small grid of weights (a kernel) across an image, taking a weighted sum at each position, to detect patterns like edges. ReLU sets negatives to zero. Pooling shrinks the image by keeping the largest value in each patch. A linear (fully connected) layer takes a weighted sum of all inputs. The last layer outputs one score (logit) per class; the highest logit is the prediction (argmax).
**Analogy.** A convolution is a stamp you press at every position of a photo and ask "how well does this pattern match here?"
**Worked example (toy).** Signal [1, 2, 3], kernel [1, 0, -1]: 1x1 + 2x0 + 3x(-1) = -2. After ReLU: 0.
**In this project.** The models are a small MNIST CNN with <!-- macro:ParamsMnistCnn -->9,122 parameters and a CIFAR-10 MobileNet-style network with <!-- macro:ParamsCifarMobilenet -->38,602. Each operator is one file in `mcugrad/ops/` (`conv.py`, `matmul.py`, `pool.py`, `norm.py`, `elementwise.py`), with forward and backward in the same file. Models: `mcugrad/models.py`.
**Source.** 3Blue1Brown neural network series: https://www.3blue1brown.com/topics/neural-networks ; CS231n: https://cs231n.github.io/convolutional-networks/
**Self-check.**
1. What does a convolution kernel's output at one position equal?
<details><summary>Answer</summary>The sum of kernel weights times the image values under it.</details>
2. What is a logit and what is argmax?
<details><summary>Answer</summary>A logit is the raw score for a class; argmax picks the class with the biggest one.</details>

## 6. Training and gradient descent
**What it is.** Training adjusts weights to make a loss (a number measuring how wrong the predictions are) small. Gradient descent computes the slope of the loss with respect to each weight and nudges the weight a small step downhill. The step size is the learning rate. SGD uses a random small batch of data each step.
**Analogy.** Walking down a foggy hill by feeling which way the ground slopes under your feet.
**Worked example (toy).** Loss L(w) = (w-3)^2, start w = 0, learning rate 0.1. Slope = 2(w-3) = -6, so w becomes 0 - 0.1x(-6) = 0.6. Next slope = -4.8, so w = 1.08. It heads toward 3.
**In this project.** `mcugrad/optim.py` has SGD with momentum and Adam; `mcugrad/ops/loss.py` the loss; `bench/train.py` runs training and logs seed, git SHA and dataset hash to `results/logs/`. The fp32 training kernels are C called through ctypes (`mcugrad/_kernels/`) because pure Python is too slow for CIFAR-10.
**Source.** https://cs231n.github.io/optimization-1/ ; https://en.wikipedia.org/wiki/Gradient_descent
**Self-check.**
1. What happens if the learning rate is far too big?
<details><summary>Answer</summary>Steps overshoot the minimum and the loss can bounce or blow up.</details>
2. What is fixed after training, and why does that matter for quantization?
<details><summary>Answer</summary>The weights are fixed. Post-training quantization converts those fixed weights, so the quantization study has no training variable.</details>

## 7. Automatic differentiation (autograd)
**What it is.** To do gradient descent you need slopes for millions of weights. Autograd records each operation as the forward pass runs (a "tape"), then replays it backward applying the chain rule (the slope of a composition is the product of slopes of its parts). This is backpropagation.
**Analogy.** Keeping a receipt of every purchase so that, at the end, you can trace how each item contributed to the total.
**Worked example (toy).** y = a*b + a with a = 2, b = 3. Forward: y = 8. Backward: dy/da = b + 1 = 4, dy/db = a = 2.
**In this project.** `mcugrad/tensor.py` has the Tensor, the tape and `backward()`. Each op's backward is written next to its forward in `mcugrad/ops/`.
**Source.** https://github.com/karpathy/micrograd ; https://en.wikipedia.org/wiki/Automatic_differentiation ; CS231n backprop notes: https://cs231n.github.io/optimization-2/
**Self-check.**
1. Why does the tape run backward?
<details><summary>Answer</summary>The chain rule multiplies slopes from the output back to each input, reusing the work for shared parts.</details>
2. In the toy example, why does `a` get two contributions?
<details><summary>Answer</summary>It is used twice (in a*b and in + a); gradients from each use add up.</details>

## 8. Finite-difference gradient check
**What it is.** A way to test a backward function without trusting it: nudge an input by a tiny h, see how the output changes, and compare that slope with what backward() claims. The central difference is (f(x+h) - f(x-h)) / 2h.
**Analogy.** Checking a speedometer by timing yourself between two mile markers.
**Worked example.** f(x) = x^2 at x = 3 with h = 0.001: (3.001^2 - 2.999^2)/0.002 = (9.006001 - 8.994001)/0.002 = 6, which equals the true slope 2x = 6.
**In this project.** Every operator has a test in `tests/` using float64 with rtol 1e-3, atol 1e-4 (helper: `mcugrad/gradcheck.py`). This is the only oracle for the training maths, because no reference framework such as PyTorch is allowed.
**Source.** CS231n gradient-check notes: https://cs231n.github.io/neural-networks-3/#gradcheck ; https://en.wikipedia.org/wiki/Finite_difference
**Self-check.**
1. Why run the check in float64?
<details><summary>Answer</summary>With float32, rounding error is about the same size as the tiny difference h creates, so the check becomes noise.</details>
2. Does a passing gradient check prove the forward pass is correct?
<details><summary>Answer</summary>No. It shows backward matches forward's slope. A wrong forward with a consistent backward would still pass.</details>

## 9. Computation graphs and intermediate representation (IR)
**What it is.** A computation graph draws a model as nodes (operations) and edges (tensors flowing between them). An intermediate representation (IR) is that graph in a form a compiler can inspect and rewrite, independent of how the model was written.
**Analogy.** A recipe turned into a flow chart so you can see which steps can be merged or skipped.
**Worked example (toy).** x -> Conv -> BatchNorm -> ReLU -> Pool is four nodes and three edges between them.
**In this project.** `mcugrad/ir/trace.py` runs the model once and records the operations as an IR (`mcugrad/ir/nodes.py`); `mcugrad/ir/interp.py` can execute any IR, so every transformed graph can be run and compared. For the MNIST CNN the traced graph has <!-- macro:IrMnistCnnNodesTraced -->11 nodes, and <!-- macro:IrMnistCnnNodesFuse -->6 after fusion.
**Source.** https://en.wikipedia.org/wiki/Intermediate_representation
**Self-check.**
1. Why have an interpreter for the IR if the end goal is C?
<details><summary>Answer</summary>It lets you run the graph before and after each pass and compare the results; that is how passes are verified.</details>
2. What does tracing record that the Python source does not show directly?
<details><summary>Answer</summary>The concrete sequence of operations and shapes actually executed for one input.</details>

## 10. Compiler passes: constant folding and dead-code elimination
**What it is.** A pass is one rewrite of the graph that must not change what it computes. Constant folding evaluates anything that depends only on constants ahead of time. Dead-code elimination (DCE) deletes nodes whose results nobody uses.
**Analogy.** Pre-calculating 60 x 60 x 24 as 86,400 when writing a recipe, and crossing out a step whose result you never use.
**Worked example (toy).** y = x * (2 + 3): fold to y = x * 5. If z = x + 1 is never used, DCE removes it.
**In this project.** `mcugrad/ir/passes/fold_const.py` and `dce.py`. Each pass is re-run against eager fp32 on test images by `mcugrad/ir/verify.py`; constant folding changes nothing at all, and the other passes differ only by floating-point rounding (largest relative error under 1 part in 1,000 on the MNIST CNN; see `results/`).
**Source.** https://en.wikipedia.org/wiki/Constant_folding ; https://en.wikipedia.org/wiki/Dead-code_elimination
**Self-check.**
1. Why re-run the whole network after every pass?
<details><summary>Answer</summary>To catch the exact pass that changed behaviour, instead of finding a bug only at the very end.</details>
2. Why might a pass change results slightly even if the maths is identical?
<details><summary>Answer</summary>Floating-point addition and multiplication are not associative: regrouping changes the last bits.</details>

## 11. BatchNorm folding and operator fusion
**What it is.** BatchNorm (BN) rescales each channel using statistics learned in training. At inference those are constants, so BN can be merged into the preceding convolution's weights and bias (folding). Fusion merges adjacent operations (conv, add bias, ReLU) into one kernel so intermediate results are never stored.
**Analogy.** Instead of writing a number, then rewriting it multiplied, then rewriting it again, do the arithmetic in one go.
**Worked example (toy).** Conv: z = w*x + b with w = 2, b = 1. BN: y = gamma*(z - mu)/sigma + beta with mu = 3, sigma = 2, gamma = 4, beta = 5. Folded: w' = w*gamma/sigma = 4, b' = (b - mu)*gamma/sigma + beta = 1. Check at x = 1: original z = 3, y = 4*0/2 + 5 = 5; folded 4*1 + 1 = 5. Same.
**In this project.** `mcugrad/ir/passes/fold_bn.py` and `fuse.py`. Fusion also matters for quantization: a fused conv-bias-ReLU needs one requantization step, an unfused one needs several. This is why the TFLM comparison uses the fused graph, and why the unfused hash differs.
**Source.** https://en.wikipedia.org/wiki/Batch_normalization (for what BN does); the fold is algebra, as above.
**Self-check.**
1. Why can BN be folded only at inference time?
<details><summary>Answer</summary>During training BN uses statistics of the current batch; at inference it uses fixed running statistics, which are constants.</details>
2. Why does fusion reduce RAM?
<details><summary>Answer</summary>The intermediate tensor between the fused operations never has to exist in memory.</details>

## 12. Liveness and arena planning
**What it is.** A tensor is live from the step that creates it until the last step that reads it. Two tensors that are never live at the same time can share the same bytes. An arena is one big block of memory in which the planner assigns each tensor a fixed offset. The peak-liveness bound is the largest total size of tensors live at once; no layout can use less.
**Analogy.** Reusing the same table in a restaurant for different parties, as long as they do not overlap in time.
**Worked example (toy).** Three steps: t0 (100 B) live over steps 0-1, t1 (60 B) over 1-2, t2 (40 B) over 2-3. At step 1, t0 + t1 = 160 B. At step 2, t1 + t2 = 100 B. Peak = 160 B, so the arena can be 160 B: t0 at offset 0, t1 at 100, t2 reuses offset 0. Without sharing: 200 B.
**In this project.** `mcugrad/planner/liveness.py` finds the intervals, `greedy.py` places largest-first (as TFLM does), `heuristic.py` refines it, and `memmap.py` draws the diagram. For the MNIST CNN the arena is <!-- macro:ArenaMnistCnn -->7,840 bytes against <!-- macro:ArenaNoPlannerMnistCnn -->13,328 with no planner, a saving of <!-- macro:PlannerSavingPctMnistCnn -->41.2%.
**Source.** https://en.wikipedia.org/wiki/Live-variable_analysis ; the planning idea follows Pisarchyk and Lee 2020, "Efficient memory management for deep neural net inference" (arXiv, search the title).
**Self-check.**
1. Why is the peak-liveness sum a lower bound?
<details><summary>Answer</summary>At the moment of peak, all those tensors exist simultaneously and need distinct bytes, so the arena can never be smaller.</details>
2. Why a static arena instead of malloc?
<details><summary>Answer</summary>Memory use is known at compile time, with no fragmentation or allocator behaviour to depend on.</details>

## 13. Quantization: scale and zero point
**What it is.** Quantization stores real numbers as small integers: real ≈ scale x (q - zero_point). The scale is the real size of one integer step; the zero point is the integer that stands for real 0 (so zero is stored exactly). It is chosen from calibration: run some typical data, record the min and max of each tensor, and set the scale so that range fits in 256 integer levels.
**Analogy.** Recording a photo with 256 shades instead of millions; the scale is the gap between shades.
**Worked example (toy).** Range 0 to 6, 256 levels: scale = 6/255 = 0.02353, zero point = -128 (real 0 maps to -128). Real 1.5: q = round(1.5/0.02353) - 128 = 64 - 128 = -64. Back: 0.02353 x (-64 + 128) = 1.506. Error 0.006, less than half a step.
**In this project.** Activations are asymmetric per tensor int8; weights are symmetric (zero point 0) per output channel; biases are int32 at scale s_x x s_w. Calibration is a global min/max over <!-- macro:QuantCalibN -->512 training images (`mcugrad/quant/calibrate.py`, `quantize.py`). Cost on MNIST: <!-- macro:QuantFpAcc -->98.70% accuracy in fp32 against <!-- macro:QuantIntPerChannelAcc -->98.69% in int8.
**Source.** TFLite 8-bit quantization spec: https://www.tensorflow.org/lite/performance/quantization_spec ; Jacob et al. 2018: https://arxiv.org/abs/1712.05877
**Self-check.**
1. Why make zero exactly representable?
<details><summary>Answer</summary>Zero padding and ReLU use 0 constantly; an inexact zero would add a bias on every use.</details>
2. Why per-channel weight scales?
<details><summary>Answer</summary>Different output channels have very different weight ranges; a scale for each fits each range better and loses less accuracy.</details>

## 14. Fixed-point numbers, Q31 multipliers and rounding
**What it is.** Fixed point stores a fraction as an integer with an agreed binary point. In Q31, a 32-bit integer m means the fraction m / 2^31. Multiplying by a real number M < 1 becomes: multiply by m, then shift right 31 bits, with rounding. Rounding to nearest (instead of chopping) halves the average error.
**Analogy.** Working in cents instead of pounds so you never handle fractions.
**Worked example.** M = 0.3. Write 0.3 = 0.6 x 2^-1: mantissa 0.6, shift 1. Q31 integer m = round(0.6 x 2^31) = 1288490189. For acc = 1000: 1000 x m / 2^31 = 600.0 (0.6 x 1000), then shift right 1 gives 300 = 0.3 x 1000. No floating point used at run time.
**In this project.** The multiplier is applied with gemmlowp's saturating rounding doubling high multiply (the high 32 bits of 2 x a x b, rounded) followed by a rounding right shift. Implemented in C in `mg_int8.c` and bit-for-bit in Python in `mcugrad/quant/int8ops.py` and `sim.py`. The exact rounding rule is part of the "integer program"; TFLM uses the same.
**Source.** gemmlowp quantization notes: https://github.com/google/gemmlowp/blob/master/doc/quantization.md ; https://en.wikipedia.org/wiki/Q_(number_format)
**Self-check.**
1. Why a mantissa between 0.5 and 1?
<details><summary>Answer</summary>It uses the full 31 fractional bits of the integer for precision; the leftover power of two goes into the shift.</details>
2. What is lost by using a 31-bit multiplier instead of a float?
<details><summary>Answer</summary>A tiny relative precision, about one part in two billion, which is fine, and it removes any need for floating point on the chip.</details>

## 15. Requantization
**What it is.** After an int8 convolution, the int32 accumulator is in units of s_x x s_w. To store an int8 output in units of s_y it must be rescaled by M = s_x x s_w / s_y, then offset by the output zero point and clamped. This rescaling is requantization.
**Analogy.** Converting a total in euro-cents into dollars: multiply by a rate and round.
**Worked example (toy).** s_x = 0.02, s_w = 0.01, s_y = 0.04, so M = 0.005. acc = 800: 800 x 0.005 = 4, plus output zero point -10 gives -6, then clamp to [-128, 127]: -6.
**In this project.** This is where the finding lives. TFLM computes M in double from the stored float32 scales. A Python quantizer that holds float64 scales gets slightly different M, hence different (m, shift), hence a different integer program. mcugrad rounds each scale to float32 first, then derives M in double. Code: `mcugrad/quant/quantize.py`.
**Source.** TFLite quantization spec (above) and Jacob et al. 2018 section 2.2 (https://arxiv.org/abs/1712.05877).
**Self-check.**
1. Which three scales form M?
<details><summary>Answer</summary>Input activation scale, weight scale for that channel, and output activation scale.</details>
2. Where exactly does float32 versus float64 enter?
<details><summary>Answer</summary>In the stored scales feeding M = s_x x s_w / s_y; rounding them to float32 first reproduces what TFLM derives from the file.</details>

## 16. Interpreter versus code generation
**What it is.** An interpreter is a fixed program that reads a model at run time and decides what to do next. Code generation (ahead-of-time compilation, AOT) writes a program specific to one model before it ever runs, so there is no reading, lookup or planning on the device.
**Analogy.** A tour guide reading a guidebook aloud as you walk, versus a printed itinerary for exactly your trip.
**Worked example (toy).** Interpreter: for each of 6 layers, look up the operator, read its shape, call it. Generated: six function calls with the shapes written into the code.
**In this project.** `mcugrad/codegen/emit.py` writes one C99 file: constant weight arrays, one static arena, a straight-line `model_run()`, no malloc, no variable-length arrays, no maths library. On the RP2040 the model plus runtime takes <!-- macro:LinkmapRpMcugradMnistCnnModelRuntimeKb -->15 KB of flash for MNIST against <!-- macro:LinkmapRpTflmMnistCnnModelRuntimeKb -->93 KB for TFLM with CMSIS-NN.
**Source.** https://en.wikipedia.org/wiki/Interpreter_(computing) ; https://en.wikipedia.org/wiki/Ahead-of-time_compilation ; MCUNet/TinyEngine: https://arxiv.org/abs/2007.10319
**Self-check.**
1. Name one cost of an interpreter and one cost of generated code.
<details><summary>Answer</summary>Interpreter: flash and RAM for the runtime and its operator tables. Generated: each model needs recompiling, and the generator must be trusted.</details>
2. Which tools in the related work remove the interpreter?
<details><summary>Answer</summary>TinyEngine, microTVM AOT, tflmc and onnx2c.</details>

## 17. TFLite, TFLM and FlatBuffers
**What it is.** TensorFlow Lite is Google's compact model format (`.tflite`); TensorFlow Lite for Microcontrollers (TFLM) is the interpreter that runs it on MCUs. A `.tflite` file is a FlatBuffer: a binary layout where data is read in place by offsets, with no parsing step. It stores weights, graph structure, zero points and scales (as float32).
**Analogy.** A book with a page index: you can jump to any item without reading everything before it.
**Worked example (toy).** Header says "tensor table at byte 40"; table entry 3 says "scale at byte 200". Reading is two jumps.
**In this project.** TFLM is the independent oracle. `bench/tflite_export/export.py` is a hand-written FlatBuffer writer (schema in `schema.fbs`) so the TFLM side uses exactly mcugrad's weights, scales and zero points; TensorFlow's own converter is not in the loop. That means the test checks arithmetic, not the choice of quantizer. Host comparison: `bench/compare_tflm_host.py`.
**Source.** https://www.tensorflow.org/lite/microcontrollers ; https://flatbuffers.dev/ ; TFLM paper: https://arxiv.org/abs/2010.08678
**Self-check.**
1. Why write the flatbuffer ourselves?
<details><summary>Answer</summary>So both runtimes get identical quantized parameters; any difference can only come from arithmetic, and no TensorFlow dependency enters the project.</details>
2. What does that choice not test?
<details><summary>Answer</summary>Whether mcugrad's quantizer agrees with TFLite's converter; the abstract says the converter is not in the loop.</details>

## 18. Bit-exactness, differential testing and fuzzing
**What it is.** Two programs are bit-exact if every output byte is identical. Differential testing runs two implementations of one specification on the same inputs and compares; any difference means one is wrong. Fuzzing feeds randomly generated inputs (here, random networks) to find cases nobody thought of.
**Analogy.** Two students solve the same exam independently; wherever answers differ, someone made a mistake.
**Worked example (toy).** Implementation A gives [3, -7, 12], B gives [3, -7, 13]. Accuracy might be equal, but the byte comparison flags the third output.
**In this project.** The chain of comparisons: C versus the Python simulator on <!-- macro:BitexactMnistCnnN -->1,000 MNIST images with <!-- macro:BitexactMnistCnnMismatch -->0 mismatches; then C versus TFLM on the boards, by an FNV-1a hash (a simple fingerprint) over every output byte. The fuzzer `bench/fuzz_codegen.py` built <!-- macro:FuzzModels -->1,000 random CNNs, <!-- macro:FuzzCompileOk -->989 compiled and ran on <!-- macro:FuzzInputs -->7,912 inputs, with <!-- macro:FuzzBytesDiff -->0 differing bytes out of <!-- macro:FuzzBytes -->199,808. Limit: the fuzzer shares the quantizer with the simulator, so it cannot find a quantizer-level bug; TFLM is the second oracle.
**Source.** https://en.wikipedia.org/wiki/Differential_testing ; https://en.wikipedia.org/wiki/Fuzzing ; https://en.wikipedia.org/wiki/Csmith
**Self-check.**
1. Why is "same accuracy" a weak test?
<details><summary>Answer</summary>Rare single-image output differences can leave the accuracy number unchanged.</details>
2. What cannot the fuzzer find, and what covers that gap?
<details><summary>Answer</summary>Bugs shared by the simulator and emitter, such as the multiplier derivation. TFLM, which re-derives multipliers itself, covers it.</details>

## 19. Benchmarking method: median, linker map, peak RAM
**What it is.** A benchmark must be repeatable and honest. The median (middle value) ignores one-off spikes; the mean does not. A linker map is a file the linker writes listing which function or data landed where and how big it is, so flash can be charged to the model and runtime only, not to the board's SDK or the test images. Peak RAM is static data plus the deepest the stack reached.
**Analogy.** Timing a runner five times and quoting the middle time; weighing luggage rather than the whole car.
**Worked example (toy).** Run times in ms: 30, 31, 29, 500, 30 (500 is a glitch). Median 30; mean 124.
**In this project.** Latency is the median over five passes (protocol follows MLPerf Tiny). MNIST on the RP2040: <!-- macro:DevRpMcugradMnistCnnMsMedian -->30.0 ms for mcugrad against <!-- macro:DevRpTflmMnistCnnMsMedian -->42.8 ms for TFLM with CMSIS-NN, a ratio of <!-- macro:DevLatRatioRpTflmMnistCnn -->1.43. Peak RAM is <!-- macro:DevPeakRamRpMcugradMnistCnn -->24 KB against <!-- macro:DevPeakRamRpTflmMnistCnn -->67 KB (TFLM with its shipped arena; the paper also reports a tightened arena). Scripts: `bench/measure.py`, `bench/collect_linkmap.py`, `bench/collect_static.py`. A pass/fail claim was written down before the board runs, and all <!-- macro:DevClaimLegsHolds -->16 verdicts hold.
**Source.** https://en.wikipedia.org/wiki/Median ; https://en.wikipedia.org/wiki/Linker_(computing) ; MLPerf Tiny benchmark: search "MLPerf Tiny benchmark" (arXiv)
**Self-check.**
1. Why commit the claim before measuring?
<details><summary>Answer</summary>It stops you choosing the metric after seeing the data.</details>
2. Why charge flash by linker map?
<details><summary>Answer</summary>Whole-image size would add the SDK and embedded test images equally to everyone and hide the real difference between runtimes.</details>

## 20. SIMD
**What it is.** SIMD (single instruction, multiple data) does the same operation on several values in one instruction, such as four int8 multiplies at once.
**Analogy.** A cashier scanning four items at once instead of one at a time.
**Worked example (toy).** Adding two lists of 4 numbers: scalar needs 4 add instructions; a 4-lane SIMD add needs 1.
**In this project.** The RP2040's Cortex-M0+ has no SIMD, so CMSIS-NN there falls back to generic C, and mcugrad's plain scalar C competes fairly. The ESP32-S3 has SIMD, and TFLM with Espressif's ESP-NN uses it: it takes <!-- macro:DevLatRatioEspTflmMnistCnn -->0.47 and <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26 of mcugrad's time. mcugrad's kernels contain no intrinsics. Be upfront about this.
**Source.** https://en.wikipedia.org/wiki/Single_instruction,_multiple_data ; CMSIS-NN paper: https://arxiv.org/abs/1801.06601
**Self-check.**
1. Why does the result flip between the two boards?
<details><summary>Answer</summary>SIMD hardware helps vendor kernels on the ESP32-S3 and does not exist on the M0+.</details>
2. Could mcugrad close the gap?
<details><summary>Answer</summary>In principle by calling vendor SIMD routines, but then the output would depend on vendor code and lose the single-file property; it is listed as future work.</details>

---

# Part 2. Walkthrough: following the data

1. **Train** (concepts 4-8). `bench/train.py` trains with the fp32 C kernels and `mcugrad/optim.py`. Gradients are checked by finite differences. Output: a trained model.
2. **Save `.mcg`** (concept 4). `mcugrad/io.py` writes the weights in mcugrad's own format; it reloads exactly.
3. **Trace** (9). `mcugrad/ir/trace.py` runs the model once and records the operator graph.
4. **IR passes** (10, 11). Constant folding, BatchNorm folding, conv-bias-ReLU fusion, NHWC layout, dead-code elimination (`mcugrad/ir/passes/`). `verify.py` re-runs the graph after each pass and compares with eager fp32.
5. **Calibrate** (13). `mcugrad/quant/calibrate.py` records the min and max of every tensor over <!-- macro:QuantCalibN -->512 images.
6. **Quantize** (13-15). `quantize.py` builds int8 weights, int32 biases, and (Q31 multiplier, shift) per channel, using float32-rounded scales.
7. **Simulate** (2, 14, 18). `sim.py` and `int8ops.py` run the exact integer arithmetic in Python: the oracle for the C.
8. **Plan memory** (12). `mcugrad/planner/` assigns every tensor an offset in one static arena.
9. **Emit C** (16). `mcugrad/codegen/emit.py` writes `model.c`; `hosttest.py` compiles and compares it with the simulator on the host.
10. **TFLM export path** (17). `bench/tflite_export/export.py` writes a `.tflite` from the same quantized graph; `bench/compare_tflm_host.py` compares TFLM's output with ours on the host.
11. **Fuzzer** (18). `bench/fuzz_codegen.py` makes random CNNs and checks emitter against simulator.
12. **Compile for the board and measure** (1, 19, 20). Firmware under `firmware/`; `bench/device_run_*.py` run it; `collect_linkmap.py` counts flash.
13. **Tables** (19). `bench/make_tables.py` turns `results/*.csv` into `paper/tables/numbers.tex`; no number in the paper is typed by hand.

---

# Part 3. Five explain-it-back drills (one minute each, aloud)

**Drill 1: What does mcugrad do?**
<details><summary>A good answer contains</summary>Whole chain in one stdlib Python codebase; train, quantize to int8, emit one C99 file; no malloc, library or float; runs on RP2040 and ESP32-S3; each stage tested against the previous one; TFLM as outside oracle.</details>

**Drill 2: What is requantization and why does float32 matter?**
<details><summary>A good answer contains</summary>int32 accumulator must be rescaled by M = s_x s_w / s_y into int8; M is stored as a Q31 integer and shift; the .tflite file stores scales as float32 and TFLM derives M from them; float64 scales give slightly different M and a different integer program; fix is round scales to float32 first; effect: <!-- macro:ScaleRndTrainedMultsDiffPct -->99.0% of multipliers change, accuracy unchanged, a few outputs differ.</details>

**Drill 3: How do you know the C is correct?**
<details><summary>A good answer contains</summary>Gradient checks for training; each pass re-run against fp32; C equals integer simulator on the host (<!-- macro:BitexactMnistCnnN -->1,000 images, <!-- macro:BitexactMnistCnnMismatch -->0 mismatches); fuzzer; TFLM as independent oracle by output hash on both boards; and the limit: the fuzzer shares the quantizer, TFLM's converter is not used.</details>

**Drill 4: Why is this faster than TFLM on the Pico but slower on the ESP32-S3?**
<details><summary>A good answer contains</summary>No interpreter, compile-time shapes, straight-line code; M0+ has no SIMD so vendor kernels have no advantage; the TFLM CMSIS-NN build uses the second core and still loses (<!-- macro:DevLatRatioRpTflmMnistCnn -->1.43x, <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20x); ESP32-S3 has SIMD and ESP-NN wins; the registered claim was against TFLM reference kernels (<!-- macro:DevLatRatioRpTflmRefMnistCnn -->3.94x on MNIST).</details>

**Drill 5: What does the memory planner do?**
<details><summary>A good answer contains</summary>Liveness intervals; tensors that do not overlap share bytes; one static arena; peak-liveness lower bound; MNIST <!-- macro:ArenaMnistCnn -->7,840 bytes against <!-- macro:ArenaNoPlannerMnistCnn -->13,328 without planning; no malloc.</details>

---

# Part 4. Fifteen questions a professor or HoD might ask

1. **What problem does this solve?**
<details><summary>Answer</summary>Running a neural network on a cheap chip with a runtime you can inspect and test end to end, and finding out whether a port is truly identical to the standard runtime, not just similar.</details>

2. **Why not just use TensorFlow Lite Micro?**
<details><summary>Answer</summary>TFLM is the benchmark and the oracle. It is an interpreter, so it costs flash and RAM, and it starts from a model converted elsewhere. Here: <!-- macro:LinkmapRpMcugradMnistCnnModelRuntimeKb -->15 KB against <!-- macro:LinkmapRpTflmMnistCnnModelRuntimeKb -->93 KB of flash for MNIST on the Pico.</details>

3. **What exactly is new?**
<details><summary>Answer</summary>No component. The contributions are the end-to-end chain with checks between stages, bit-identity with TFLM on two boards, and a measurement of how much the float32-versus-float64 choice matters.</details>

4. **Did you discover the float32 rule?**
<details><summary>Answer</summary>No. A test-generator issue for CMSIS-NN (AmbiqAI helia-core-tester) reported the same mechanism. We measured how often it changes results.</details>

5. **What is the headline number?**
<details><summary>Answer</summary>On the RP2040 the C is bit-identical to TFLM and <!-- macro:DevLatRatioRpTflmMnistCnn -->1.43x faster (MNIST) and <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20x faster (CIFAR-10) than TFLM with CMSIS-NN.</details>

6. **Is that a fair comparison?**
<details><summary>Answer</summary>It is real, with a caveat: the Cortex-M0+ has no SIMD, so CMSIS-NN has no fast path there. The abstract says so. We also report ESP32-S3, where TFLM wins.</details>

7. **Why does accuracy not show the problem?**
<details><summary>Answer</summary>The differences are in the last bit of a few outputs. On the CIFAR-10 MobileNet <!-- macro:ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff -->32 of <!-- macro:ScaleRndCifarOneZeroSgdSZeroNImages -->10,000 images differ and <!-- macro:ScaleRndCifarOneZeroSgdSZeroArgmaxFlips -->2 change class, which leaves the accuracy figure unchanged.</details>

8. **What does quantization cost in accuracy?**
<details><summary>Answer</summary>Very little here: MNIST <!-- macro:QuantFpAcc -->98.70% in fp32 versus <!-- macro:QuantIntPerChannelAcc -->98.69% in int8.</details>

9. **Why write the framework from scratch?**
<details><summary>Answer</summary>So every number path is visible and testable, and no outside library can change results between versions. It also means the training side can be checked against the quantized side, which converter-based pipelines cannot do.</details>

10. **How do you know your gradients are right?**
<details><summary>Answer</summary>Each operator is checked against finite differences in float64, with a fixed tolerance, with no reference framework.</details>

11. **How was it tested on real hardware?**
<details><summary>Answer</summary>Firmware images ran on an RP2040 and an ESP32-S3, with an output hash over every byte for each runtime. Latency is the median of five passes over <!-- macro:DevRpMcugradMnistCnnN -->1,000 embedded MNIST images. All <!-- macro:DevClaimLegsHolds -->16 pre-registered verdicts hold.</details>

12. **What are the limits?**
<details><summary>Answer</summary>Two small models and two boards; no residual-network comparison against TFLM; the TFLite converter is not in the loop; the fuzzer shares the quantizer with the simulator; SIMD kernels beat us on the ESP32-S3.</details>

13. **Could you have cheated by choosing a weak baseline?**
<details><summary>Answer</summary>We compared against TFLM with both reference and CMSIS-NN kernels, plus onnx2c (<!-- macro:DevLatRatioRpOnnxTwocMnistCnn -->12.76x slower than ours on MNIST on the Pico). The claim was written down before the board runs, and the CMSIS-NN comparison, which is the stronger one, is reported as not pre-registered.</details>

14. **Where would this be used?**
<details><summary>Answer</summary>Cheap sensor nodes needing small, auditable, deterministic inference: keyword spotting, simple vision, anomaly detection. The method (check every stage, fix the scale precision) applies to any int8 port.</details>

15. **What did the AI contribute?**
<details><summary>Answer</summary>The abstract states that Claude (Anthropic) assisted with code and drafting. Be ready to explain every stage yourself, which is what this guide is for.</details>

---

# Part 5. Glossary

- **Accumulator:** the wide (int32) variable that sums many int8 products without overflowing.
- **AOT (ahead-of-time) compilation:** producing the final program before it runs.
- **Arena:** one fixed block of memory in which every tensor gets an offset.
- **Argmax:** the index of the largest score; the predicted class.
- **Autograd:** automatic computation of gradients by recording operations and replaying them backward.
- **Bit-exact:** every output bit identical.
- **BatchNorm (BN):** a layer that rescales each channel using learned statistics.
- **Calibration:** running sample data to record each tensor's range for quantization.
- **CIFAR-10 / MNIST:** small image datasets of tiny colour objects and handwritten digits.
- **CMSIS-NN:** Arm's optimised neural-network kernels for Cortex-M chips.
- **CNN:** convolutional neural network.
- **Constant folding:** computing constant expressions at compile time.
- **Cortex-M0+:** the small 32-bit Arm core in the RP2040, with no SIMD.
- **DCE (dead-code elimination):** deleting results nobody uses.
- **Differential testing:** comparing two implementations of one specification.
- **Flash:** non-volatile memory holding program and constants.
- **Float32 / float64:** 32-bit and 64-bit floating-point numbers.
- **FlatBuffer:** a binary format read in place by offsets; used by `.tflite`.
- **FNV-1a:** a simple hash function used as a fingerprint of output bytes.
- **Fusion:** merging neighbouring operations into one kernel.
- **Fuzzing:** testing with randomly generated inputs.
- **Gradient descent:** repeatedly stepping weights against the slope of the loss.
- **IR (intermediate representation):** the graph form a compiler rewrites.
- **Int8:** an 8-bit signed integer, -128 to 127.
- **Interpreter:** a program that reads a model at run time and executes it.
- **Kernel:** (here) the code implementing one operator; also the small weight grid of a convolution.
- **Linker map:** a file listing what code and data went where and how big.
- **Liveness:** the span between creating a tensor and its last use.
- **Logit:** raw output score for a class.
- **Loss:** a number measuring how wrong the predictions are.
- **MCU:** microcontroller.
- **Median:** the middle value of sorted measurements.
- **Multiplier (Q31) and shift:** an integer pair that approximates multiplication by a real number.
- **NHWC / NCHW:** tensor dimension orders (batch, height, width, channels versus batch, channels, height, width).
- **onnx2c:** a tool that turns ONNX models into C.
- **Overflow:** a result too big for its integer type.
- **Peak RAM:** static data plus the deepest stack use.
- **PTQ (post-training quantization):** quantizing a model after it has been trained.
- **Q31:** a fixed-point format with 31 fractional bits.
- **Requantization:** rescaling an int32 accumulator into int8 output units.
- **ReLU:** a layer that sets negative values to zero.
- **RP2040:** the Raspberry Pi Pico chip.
- **Saturation:** clamping a value to the type's limits.
- **Scale / zero point:** the step size and the integer standing for real 0 in quantization.
- **SIMD:** one instruction operating on several values at once.
- **SRAM:** fast volatile working memory.
- **Tensor:** an n-dimensional array of numbers.
- **TFLM:** TensorFlow Lite for Microcontrollers, Google's interpreter for MCUs.
- **TinyEngine / MCUNet:** an MIT code-generating runtime and model search for MCUs.
- **microTVM AOT, tflmc:** other code generators that remove the interpreter.
