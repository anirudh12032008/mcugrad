# mcugrad: A From-Scratch Deep Learning Framework and Ahead-of-Time Compiler for Int8 CNN Inference on Sub-$1 Microcontrollers

## Abstract
Deploying convolutional networks on microcontrollers with a few hundred kilobytes of SRAM
usually means chaining a large training framework, a converter, and an interpreter runtime
or code generator that consumes the converter's output. We present mcugrad, a
dependency-free framework that owns the entire path in one codebase: a tape-based autograd
engine on flat float arrays, a small graph IR with constant folding, BatchNorm folding,
operator fusion and layout normalization, a lifetime-aware static memory planner,
post-training int8 quantization with a bit-exact simulator, and a code generator that emits
one self-contained C99 file with a single static arena and no dynamic allocation. None of
these techniques is new; the contribution is that every stage is small enough to be
verified against the one before it. A 9,122-parameter MNIST CNN and a
38,602-parameter depthwise-separable CIFAR-10 network are trained in mcugrad
and carried through the pipeline. On MNIST, int8 quantization loses one image in
10,000 to fp32 (98.70% vs. 98.69%); the generated C
matches the integer simulator bit for bit on every compared image of both models; the
planner's arena equals the liveness lower bound for both; and on the host, TensorFlow Lite
Micro (TFLM) running the same int8 graph reproduces the generated C's logits exactly, a
property the cross-check first exposed as luck and the quantizer now guarantees by
construction. Firmware for the RP2040 and ESP32-S3 links for both runtimes, giving
model-only flash and static-RAM figures from the ELFs; latency and on-device accuracy are
pending a board. All numbers are generated from committed measurement files; cells marked
PENDING have not been measured.

**Keywords:**
TinyML, microcontrollers, deep learning compilers, int8 quantization, memory planning

## Introduction
Microcontroller inference is dominated by interpreter-style runtimes such as TensorFlow
Lite Micro (TFLM) [david2021tflm], which parse a flatbuffer at start-up, dispatch
kernels through a registry, and plan tensor memory on the device at initialisation. The
interpreter costs flash, RAM and cycles: the MCUNet authors measure the TFLM interpreter
at up to 65% of peak memory and 22% of latency [lin2020mcunet]; Edge Impulse's EON
compiler, which replaces the interpreter with generated code calling the same kernels,
reports a 25-55% SRAM and roughly 35% flash reduction against
TFLM [hymel2022edgeimpulse]; MLonMCU measures 15-30 kB of ROM and at least 12% of
RAM saved by compiling a TFLM model with tflmc at unchanged
latency [vankempen2023mlonmcu,tflmc]; and MicroFlow reports a smaller footprint than
TFLM on the same models [carnelos2024microflow]. Removing the
interpreter by generating per-model code with a static memory plan is therefore well
established: uTensor [utensor], TinyEngine [lin2020mcunet],
DORY [burrello2021dory], EON, onnx2c [kraiskil_onnx2c],
Deeploy [scherer2024deeploy], MicroFlow and microTVM's ahead-of-time
executor [liu2022microtvmaot] all do it. Each consumes a model produced by an external training framework and converter, so the
chain from gradient to generated C spans several large codebases with independent
numerical semantics. The
Flashlight authors argue that this framework complexity is itself an obstacle to systems
research, because it puts the internals out of reach of the people who would change
them [kahn2022flashlight]; micrograd, tinygrad and llm.c are the same argument made
as code [karpathy2020micrograd,tinygrad,karpathy2024llmc].

mcugrad is a research vehicle for a narrower question: if the whole chain, training
included, is one small dependency-free codebase, can every stage be verified against the
one before it, all the way to the integer arithmetic executed on the board? The core
package depends only on the Python standard library plus a small C kernel library for
fp32 training; the emitted artifact is one C99 file with a single static arena. We claim no novelty for any component; the value is in the end-to-end ownership, the
verification chain it enables, and the measurements that chain produces.

Contributions, matched to what is measured:

  - A minimal tensor library with reverse-mode autograd, verified by finite-difference
        tests in float64 for every operator (Sec. [autograd]).
  - A graph IR with constant folding, BatchNorm folding, fusion of conv/matmul with
        the resulting bias-add and ReLU, layout normalization to NHWC and dead-code
        elimination, each pass verified against eager execution (Sec. [ir]).
  - A static memory planner implementing size-descending first-fit (TFLM's
        heuristic), size-descending best-fit (Pisarchyk and Lee's) and a hill-climb over
        placement order, reported against the LOAD lower bound; on the two chain-like
        graphs and one small residual graph studied all three attain it, and only
        hand-built lifetime sets separate them (Sec. [planner]).
  - Post-training int8 quantization with a bit-exact simulator, so that simulator
        accuracy equals the accuracy of the generated C (verified on the host; on-device
        confirmation pending) (Sec. [quant]).
  - A C99 code generator, a two-board harness for a like-for-like comparison with
        TFLM, and a host differential test showing TFLM bit-identical to the generated C
        on both models, which located and fixed a last-bit disagreement in the
        requantization multipliers (Sec. [results]); device measurements are
        pending.

## Related Work
**Runtimes and generators.** TFLM [david2021tflm] is the reference MCU
interpreter: a size-descending first-fit planner and optional vendor kernels, CMSIS-NN on
Cortex-M [lai2018cmsisnn] and ESP-NN on Espressif parts [espnn]; NNoM [nnom]
and TinyMaix [tinymaix] are lighter interpreters. Model-to-source generation predates
TFLM (uTensor, 2017 [utensor]). TinyEngine [lin2020mcunet,lin2023tinymlprogress]
plans at compile time and lowers peak memory by changing operator semantics (in-place
depthwise, patch-based inference [lin2021mcunetv2]), later extended to on-device
training [lin2022ondevice]; on PULP, DORY [burrello2021dory] tiles over
PULP-NN [garofalo2020pulpnn], Deeploy [scherer2024deeploy] emits a fully static
layout, and CMix-NN [capotondi2020cmixnn] adds mixed precision.
EON [hymel2022edgeimpulse], onnx2c [kraiskil_onnx2c],
MicroFlow [carnelos2024microflow] and microTVM's AOT
executor [liu2022microtvmaot,microtvm,chen2018tvm] generate code from TFLite or ONNX
models; Glow [rotem2018glow] and TinyIREE [liu2022tinyiree] reach bare metal from
general compilers. mcugrad's artifact has the same shape (straight-line C, static arena, no
allocator); the difference is that it also owns the model, rather than importing one from
PyTorch [paszke2019pytorch] or TFLite. Its kernels are portable scalar C, so one source
builds for Cortex-M0+ and Xtensa at the cost of any hand-optimised path.

**Memory planning.** Arena placement is offline dynamic storage allocation; the peak
total live size is the LOAD bound [buchsbaum2003opt], which size-descending best-fit
reaches on five of six mobile CNNs and misses by 8% on the sixth [pisarchyk2020efficient].
First-fit on interval graphs has a bounded [kierstead1988firstfit] but at least
five-fold [kierstead2016firstfit] ratio. Beyond heuristics, the literature reorders the
schedule [ahn2020ordering,liberis2019reordering] or solves placement
exactly [steiner2023model,maas2023telamalloc,moffitt2023minimalloc]; TVM's USMP ships a
hill-climb over placement order [tvmusmp]. mcugrad implements TFLM's first-fit,
Pisarchyk and Lee's best-fit and the USMP hill-climb; it keeps the topological order and
operator semantics, so it can at best reach LOAD.

**Quantization.** The int8 scheme is TFLite's [tflitequantspec]: asymmetric
per-tensor activations, symmetric per-channel weights, int32 biases and a fixed-point
requantization multiplier [jacob2018quantization,gemmlowp]; Krishnamoorthi motivates
per-channel weights [krishnamoorthi2018quantizing] and Nagel et al. and Gholami et al.\
survey the field [nagel2021whitepaper,gholami2021survey]. Per-tensor weights collapse
ImageNet MobileNets through BatchNorm-spread depthwise
ranges [krishnamoorthi2018quantizing,sheng2018quantfriendly]; the remedies are
equalisation and bias correction [nagel2019dfq], clipping
calibration [migacz2017tensorrt,wu2020integer,banner2019post] and
AdaRound [nagel2020adaround]. mcugrad uses global min/max calibration only.

**Benchmarking and testing.** MLPerf Tiny [banbury2021mlperftiny,mlperftinyrules]
fixes workloads and a latency protocol; MLonMCU [vankempen2023mlonmcu] and
EdgeMark [hasanpour2025edgemark] automate cross-toolchain comparison;
MicroNets [banbury2021micronets] reports model flash separately from binary size.
Differential compiler testing treats a numerical mismatch between two implementations of one
graph as a bug [liu2023nnsmith,liu2022tzer,lin2023deepdiffer]; our TFLM cross-check is a
two-model instance.

## Method

### Tensor and Autograd
Tensors are flat `array('f')` buffers with an explicit shape, strides and, for
4-D tensors, an explicit `NCHW`/`NHWC` layout. Every operator defines
`forward` and `backward` in the same file and is checked by a
finite-difference test in float64 with \text{rtol}=10^{-3}, \text{atol}=10^{-4}; the
check runs the pure-Python reference path, and the fp32 C kernels are separately tested
against it. Training uses SGD with momentum and Adam; fp32 kernels are plain C loops called
via ctypes.

### Graph IR and Passes
A trained module is traced into a static single-assignment graph of nodes over named
values and constants. Passes run in a fixed order, each rewriting the graph in place:
(i) **constant folding** of shape and elementwise nodes whose inputs are all constants;
(ii) **BatchNorm folding**, which rewrites the preceding convolution or matmul as
w' = w \gamma/\sqrt{\sigma^2+\epsilon} per output channel and
b' = \beta + (b-\mu) \gamma/\sqrt{\sigma^2+\epsilon} [ioffe2015batchnorm,
jacob2018quantization,krishnamoorthi2018quantizing];
(iii) **fusion** of a single-user conv/matmul-bias-ReLU chain into one
`conv2d_fused` or `matmul_fused` node;
(iv) **layout normalization**, which sets every 4-D activation to NHWC, re-packs OIHW
weight constants to OHWI, and inserts a transpose only at NCHW boundaries (a graph input or
output trained in NCHW, or a flatten/reshape whose element order assumes NCHW); and
(v) **dead-code elimination**, which drops nodes unreachable from the outputs and the
now-unused pre-fold weights and BatchNorm statistics.
A pure-Python reference interpreter re-executes the graph after each pass against the
framework's own eager fp32 path with the pure-Python kernels (the C kernels accumulate in a
different order, so bit-identity is defined against the Python path). Trace and constant
folding are bit-identical to eager; BatchNorm folding and fusion change the rounding order
and are checked by tolerance and argmax agreement (Table [ir]).

### Memory Planner
Liveness analysis assigns each intermediate tensor an interval
[\mathit{first_use}, \mathit{last_use}] in topological order (Pisarchyk and Lee's
tensor usage records [pisarchyk2020efficient]). Buffers whose intervals overlap must
not share addresses. We implement (i) **greedy**: size-descending first-fit, the
heuristic of TFLM's planner [david2021tflm]; (ii) **best-fit**: the same
size-descending order, but each buffer takes the free gap with the least slack instead of
the lowest one, which is Pisarchyk and Lee's greedy-by-size for offset
calculation [pisarchyk2020efficient]; and (iii) **hill-climb**: random swaps of the
placement order, accepting non-worsening peaks, as in TVM's USMP [tvmusmp], starting
from the greedy order and stopping as soon as the lower bound is met (on all three
reported graphs it therefore never moves). The lower bound is the maximum over time of the sum of
live, alignment-rounded sizes, i.e. LOAD [buchsbaum2003opt,pisarchyk2020efficient].
Hill-climb is the strategy the code generator emits; its output is a static arena and
per-tensor offsets baked into the generated C.

### Int8 Quantization
We use asymmetric per-tensor int8 affine quantization for activations and symmetric
per-channel (or per-tensor, for ablation) weights, following the TFLite int8
specification [tflitequantspec,jacob2018quantization,krishnamoorthi2018quantizing].
Activation ranges are the global min/max observed on a calibration set of n training
images, the baseline method of Krishnamoorthi [krishnamoorthi2018quantizing]; no
clipping, percentile or entropy calibration is applied. Biases are int32 at scale
s_x s_{w,c}; ReLU is folded into the output clamp; requantization uses gemmlowp's
saturating rounding doubling high multiply and rounding divide by a power of
two [gemmlowp,jacob2018quantization]; softmax uses a 16-bit exponential lookup table
(exercised by tests only, since neither reported model ends in softmax). Every scale is
rounded to float32 at the point it is computed, so the fixed-point multipliers baked into
the C are the ones any consumer of a `.tflite` file, which stores scales as float32,
re-derives from them; without this rounding the multipliers derived from float64 scales
differ in their last bits (Sec. [results]). The simulator
implements exactly the integer arithmetic emitted in C, so simulator accuracy is the
accuracy of the C artifact, verified by host bit-exact tests (Table [quant]).

### Code Generation
The emitter writes one C99 file: quantized weights as `static const` arrays, one
static `int8_t` arena, and a straight-line `model_run()` that calls fused
kernels with compile-time shapes. There is no `malloc`, no VLA, and the int8 path
never links `libm` (onnx2c, by contrast, keeps a libm dependency [kraiskil_onnx2c]).
The generated file includes only `stdint.h` and `stddef.h` and exports a
single symbol, `model_run`. Built with `-ffreestanding -nostdlib` on the
host it has no undefined symbols; compiled alone with either cross-compiler under `-std=c99 -Wall -Wextra
-pedantic -Werror -Os -ffreestanding -nostdlib`, the object references only
`libgcc` integer helpers (64-bit multiply and shift for the requantization
multiplier, and integer division on Cortex-M0+, which lacks it in hardware), no libc or
libm symbol, and still exports only `model_run`. It builds
warning-free with Apple clang under `-Wall -Wextra -pedantic -Werror`; the identical
file compiles warning-free and links into RP2040 firmware with `arm-none-eabi-gcc`
and into ESP32-S3 firmware with `xtensa-esp32s3-elf-gcc`
(Sec. [setup]). Alongside the model, the emitter writes a test-set file of
quantized inputs and their class labels, so a board can report its own accuracy without a
host in the loop.

## Experimental Setup
**Models.** `mnist_cnn` (9,122 parameters): two
conv3{\times}3-BN-ReLU-maxpool stages (8 and 16 channels) and a linear head, trained in
NCHW. `cifar_mobilenet` (38,602 parameters): a MobileNet-v1-shaped
network [howard2017mobilenets] of six depthwise-separable blocks with global average
pooling, trained in NHWC. Neither is an MLPerf Tiny workload [banbury2021mlperftiny]; they were chosen to
exercise every kernel the compiler emits at a size that trains in the pure-Python loop. Both are trained in mcugrad with identical optimizer settings: SGD with
momentum 0.9, base learning rate 0.05, batch size 64, and a per-step cosine schedule
over the full run. `mnist_cnn` trains on MNIST [lecun1998gradient] for
5 epochs with no weight decay and no augmentation;
`cifar_mobilenet` trains on CIFAR-10 [krizhevsky2009cifar] for
40 epochs with weight decay 5\times10^{-4} and standard
augmentation (random crop from a 4-pixel zero pad and random horizontal flip). Inputs are
normalized per dataset with fixed mean and standard deviation. The deployed checkpoints are seed 0 (`mnist_cnn` was also trained with seeds 1
and 2 under the identical recipe to measure seed spread); each log header records the
seed, git SHA and dataset hash, and the checkpoint with the best validation accuracy is
the one traced, quantized and compiled.
A random-weight copy, `cifar_mobilenet_randinit`, is kept only to exercise the
depthwise and average-pool kernels; its accuracy is never reported.

**Boards.** Raspberry Pi RP2040 (dual Cortex-M0+, 264 KB SRAM, 2 MB QSPI flash on
the Pico) and Espressif ESP32-S3 (Xtensa LX7, 512 KB SRAM). The Cortex-M0+ has a 32-bit
multiply only, no hardware divide, no multiply-accumulate or SIMD instructions and no DWT
cycle counter, all of which shape the measurement below. The RP2040 firmware sets the
system clock to 125 MHz and the ESP32-S3 project configures 240 MHz, but the firmware
reports the clock it actually runs at (`clock_hz`) on every run rather than
assuming the configured value.

**Toolchains.** RP2040 images are built with CMake and pico-sdk [picosdk] using
the Arm GNU Toolchain (`arm-none-eabi-gcc` with newlib) at pico-sdk's default
`Release` level (`-O3`), the TFLM image with the same build type; ESP32-S3
images are ESP-IDF [espidf] v5.5.5 projects built with its pinned
`xtensa-esp32s3-elf-gcc`. Both boards' projects link for all three models and both
runtimes.

**Harness.** One portable loop (`firmware/common/bench_main.c`) is linked
with per-board hooks. The model and its test set are compiled into flash as `const`
arrays emitted by the compiler (`testset.c`): the first 1,000 MNIST
test images for `mnist_cnn` and the first 400 CIFAR-10 test images for
`cifar_mobilenet`, the latter bounded by the Pico's flash
(Sec. [results]). After one untimed warm-up inference to populate the XIP cache,
the board times `model_run` on each of the n images in five passes
(compile-time `BENCH_RUNS`), checks the argmax against the stored label on the
first pass, and prints `MCUGRAD_RESULT key=value` lines over USB-CDC/UART, which
`firmware/parse_uart.py` turns into one row of `results/device.csv`.

**Measurement.** Latency follows MLPerf Tiny's
protocol [banbury2021mlperftiny,mlperftinyrules]: the reported figure is the median
of the five per-pass per-image medians, all within one boot; the per-pass medians and the
last pass's per-image min, mean and max are logged so the spread can be
reported [hoefler2015scientific]. MLPerf Tiny's ten-second minimum per run is not
enforced. On the ESP32-S3 cycles come from the Xtensa `ccount` register and
microseconds from `esp_timer`; the Cortex-M0+ has no DWT, so on the RP2040
"cycles" are the 1 MHz hardware timer scaled by the clock in MHz (125-cycle
granularity) and `us_median` is the primary latency figure. Flash and static RAM
are read not from the board but from each toolchain's `size -A` of the linked ELF,
captured verbatim under `results/sizes/` and classified section by section by
`bench/collect_static.py`: flash is `.text + .rodata` plus the flash copy
of `.data` and the boot and metadata sections (on the ESP32-S3 the figure equals
`idf.py size`'s total image size to the byte); static RAM is `.data + .bss`
plus the small RAM sections beside them; heap and stack reservations are excluded, and
any section the classifier has not seen is an error, not a guess. Following
MicroNets [banbury2021micronets], the footprint we report is **model-only flash**:
total flash minus the embedded test-set bytes, which are identical across runtimes;
`results/device.csv` keeps the raw total. Stack usage is a painted high-water mark: the
whole 4 KiB core-0 stack on the RP2040, and the FreeRTOS pre-fill read back through
`uxTaskGetStackHighWaterMark` on a 16 KiB main task on the ESP32-S3.

**Baseline.** The same quantized int8 graph (identical weights, scales and zero
points, after the same passes and calibration set) is serialized by
`bench/export_tflite.py` into a hand-encoded TFLite flatbuffer; no TensorFlow
package is involved, and its structure is verified by reflection in
`tests/test_tflite_export.py`. The TFLM benchmark links the **same** board
hooks, compiles the **same** `testset.c`, registers exactly the builtins the
model uses through a `MicroMutableOpResolver` and prints the same result keys; the
only difference between the two firmware images is the inference call. On the host the
TFLM library is `tflite-micro` [tflitemicro] built with its own Makefile
(reference int8 kernels); on the RP2040 it is `pico-tflmicro` [picotflmicro],
whose build compiles the CMSIS-NN variants of `CONV_2D`,
`DEPTHWISE_CONV_2D` and `FULLY_CONNECTED`, so that baseline is CMSIS-NN
on a core without the DSP extension; the ESP32-S3 project uses the
`esp-tflite-micro` component [esptflitemicro], which pulls in the ESP-NN
assembly kernels [espnn] by default, so there the baseline is vendor-optimised while
mcugrad remains scalar C. On the ESP32-S3 both projects share a custom partition table
with a single 3 MB application partition, because the TFLM `cifar_mobilenet`
image overflows ESP-IDF's default one; ELF section sizes do not depend on it. TFLM's
tensor arena is a compile-time capacity, set to four times mcugrad's planner peak plus
16 KiB because the requirement is only known after `AllocateTensors()`; the
firmware reports the used figure (`arena_used_bytes()`), and a second build with
the arena tightened to it is the one whose static RAM should be compared.

## Results

### Training
Both reference models train end to end in mcugrad with fp32 C kernels driven by the Python
autograd on a single CPU core (per-epoch curves in `results/figures/train_curves.pdf`). `mnist_cnn` reaches a best
validation accuracy of 98.70% on the 10,000-image MNIST test set
after 5 epochs. `cifar_mobilenet` reaches
83.34% on the CIFAR-10 test set at epoch
40 of 40, with a final
training accuracy of 84.47%, i.e. the run is not
overfitting under augmentation and would likely improve with more epochs. Wall-clock time on a shared machine is 42.3 h for the
CIFAR-10 run and 1.1 h for MNIST; these characterize the Python
training loop, not training throughput. Across
3 seeds, `mnist_cnn` reaches a best validation accuracy of
98.21% with a sample standard deviation of 0.91 pp
(range 97.16-98.77%). The spread is dominated by seed 1, which starts from a markedly higher initial loss and
is still at 96.83% training accuracy after five epochs against
99.09% for seed 0: it has not converged under the fixed
five-epoch cosine schedule rather than converged to a worse optimum [picard2021seed].
This seed-to-seed spread is an order of magnitude larger than any fp32-to-int8 or
per-channel-to-per-tensor difference reported below, which is why those differences are
not treated as significant [bouthillier2021variance]. The CIFAR-10 accuracy (single
seed) is below the 85% MLPerf Tiny image-classification
threshold [banbury2021mlperftiny] and below what the same architecture reaches with
longer schedules in larger frameworks; the model serves as a realistic depthwise-separable
workload for the compiler and the boards rather than as an accuracy result.

### Graph IR and pass verification

**Graph IR after each pass vs. eager fp32 (pure-Python reference). Mismatches are output elements whose f32 value differs from eager; argmax agreement is over compared images. Single seed.**

\fittable{
|  | fold_bn | 11 | 17 | 7,544 | 5.7\times10^{-4} | 1,000/1,000 |
| - | - | - | - | - | - | - |
|  | fuse | 6 | 17 | 7,310 | 7.2\times10^{-4} | 1,000/1,000 |
|  | layout | 8 | 19 | 7,310 | 7.2\times10^{-4} | 1,000/1,000 |
|  | dce | 8 | 6 | 7,310 | 7.2\times10^{-4} | 1,000/1,000 |
|  | fold_bn | 43 | 94 | 896 | 7.6\times10^{-5} | 100/100 |
|  | fuse | 16 | 94 | 909 | 1.4\times10^{-4} | 100/100 |
|  | layout | 16 | 94 | 909 | 1.4\times10^{-4} | 100/100 |
|  | dce | 16 | 28 | 909 | 1.4\times10^{-4} | 100/100 |

}

Table [ir] follows the two trained graphs through the pass pipeline of
Sec. [ir]: `mnist_cnn` on the first 1,000 MNIST test images and
`cifar_mobilenet` on the first 100 CIFAR-10 test images. A third
graph, `cifar_mobilenet_randinit` on random NHWC inputs, is kept in
`results/ir.csv` because its weight distribution exercises BatchNorm folding
differently from the trained checkpoint; it is quoted below but omitted from the table. The
reference is the eager fp32 forward pass with the pure-Python kernels, so the comparison is
between two executions of the same floating-point program and not a tolerance test.

The raw trace is bit-identical to eager on every image of all three models; constant
folding leaves the graphs unchanged (its rows equal the traced rows and are omitted)
because the tracer already evaluates constant-only shape and elementwise ops at trace time. BatchNorm folding is the only pass that perturbs
bits: replacing \mathrm{BN}(\mathrm{conv}(x,w)) by
\mathrm{conv}(x, w \gamma/\sqrt{\sigma^2+\epsilon}) plus a bias re-associates the
per-channel scale into the weights, which in fp32 moves a large fraction of the logits in
their last bits (7,544 of the 1,000\times10 `mnist_cnn`
logits, 896 of the 100\times10 trained
`cifar_mobilenet` logits). The maximum relative error of the fully optimized graph is
7.2	imes10^{-4 for `mnist_cnn` and 1.4	imes10^{-4 for the
trained `cifar_mobilenet`; the largest relative errors occur on logits near zero.
Fusion changes where the bias is added relative to the accumulation: on the random-init
network the mismatch count is unchanged (812 after
`fold_bn` and 812 after `fuse`), whereas
on the trained checkpoints it moves from 896 to
909 and from 7,544 to
7,310, because the bias magnitudes reached by training make the fused
accumulation order observable in the last bit. Layout normalization and dead-code elimination leave the counts exactly unchanged (two
of `mnist_cnn`'s remaining 8 nodes are the boundary transposes
of an NCHW-trained model). At every stage of every model the predicted
class agrees with eager on every compared image; the 100-image
`cifar_mobilenet` slice is a kernel-coverage check rather than an accuracy estimate.

### Quantization accuracy

**Post-training int8 quantization accuracy (bit-exact simulator) on the full 10,000-image test set of each dataset, single seed, and host bit-exactness of the generated C against that simulator on the emitted test set (C\neqsim: images whose int8 logits differ in any position; PENDING: no row in the committed host bit-exact CSV).**

\fittable{
| mnist_cnn | per_tensor | 512 | 98.70 | 98.71 | -0.01 | 0 / 1,000 |
| - | - | - | - | - | - | - |
| cifar_mobilenet | per_channel | 512 | 83.34 | 83.08 | 0.26 | 0 / 1,000 |
| cifar_mobilenet | per_tensor | 512 | 83.34 | 83.21 | 0.13 | 0 / 1,000 |

}

*[figure: results/figures/quant_layers.pdf]*
**Accuracy drop when quantizing a single layer's weights to int8 (activations stay fp32).**
Table [quant] evaluates the int8 models through the bit-exact simulator with scales
calibrated on the first 512 training images. On the full 10,000-image MNIST
test set, per-channel weights give 98.69% against 98.70% in fp32;
per-tensor weights give 98.71%. Both differ from fp32 by a single test
image, in opposite directions, consistent with Krishnamoorthi's observation that 8-bit
activations and weights are close to lossless on networks without extreme per-channel range
variation [krishnamoorthi2018quantizing]. On the trained `cifar_mobilenet`,
evaluated on the full 10,000-image CIFAR-10 test set (the fp32 reference runs on the
C kernels, so the per-layer sweep takes minutes rather than hours), per-channel weights give
83.08% against 83.34% in fp32 and
per-tensor weights 83.21%, both a few tenths of a point below
fp32 and inside the sampling noise of a 10,000-image test
set [jordan2024variance]. The literature predicts the opposite ordering, per-tensor weights collapsing ImageNet
MobileNets because BatchNorm-folded depthwise kernels have channel ranges spanning orders
of magnitude [krishnamoorthi2018quantizing, sheng2018quantfriendly]; this checkpoint, 16-128
channels wide, trained for 40 epochs with plain ReLU and
compared at one seed, cannot see that effect, so we make no general claim that per-tensor
weights are free: on this checkpoint the two granularities are indistinguishable. Fig. [quant]
attributes the drop per layer by rounding only that layer's weights through int8 while
keeping activations and every other layer in fp32, the weight-only sensitivity sweep of
Krishnamoorthi and Nagel et al. [krishnamoorthi2018quantizing,nagel2021whitepaper]:
on `mnist_cnn` the linear head is the largest contributor
(0.05 pp per-channel) and the two convolutions are at or
below 0.01 pp; on `cifar_mobilenet` no single layer,
depthwise or pointwise, moves accuracy by more than
0.15 pp in either scheme, and the signs are
mixed, which is the noise floor rather than a sensitivity ranking.

The last column of Table [quant] compares the generated C, built on the host, with
the Python int8 simulator on the emitted test set: 0 mismatches in
1,000 images for the trained `mnist_cnn`, and
0 in 200 for the
random-weight copy (`results/host_bitexact.csv`, not in the table). Because the
simulator is what the accuracy columns were measured with, the accuracy in
Table [quant] is the accuracy of the C artifact on the host: the quantization bench,
the host-built C and the firmware loop built for the host all report the same
`cifar_mobilenet` accuracy on the same images. The device rows will confirm that
the cross-compiled build agrees.

### Memory planning

**Memory planner peak arena vs. LOAD lower bound.**

| mnist_cnn | greedy | 7,840 | 7,840 | 0.0 |
| - | - | - | - | - |
| mnist_cnn | hill_climb | 7,840 | 7,840 | 0.0 |
| mnist_cnn | no_planner | 13,328 | 7,840 | 70.0 |
| cifar_mobilenet | best_fit | 20,480 | 20,480 | 0.0 |
| cifar_mobilenet | greedy | 20,480 | 20,480 | 0.0 |
| cifar_mobilenet | hill_climb | 20,480 | 20,480 | 0.0 |
| cifar_mobilenet | no_planner | 66,688 | 20,480 | 225.6 |
| cifar_resnet_tiny | best_fit | 49,152 | 49,152 | 0.0 |
| cifar_resnet_tiny | greedy | 49,152 | 49,152 | 0.0 |
| cifar_resnet_tiny | hill_climb | 49,152 | 49,152 | 0.0 |
| cifar_resnet_tiny | no_planner | 114,752 | 49,152 | 133.5 |

}

*[figure: results/figures/planner.pdf]*
**Arena peak per planner strategy; dashed line is the LOAD lower bound.**
Table [planner] and Fig. [planner] report the arena peak of each strategy on
the real traced-and-optimized graphs. All three strategies reach the LOAD lower bound on
both models (7,840 B for `mnist_cnn`, 20,480 B for
`cifar_mobilenet`; hill-climb, the strategy the code generator emits, coincides with
the others). This is expected rather than novel: both graphs are single chains in which
each activation overlaps only its producer's input, so at most two tensors are live at any
operator and the bound is the largest adjacent-pair sum, which any size-descending
placement attains. It matches Pisarchyk and Lee's finding that greedy-by-size reaches the bound on
straight-line mobile CNNs and opens a gap only on branchy graphs such as
DeepLab [pisarchyk2020efficient]. With the planner off (every tensor in its own
16-byte-aligned slot, no reuse; `bench/bench_ablations.py`,
`results/ABLATIONS.md`) the arena grows to 13,328 B and
66,688 B, i.e. the planner saves 41.2% and
69.3%, the larger saving reflecting the deeper graph's many
short-lived block outputs; the flash of the planned builds is unchanged
(Table [device]).

**Fusion and planner ablations from emitted binaries (arena from the planner, flash from the linked RP2040/ESP32-S3 ELF; latency PENDING DEVICE).**

\fittable{
| rp2040 | cifar_mobilenet | off | on | PENDING DEVICE | 32 | 1,319 |
| - | - | - | - | - | - | - |
| rp2040 | cifar_mobilenet_randinit | on | on | PENDING DEVICE | 20 | 694 |
| rp2040 | mnist_cnn | on | on | PENDING DEVICE | 8 | 818 |
| rp2040 | mnist_cnn | off | on | PENDING DEVICE | 12 | 820 |
| esp32s3 | cifar_mobilenet | on | on | PENDING DEVICE | 20 | 1,437 |
| esp32s3 | cifar_mobilenet | off | on | PENDING DEVICE | 32 | 1,457 |
| esp32s3 | cifar_mobilenet_randinit | on | on | PENDING DEVICE | 20 | 837 |
| esp32s3 | mnist_cnn | on | on | PENDING DEVICE | 8 | 966 |
| esp32s3 | mnist_cnn | off | on | PENDING DEVICE | 12 | 967 |

}

Fusion off runs the same pipeline without the fuse pass, so
`bias_add` and `relu` survive as separate int8 **affine** nodes, each
with its own calibrated output scale and per-channel requantization table, which is what
an unfused runtime executes; the bare conv or matmul runs the same kernel with a zero bias
and no clamp. The unfused models are emitted, host bit-exact against the simulator
(0 and 0 mismatches in
1,000 images) and cross-built for both boards (Table [ablations]).
Weights are byte-identical in both variants; what fusion removes is the intermediate buffers
and the extra requantization tables. The planned arena rises from 7,840 to
12,544 B on `mnist_cnn` and from 20,480\
to 32,768 B on `cifar_mobilenet`
(60.0% and 60.0%), and the RP2040
static RAM rises by exactly the arena delta, to 28 and
43 KB; model-only flash grows to
54 and 118 KB. Fusion also
costs accuracy when skipped: on the same 1,000 test images the unfused chain,
which rounds to int8 once more per node, scores 98.10% against
98.20% fused on MNIST and 82.70% against
82.90% on CIFAR-10, a drop of 0.10 and
0.20 pp, small and in the direction the arithmetic predicts.
Latency for both ablations awaits a board. To test the prediction that a branchy graph would separate the
strategies, we added `cifar_resnet_tiny`, an untrained
78,042-parameter stem-plus-three-residual-block network whose skip
connections keep three tensors live at the peak. The prediction did not hold: all three
strategies again reach the bound (49,152 B against
114,752 B unplanned, a 57.2% saving),
because every activation in the network is a power-of-two multiple of the alignment and the
three live buffers tile the arena exactly. What separates the strategies is fragmentation,
not concurrency; two hand-built lifetime sets in the planner's test suite, one adversarial
and one shaped like a skip-connection block with non-power-of-two sizes, do separate them,
with hill-climb attaining the bound where first-fit and best-fit do not. This section is therefore a correctness check of the pipeline; the ablation that
matters on a microcontroller is planner on vs. off, and networks with fragmented lifetimes, where scheduling or exact
placement [ahn2020ordering,steiner2023model] would be needed, are out of scope.

### On-device footprint and latency

**On-device footprint, latency and accuracy, int8 (fusion and planner on). Flash (model-only: ELF total minus the embedded test set), static RAM (.data plus .bss) and arena in KB; latency in ms is the median of five per-pass medians over n inferences, one boot.  - : PENDING DEVICE.**

\fittable{
| rp2040 | mcugrad | mnist_cnn | 52 | 23 | 8 |  -  |  -  |
| - | - | - | - | - | - | - | - |
| esp32s3 | mcugrad | cifar_mobilenet | 237 | 37 | 20 |  -  |  -  |
| esp32s3 | mcugrad | mnist_cnn | 199 | 29 | 8 |  -  |  -  |
| rp2040 | tflm | cifar_mobilenet | 222 | 110 |  -  |  -  |  -  |
| rp2040 | tflm | mnist_cnn | 172 | 65 |  -  |  -  |  -  |
| esp32s3 | tflm | cifar_mobilenet | 359 | 113 |  -  |  -  |  -  |
| esp32s3 | tflm | mnist_cnn | 287 | 68 |  -  |  -  |  -  |

}

Table [device] is filled from `results/device.csv`; no board was attached
while this paper was written.

**Measured now, from cross-compiled ELFs.** All ten images (three mcugrad and two TFLM
models per board) link. On the RP2040, model-only flash, the footprint
figure, is 52 KB for the trained `mnist_cnn` and
94 KB for the trained `cifar_mobilenet`, with static
RAM of 23 KB and 31 KB; the raw ELF totals
(818 KB and 1,295 KB, `results/device.csv`) are
dominated by the embedded test set (767 KB and
1,200 KB), which is identical across runtimes. The `cifar_mobilenet` set is 400 images because a 1000-image set of CIFAR-10
`const` data alone overflows the Pico's 2 MB flash; this bounded the test set,
not the model. The planner arena
(7,840 B and 20,480 B) lives inside `.bss`. The TFLM
images link at 172 KB and 222 KB
model-only flash (939 KB and 1,423 KB raw) and
65 KB and 110 KB static RAM with the
shipped, over-provisioned arena capacity. The flash difference is almost entirely code:
on `mnist_cnn`, `.text` is 36 KB for the straight-line
generated C against 136 KB for the interpreter plus six kernels, in line
with the interpreter overhead MCUNet, EON, MLonMCU and MicroFlow
report [lin2020mcunet,hymel2022edgeimpulse,vankempen2023mlonmcu,carnelos2024microflow];
we are not aware of a published interpreter-versus-generated-code figure on a Cortex-M0+. The static-RAM difference is
mostly the arena capacity; rebuilt with the arena tightened to the host-measured
10,368 B, TFLM's `mnist_cnn` static RAM falls to
28 KB. That tightened build is not yet a result: TFLM's used arena on a 32-bit target may
differ from the host figure and must be confirmed from the board's own
`arena_bytes` line. The ESP32-S3 rows of Table [device] come from the
ESP-IDF links in the same way and show the same ordering, mcugrad's images smaller in both
flash and static RAM for both models, with larger absolute figures on both sides, the
runtime-independent cost of the ESP-IDF image.

**Measured now, on the host: a differential test against TFLM.** The TFLM host build
runs the same emitted test sets and agrees with mcugrad's generated C on every output
logit of every image of both models, so the two runtimes are bit-identical, not merely
argmax-identical, through transpose, pad, conv-ReLU, depthwise and pointwise conv,
max-pool, average-pool, reshape and fully-connected; both score
98.20% on the `mnist_cnn` set and 83.25% on
the `cifar_mobilenet` set (per-element counts in
`results/MILESTONE_8.md`). This was not the first outcome: the first run agreed on every argmax but differed in
the least significant bit of a few `cifar_mobilenet` logits. In the reading of
differential compiler testing [liu2023nnsmith,liu2022tzer] that is a bug to be
located (Shin finds the same pattern at accelerator scale: int8 outputs agree exactly only
between targets that share an integer kernel [shin2026int8portable]), and a per-node
comparison against TFLM intermediates
(`results/notes/tflm_mismatch.md`) placed it not in any kernel but in the
per-channel requantization multiplier: mcugrad derived it from float64 calibration scales,
whereas TFLM re-derives it at `Prepare()` time from the float32 scales stored in
the flatbuffer. We are not aware of a prior report naming this cause: an open TensorFlow
issue shows the same last-bit symptom on a re-implementation of quantized
`CONV_2D` [tf104605], the TFLite specification disclaims bit-exactness across
implementations [tflitequantspec], and Chen shows on GPU kernels that the scale
representation, not the kernel, decides cross-implementation
bit-exactness [chen2026deterministic]. Nearly every multiplier of both models differed
in its last bits;
`mnist_cnn`'s bit-identity was luck, none of its multipliers landing on a rounding
boundary. The quantizer now rounds every scale to float32 before deriving multipliers
(Sec. [quant]), so `model.c` and `model.tflite` describe the same
integer program by construction; re-running every bench after the fix changed emitted
constants and no reported accuracy. This is a two-model, two-implementation test, far from
NNSmith-style fuzzing, and we present it as such. TFLM's used arena on the host is 10,368 B for
`mnist_cnn` and 46,800 B for `cifar_mobilenet`,
against 7,840 B and 20,480 B for mcugrad; this is not a
like-for-like planner comparison, since TFLM's arena also holds per-tensor metadata and
keeps `PAD` outputs as separate buffers. Host wall-clock latencies were recorded
but are not reported: a laptop timing says nothing about an MCU, and the TFLM library was
built at its Makefile's own optimization level.

**PENDING DEVICE.** Every latency, cycle-count, on-device accuracy, stack high-water,
TFLM used-arena and `clock_hz` cell on both boards, for both runtimes; nothing is
pending for want of a toolchain or a link. No peer-reviewed int8 CNN latency with a stated
protocol exists for either board; the reference points for the TFLM rows are vendor figures,
588 ms for 96\times96 person detection on both RP2040 cores with
CMSIS-NN [rpi2024tflm] and a 2300 to 54 ms ESP-NN speed-up for int8 person detection
on the ESP32-S3, with 6-14\times on the convolution kernels alone [espnn], while
CMSIS-NN's published 4.6\times is on a Cortex-M7 with SIMD [lai2018cmsisnn] and
does not transfer to the M0+. The flash-and-capture procedure for each board
is in `results/MILESTONE_7.md`, `results/MILESTONE_8.md` and
`results/notes/esp32s3_build.md`.

## Limitations
mcugrad targets small CNNs with static shapes; there is no support for dynamic control
flow, recurrent models or attention, and training is host-side only, unlike
TinyEngine [lin2022ondevice]. Kernels are portable scalar C with no SIMD path, while
the RP2040 and ESP32-S3 TFLM baselines use CMSIS-NN [lai2018cmsisnn] and
ESP-NN [espnn] (Sec. [setup]), so the kernel-quality and interpreter-overhead
axes are not separated; EON [hymel2022edgeimpulse], MicroFlow [carnelos2024microflow]
and CMSIS-NN-optimised code generators are not compared against. The workloads are two
custom networks, not MLPerf Tiny's [banbury2021mlperftiny]; the quantization and
bit-exactness results use single seed-0 checkpoints, only `mnist_cnn` has a measured
seed spread, and no confidence intervals are reported, so differences of a few tenths of a
point are not significant [bouthillier2021variance,pineau2021reproducibility]. Calibration is global min/max only;
clipping, percentile or entropy range setting [migacz2017tensorrt,wu2020integer,
banner2019post], cross-layer equalisation and bias correction [nagel2019dfq], and
AdaRound [nagel2020adaround] are the standard next steps if a larger model shows a
drop. The planner fixes the topological order and does no operator reordering, in-place
depthwise convolution or patch-based
inference [ahn2020ordering,liberis2019reordering,lin2020mcunet,lin2021mcunetv2], so on
graphs with skip connections it would inherit first-fit's gap to the bound. No energy is
measured, and all on-device latency, accuracy and stack rows are PENDING.

**Artifact.** The repository, the captured `size` files and the UART logs
regenerate every table and figure with `make results`, and `make m2-mnist`
reproduces a milestone end to end, in the sense of the ACM badging
definitions [acmbadging] and the NeurIPS reproducibility
checklist [pineau2021reproducibility]; PENDING cells are the ones no committed capture
supports.

**Threats to validity.** Internal: the five latency passes share one boot and one
build, so they capture run-to-run but not boot-to-boot or build-to-build
variation [banbury2021mlperftiny], and the TFLM arena capacity on the board is
inferred from a host measurement. Construct: model-only flash is derived by subtracting
test-set bytes from the ELF rather than read from a linker map per symbol, and
"bit-exact" is defined against mcugrad's own simulator, with TFLM as the only external
oracle. External: two trained chain-like graphs and one untrained residual graph, on two
boards; on the RP2040, build configuration rather than device-to-device variation is
reported to dominate latency [chhetri2026rp2040], but we have not measured a second
board, and nothing here transfers to branchy graphs or ImageNet-scale networks.

## Conclusion
A complete train-to-C99 pipeline for MCU inference fits in a stdlib-only Python package
with a small C kernel library, and every stage from gradients to on-device integer
arithmetic is testable against the one before it. On MNIST the int8 artifact loses one
test image in 10,000 to fp32; on both trained models it runs in an arena equal to
the LOAD bound, the generated C matches the simulator on every compared image and TFLM
matches the generated C on every logit, the last after the cross-check caught a float64-versus-float32 scale rounding that the quantizer
now removes by construction. The RP2040 and ESP32-S3 images link for both runtimes and
their model-only flash and static RAM are known; device latency and on-device accuracy
remain to be measured with the harness described here.
