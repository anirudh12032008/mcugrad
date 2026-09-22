# mcugrad: A From-Scratch Deep Learning Framework and Ahead-of-Time Compiler for Int8 CNN Inference on Sub-$1 Microcontrollers

## Abstract
Deploying convolutional networks on microcontrollers with a few hundred kilobytes of SRAM
usually means chaining a large training framework, a converter, and either an interpreter
runtime or a code generator that consumes the converter's output. We present mcugrad, a
dependency-free framework that owns the entire path in one codebase: a tape-based autograd
engine on flat float arrays, a small graph IR with constant folding, BatchNorm folding,
operator fusion and layout normalization, a lifetime-aware static memory planner,
post-training int8 quantization with a bit-exact simulator, and a code generator that emits
a single self-contained C99 file with one static arena and no dynamic allocation. None of
these techniques is new; the contribution is that every stage is small enough to be
verified against the one before it. Two networks are trained in mcugrad, a
9,122-parameter MNIST CNN and a 38,602-parameter
depthwise-separable CIFAR-10 network, and carried through the pipeline. On MNIST,
post-training int8 quantization loses one image in 10,000 to fp32
(98.70% vs. 98.69%); the generated C matches the integer
simulator bit for bit on every compared image of both models; the planner's arena equals
the liveness lower bound for both; and on the host, TensorFlow Lite Micro (TFLM) running
the same int8 graph reproduces the generated C's logits exactly on both models, a property
the cross-check first exposed as luck and the quantizer now guarantees by construction.
Firmware for the RP2040 and the ESP32-S3 cross-compiles and links for both mcugrad and the
TFLM baseline, giving model-only flash and static-RAM figures from the ELFs; latency and
on-device accuracy are pending a board. All numbers in this paper are generated from
committed measurement files; cells marked PENDING have not been measured.

**Keywords:**
TinyML, microcontrollers, deep learning compilers, int8 quantization, memory planning

## Introduction
Microcontroller inference is dominated by interpreter-style runtimes such as TensorFlow
Lite Micro (TFLM) [david2021tflm], which parse a flatbuffer at start-up, dispatch
kernels through a registry, and plan tensor memory on the device at initialisation. The
interpreter costs flash, RAM and cycles: Edge Impulse's EON compiler, which replaces the
TFLM interpreter with generated code calling the same kernels, reports a 25-55% SRAM and
roughly 35% flash reduction against TFLM [hymel2022edgeimpulse], and MicroFlow reports
a smaller footprint than TFLM on the same models [carnelos2024microflow]. Removing the
interpreter by generating per-model code with a static memory plan is therefore well
established: uTensor [utensor], TinyEngine [lin2020mcunet],
DORY [burrello2021dory], EON, onnx2c [kraiskil_onnx2c],
Deeploy [scherer2024deeploy], MicroFlow and microTVM's ahead-of-time
executor [liu2022microtvmaot] all do it. What they share is that each consumes a
model produced by an external training framework and converter, so the chain from gradient
to generated C spans several large codebases with independent numerical semantics. The
Flashlight authors argue that this framework complexity is itself an obstacle to systems
research, because it puts the internals out of reach of the people who would change
them [kahn2022flashlight]; micrograd, tinygrad and llm.c are the same argument made
as code [karpathy2020micrograd,tinygrad,karpathy2024llmc].

mcugrad is a research vehicle for a narrower question: if the whole chain, training
included, is one small dependency-free codebase, can every stage be verified against the
one before it, all the way to the integer arithmetic executed on the board? The core
package depends only on the Python standard library plus a small C kernel library for
fp32 training; the emitted artifact is one C99 file with a single static arena. We do not
claim novelty for any component; the value is in the end-to-end ownership and the
verification chain it enables, and in the measurements that chain produces.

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
**Interpreter runtimes.** TFLM [david2021tflm] is the reference MCU interpreter;
its planner is size-descending first-fit, and it optionally dispatches to vendor kernel
libraries: CMSIS-NN [lai2018cmsisnn] on Cortex-M and ESP-NN [espnn] on Espressif
parts. Lighter interpreter libraries such as NNoM [nnom] and TinyMaix [tinymaix]
load a converted model blob with a smaller runtime. mcugrad's kernels are portable scalar C,
so the same source builds for Cortex-M0+ and Xtensa, at the cost of any hand-optimised path.

**Ahead-of-time generators.** Model-to-source generation for MCUs predates TFLM:
uTensor [utensor] emitted C++ for Mbed in 2017. TinyEngine [lin2020mcunet,
lin2023tinymlprogress] moves scheduling and memory planning to compile time and adds
in-place depthwise convolution and, in MCUNetV2, patch-based inference, which lower peak
memory by changing operator semantics [lin2021mcunetv2]; it was later extended to
on-device training [lin2022ondevice]. On RISC-V/PULP, DORY [burrello2021dory]
generates tiled C over PULP-NN [garofalo2020pulpnn] and Deeploy [scherer2024deeploy]
emits code with a fully static offline memory layout for heterogeneous MCUs; CMix-NN gives
mixed-precision kernels for Cortex-M [capotondi2020cmixnn]. EON [hymel2022edgeimpulse],
onnx2c [kraiskil_onnx2c] and MicroFlow [carnelos2024microflow] generate code from
TFLite or ONNX models; microTVM's AOT executor [liu2022microtvmaot,microtvm] does the
same inside TVM [chen2018tvm]. General compilers reach bare metal through Glow's
low-level IR with static allocation [rotem2018glow] and MLIR-based
TinyIREE [liu2022tinyiree]. mcugrad's emitted artifact is the same shape as these
(straight-line C, static arena, no allocator); the difference is that it also owns the model
that feeds it, rather than importing one from PyTorch [paszke2019pytorch] or TFLite.

**Memory planning.** Placing fixed-lifetime buffers in one arena is offline dynamic
storage allocation; the maximum over time of the total live size is the LOAD bound of
Buchsbaum et al. [buchsbaum2003opt], and Pisarchyk and Lee [pisarchyk2020efficient]
show that size-descending best-fit reaches it on five of six mobile CNNs and comes within
8% on the sixth. First-fit carries no such guarantee in general: on interval graphs its
performance ratio is bounded [kierstead1988firstfit] but at least
five [kierstead2016firstfit]. When the heuristic falls short, the literature reorders
the schedule (SERENITY [ahn2020ordering], Liberis and Lane [liberis2019reordering])
or solves placement exactly (MODeL [steiner2023model],
TelaMalloc [maas2023telamalloc], MiniMalloc [moffitt2023minimalloc]). A hill-climb
over placement order ships in TVM's USMP [tvmusmp]. mcugrad's **greedy** strategy is
TFLM's first-fit, its **best-fit** is Pisarchyk and Lee's Algorithm 3, and its
**hill-climb** is the USMP idea; it fixes the topological order and does not change
operator semantics, so it can at best reach LOAD, not lower it.

**Quantization.** The int8 scheme is TFLite's [tflitequantspec]: asymmetric
per-tensor activations and symmetric per-channel weights with int32 biases and a fixed-point
requantization multiplier, as described by Jacob et al. [jacob2018quantization] and
implemented in gemmlowp [gemmlowp]; Krishnamoorthi's white paper motivates the
per-channel choice [krishnamoorthi2018quantizing], and Nagel et al. and Gholami et al.\
survey the field [nagel2021whitepaper,gholami2021survey]. Per-tensor weight
quantization collapses ImageNet MobileNets because BatchNorm spreads the per-channel weight
range over orders of magnitude [krishnamoorthi2018quantizing], and Sheng et al. trace
the effect to the depthwise layers [sheng2018quantfriendly]; the standard remedies are
cross-layer equalisation and bias correction [nagel2019dfq], clipping-based
calibration [migacz2017tensorrt,wu2020integer,banner2019post] and
AdaRound [nagel2020adaround]. mcugrad uses none of these: global min/max calibration
only.

**Benchmarking and compiler testing.** MLPerf Tiny [banbury2021mlperftiny,
mlperftinyrules] fixes four workloads and a latency protocol; MLonMCU [vankempen2023mlonmcu]
and EdgeMark [hasanpour2025edgemark] automate cross-toolchain comparison;
MicroNets [banbury2021micronets] sets the convention of reporting model flash separately
from binary size. Differential testing of deep learning compilers treats a numerical mismatch
between two implementations of the same graph as a bug [liu2023nnsmith,liu2022tzer,
lin2023deepdiffer]; our TFLM cross-check is a two-model instance of that reading.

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
from the greedy order and stopping as soon as the lower bound is met (on both reported
models it therefore never moves). The lower bound is the maximum over time of the sum of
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
accuracy of the C artifact, verified by host bit-exact tests (Table [bitexact]).

### Code Generation
The emitter writes one C99 file: quantized weights as `static const` arrays, one
static `int8_t` arena, and a straight-line `model_run()` that calls fused
kernels with compile-time shapes. There is no `malloc`, no VLA, and the int8 path
never links `libm` (onnx2c, by contrast, keeps a libm dependency [kraiskil_onnx2c]).
The generated file includes only `stdint.h` and `stddef.h` and exports a
single symbol, `model_run`. Built with `-ffreestanding -nostdlib` on the
host it has no undefined symbols; the cross-compiled objects reference only `libgcc`
integer helpers (64-bit multiply and shift for the requantization multiplier, and integer
division on Cortex-M0+, which lacks it in hardware) and no libc or libm symbol. It builds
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
pooling, trained in NHWC. Neither is an MLPerf Tiny workload [banbury2021mlperftiny];
they were chosen to exercise every kernel the compiler emits at a size that trains in the
pure-Python loop. Both are trained in mcugrad with identical optimizer settings: SGD with
momentum 0.9, base learning rate 0.05, batch size 64, and a per-step cosine schedule
over the full run. `mnist_cnn` trains on MNIST [lecun1998gradient] for
5 epochs with no weight decay and no augmentation;
`cifar_mobilenet` trains on CIFAR-10 [krizhevsky2009cifar] for
40 epochs with weight decay 5\times10^{-4} and standard
augmentation (random crop from a 4-pixel zero pad and random horizontal flip). Inputs are
normalized per dataset with fixed mean and standard deviation. The deployed checkpoints are
seed 0; `mnist_cnn` was additionally trained with seeds 1 and 2 under the identical
recipe to measure seed spread, while `cifar_mobilenet` is a single seed. The log header
records the seed, git SHA and dataset hash. The checkpoint with the
best validation accuracy is the one traced, quantized and compiled in the rest of the paper.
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
the Arm GNU Toolchain (`arm-none-eabi-gcc` with newlib) at the pico-sdk default
`Release` level (`-O3`); the TFLM image uses the same build type. The
ESP32-S3 images are ESP-IDF [espidf] v5.5.5 projects built with its pinned
`xtensa-esp32s3-elf-gcc`; both boards' projects link for all three models and both
runtimes. Independently of the firmware, the generated `model.c` is also compiled
alone with both cross-compilers under `-std=c99 -Wall -Wextra -pedantic -Werror
-Os -ffreestanding -nostdlib`; it compiles warning-free, and on both targets
`model_run` remains the only exported symbol (Sec. [codegen]).

**Harness.** One portable loop (`firmware/common/bench_main.c`) is linked
with per-board hooks. The model and its test set are compiled into flash as `const`
arrays emitted by the compiler (`testset.c`): the first 1,000 MNIST
test images for `mnist_cnn` and the first 400 CIFAR-10 test images for
`cifar_mobilenet`, the latter cut from a larger set so that the array fits the
Pico's flash (Sec. [results]). The board runs one untimed warm-up
inference to populate the XIP cache, then times `model_run` on each of the n
images in five passes over the test set (compile-time `BENCH_RUNS`), checks the
argmax against the stored label on the first pass, and prints the summary as
`MCUGRAD_RESULT key=value` lines over USB-CDC/UART. `firmware/parse_uart.py`
turns a captured log into one row of `results/device.csv`.

**Measurement.** Latency follows MLPerf Tiny's
protocol [banbury2021mlperftiny,mlperftinyrules]: each pass over the n images yields a
per-image median, and the reported figure is the median of the five per-pass medians, all
within one boot; the five per-pass medians are logged so the spread can be
reported [hoefler2015scientific], along with the per-image min, mean and max of the
last pass. MLPerf Tiny's minimum of ten seconds per run is not enforced by the harness;
whether a pass reaches it depends on n and the board. On the ESP32-S3 cycles come from the
Xtensa `ccount` register and microseconds from `esp_timer`. The Cortex-M0+
has no DWT, so on the RP2040 "cycles" are the 1 MHz hardware timer multiplied by the
clock in MHz and have 125-cycle granularity; `us_median` is the primary latency
figure there. Flash and static RAM are not read from the running board but from the
cross-compiled ELF with `size -A` of each toolchain, captured verbatim under
`results/sizes/` and classified section by section by
`bench/collect_static.py`: flash is `.text + .rodata` plus the flash copy
of `.data` and the boot and metadata sections (`.boot2` and
`.binary_info` on the RP2040; the `.iram0`, `.flash` and
`.rtc` text sections on the ESP32-S3, where the figure equals `idf.py size`'s
total image size to the byte); static RAM is `.data + .bss` plus the small RAM
sections beside them (`.ram_vector_table`; `.dram0.data + .dram0.bss +
.noinit`). Heap and stack reservations are excluded, and any section the classifier has not
seen is an error, not a guess. Following
MicroNets [banbury2021micronets], the figure we report as the model's footprint is
**model-only flash**: total flash minus the embedded test-set bytes, i.e. generated code
plus weights (or interpreter plus kernels plus flatbuffer for TFLM). The flash column of
Table [memory] is the raw total and includes the test set, which is identical
across runtimes. Stack usage is a painted high-water mark: on the RP2040 the whole 4 KiB
core-0 stack is filled with a pattern at the top of `main` and scanned after the
run; on the ESP32-S3 the FreeRTOS pre-fill is read back through
`uxTaskGetStackHighWaterMark` on a 16 KiB main task.

**Baseline.** The same quantized int8 graph (identical weights, scales and zero
points), after the same passes and the same calibration set, is serialized by
`bench/export_tflite.py` into a TFLite flatbuffer. The flatbuffer is hand-encoded;
no TensorFlow package is involved, and its structure is verified by reflection in
`tests/test_tflite_export.py`. The TFLM benchmark links the **same** board hook
files and compiles the **same** `testset.c`, registers exactly the builtins the
model uses through a `MicroMutableOpResolver`, and prints the same result keys; the
only difference between the two firmware images is the inference call. On the host the TFLM
library is `tflite-micro` [tflitemicro] built with its own Makefile (reference
int8 kernels); on the RP2040 it is `pico-tflmicro` [picotflmicro], a vendored
TFLM tree whose build compiles the CMSIS-NN kernel variants for `CONV_2D`,
`DEPTHWISE_CONV_2D` and `FULLY_CONNECTED`, so the RP2040 TFLM baseline is
CMSIS-NN on a core without the DSP extension, not the pure reference path. The ESP32-S3
TFLM project depends on the `esp-tflite-micro` component [esptflitemicro],
which pulls in the ESP-NN assembly kernels [espnn] by default, so on that board the
baseline is vendor-optimised while mcugrad remains scalar C. On the ESP32-S3 both
projects use the same custom partition table with a single 3 MB application partition,
because the TFLM `cifar_mobilenet` image overflows ESP-IDF's default one; ELF
section sizes do not depend on the partition table. TFLM's tensor arena is a
compile-time capacity, set generously to four times mcugrad's planner peak plus 16 KiB,
because the requirement is only known after `AllocateTensors()`; the firmware
reports the used figure (`arena_used_bytes()`), and a second build with the arena
tightened to it is the one whose static RAM should be compared.

## Results

**Graph IR after each pass vs. eager fp32 (pure-Python reference). Mismatches are output elements whose f32 value differs from eager; argmax agreement is over compared images. Single seed.**

|  | fold_const | 11 | 13 | 0 | 0 | 1,000/1,000 |
| - | - | - | - | - | - | - |
|  | fold_bn | 11 | 17 | 7,544 | 5.7\times10^{-4} | 1,000/1,000 |
|  | fuse | 6 | 17 | 7,310 | 7.2\times10^{-4} | 1,000/1,000 |
|  | layout | 8 | 19 | 7,310 | 7.2\times10^{-4} | 1,000/1,000 |
|  | dce | 8 | 6 | 7,310 | 7.2\times10^{-4} | 1,000/1,000 |
|  | fold_const | 43 | 68 | 0 | 0 | 100/100 |
|  | fold_bn | 43 | 94 | 896 | 7.6\times10^{-5} | 100/100 |
|  | fuse | 16 | 94 | 909 | 1.4\times10^{-4} | 100/100 |
|  | layout | 16 | 94 | 909 | 1.4\times10^{-4} | 100/100 |
|  | dce | 16 | 28 | 909 | 1.4\times10^{-4} | 100/100 |
|  | fold_const | 43 | 68 | 0 | 0 | 100/100 |
|  | fold_bn | 43 | 94 | 812 | 1.8\times10^{-4} | 100/100 |
|  | fuse | 16 | 94 | 812 | 1.8\times10^{-4} | 100/100 |
|  | layout | 16 | 94 | 812 | 1.8\times10^{-4} | 100/100 |
|  | dce | 16 | 28 | 812 | 1.8\times10^{-4} | 100/100 |

}

**On-device latency and accuracy, int8 (fusion and planner on). Latency is the median of five per-pass medians over n inferences, one boot.**

| rp2040 | mcugrad | cifar_mobilenet_randinit | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| - | - | - | - | - | - | - | - |
| rp2040 | mcugrad | mnist_cnn | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mcugrad | cifar_mobilenet | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mcugrad | cifar_mobilenet_randinit | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mcugrad | mnist_cnn | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| rp2040 | tflm | cifar_mobilenet | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| rp2040 | tflm | mnist_cnn | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | tflm | cifar_mobilenet | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | tflm | mnist_cnn | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |

}

**On-device memory footprint. The flash column is the raw ELF total and includes the embedded test set; model-only flash is given in the text.**

| rp2040 | mcugrad | cifar_mobilenet_randinit | 20 | 29 | PENDING DEVICE | 694 |
| - | - | - | - | - | - | - |
| rp2040 | mcugrad | mnist_cnn | 8 | 23 | PENDING DEVICE | 818 |
| esp32s3 | mcugrad | cifar_mobilenet | 20 | 37 | PENDING DEVICE | 1,437 |
| esp32s3 | mcugrad | cifar_mobilenet_randinit | 20 | 35 | PENDING DEVICE | 837 |
| esp32s3 | mcugrad | mnist_cnn | 8 | 29 | PENDING DEVICE | 966 |
| rp2040 | tflm | cifar_mobilenet | PENDING DEVICE | 110 | PENDING DEVICE | 1,423 |
| rp2040 | tflm | mnist_cnn | PENDING DEVICE | 65 | PENDING DEVICE | 939 |
| esp32s3 | tflm | cifar_mobilenet | PENDING DEVICE | 113 | PENDING DEVICE | 1,560 |
| esp32s3 | tflm | mnist_cnn | PENDING DEVICE | 68 | PENDING DEVICE | 1,054 |

}

**Post-training int8 quantization accuracy (bit-exact simulator). MNIST: full 10,000-image test set; CIFAR-10: the first 1,000 test images, the subset also used for bit-exactness. Single seed; no confidence intervals.**

| mnist_cnn | mnist | per_tensor | 512 | 98.70 | 98.71 | -0.01 |
| - | - | - | - | - | - | - |
| cifar_mobilenet | cifar10 | per_channel | 512 | 83.30 | 82.90 | 0.40 |
| cifar_mobilenet | cifar10 | per_tensor | 512 | 83.30 | 83.30 | 0.00 |

}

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

**Host bit-exactness: generated C vs. int8 simulator. A mismatch is any image whose int8 logits differ in any position.**

| cifar_mobilenet_randinit | 200 | 0 |
| - | - | - |
| cifar_mobilenet | 1,000 | 0 |

*[figure: results/figures/latency.pdf]*
**Latency per inference, mcugrad vs. TFLM, per board and model.**

*[figure: results/figures/memory.pdf]*
**RAM (arena, static, stack) and flash per configuration.**

*[figure: results/figures/quant_layers.pdf]*
**Accuracy drop when quantizing a single layer's weights to int8 (activations stay fp32).**

*[figure: results/figures/planner.pdf]*
**Arena peak per planner strategy; dashed line is the LOAD lower bound.**

*[figure: results/figures/train_curves.pdf]*
**Training loss and validation accuracy per run.**

### Training
Both reference models train end to end in mcugrad with fp32 C kernels driven by the Python
autograd on a single CPU core (Fig. [train]). `mnist_cnn` reaches a best
validation accuracy of 98.70% on the 10,000-image MNIST test set
after 5 epochs. `cifar_mobilenet` reaches
83.34% on the CIFAR-10 test set at epoch
40 of 40, with a final
training accuracy of 84.47%, i.e. the run is not
overfitting under augmentation and would likely improve with more epochs. Wall-clock time is
42.3 h for the CIFAR-10 run and
1.1 h for MNIST, on a shared machine; these times characterize the
Python training loop and are not a claim about training throughput. Across
3 seeds, `mnist_cnn` reaches a best validation accuracy of
98.21% with a sample standard deviation of 0.91 pp
(range 97.16-98.77%). The spread is dominated by seed 1,
which starts from a markedly higher initial loss and is still at
96.83% training accuracy after five epochs against
99.09% for seed 0, i.e. it has not converged under the fixed
five-epoch cosine schedule rather than converged to a worse optimum; a longer schedule would
be expected to close most of the gap. This seed-to-seed spread is an order of magnitude larger
than any fp32-to-int8 or per-channel-to-per-tensor difference reported below, which is why
those differences are not treated as significant. The CIFAR-10 model is a single seed. The CIFAR-10 accuracy is below the 85% MLPerf Tiny image
classification threshold and below what the same architecture reaches with longer
schedules in larger frameworks; the model serves as a realistic depthwise-separable
workload for the compiler and the boards rather than as an accuracy result.

### Graph IR and pass verification
Table [ir] follows the three traced graphs through the pass pipeline of
Sec. [ir]: the trained `mnist_cnn` on the first 1,000 MNIST test
images, the trained `cifar_mobilenet` on the first 100 CIFAR-10 test
images, and `cifar_mobilenet_randinit` on random NHWC inputs, kept because its
weight distribution exercises BatchNorm folding differently from the trained checkpoint. The
reference is the eager fp32 forward pass with the pure-Python kernels, so the comparison is
between two executions of the same floating-point program and not a tolerance test.

The raw trace is bit-identical to eager on every image of all three models; constant
folding leaves the graphs unchanged because the tracer already evaluates constant-only
shape and elementwise ops at trace time. BatchNorm folding is the only pass that perturbs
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
accumulation order observable in the last bit. Layout normalization and dead-code
elimination leave the counts exactly unchanged. Node count falls from
11 to 8 for `mnist_cnn` (two of the
remaining nodes being the boundary transposes of an NCHW-trained model) and from
43 to 16 for `cifar_mobilenet`;
constants fall from 13 to 6 and from
68 to 28 once DCE removes the
pre-fold weights and BatchNorm statistics. At every stage of every model the predicted
class agrees with eager on every compared image; the 100-image
`cifar_mobilenet` slice is a kernel-coverage check rather than an accuracy estimate.

### Quantization accuracy
Table [quant] evaluates the int8 models through the bit-exact simulator with scales
calibrated on the first 512 training images. On the full 10,000-image MNIST
test set, per-channel weights give 98.69% against 98.70% in fp32;
per-tensor weights give 98.71%. Both differ from fp32 by a single test
image, in opposite directions, consistent with Krishnamoorthi's observation that 8-bit
activations and weights are close to lossless on networks without extreme per-channel range
variation [krishnamoorthi2018quantizing]. On the trained `cifar_mobilenet`,
evaluated on the first 1,000 test images, the subset the bit-exactness
test also uses (the pure-Python fp32 reference is about a second per image and the
per-layer sweep needs a full pass per layer and scheme, so the full test set does not fit
the compute budget; `results/MILESTONE_5.md` records the timing), per-channel weights give
82.90% against 83.30% in fp32 and
per-tensor weights 83.30%. The literature predicts the
opposite ordering: per-tensor weights collapse ImageNet MobileNets because
BatchNorm-folded depthwise kernels have channel ranges spanning orders of
magnitude [krishnamoorthi2018quantizing, sheng2018quantfriendly]. This checkpoint
cannot see that effect: it is 16-128 channels wide, trained for
40 epochs on CIFAR-10 with plain ReLU, and the comparison
is one seed on a subset whose binomial standard error exceeds every difference in the
table. We therefore make no
general claim that per-tensor weights are free; on this checkpoint, within single-seed
binomial noise, the two granularities are indistinguishable. Fig. [quant]
attributes the drop per layer by rounding only that layer's weights through int8 while
keeping activations and every other layer in fp32, the weight-only sensitivity sweep of
Krishnamoorthi and Nagel et al. [krishnamoorthi2018quantizing,nagel2021whitepaper]:
on `mnist_cnn` the linear head is the largest contributor
(0.05 pp per-channel) and the two convolutions are at or
below 0.01 pp; on `cifar_mobilenet` no single layer,
depthwise or pointwise, moves accuracy by more than
0.40 pp in either scheme, and the signs are
mixed, which is the noise floor rather than a sensitivity ranking.

### Memory planning
Table [planner] and Fig. [planner] report the arena peak of each strategy on
the real traced-and-optimized graphs. All three strategies reach the LOAD lower bound on
both models (7,840 B for `mnist_cnn`, 20,480 B for
`cifar_mobilenet`; hill-climb, the strategy the code generator emits, coincides with
the others). This is expected rather than novel: both graphs are single chains in which
each activation overlaps only its producer's input, so at most two tensors are live at any
operator and the bound is the largest adjacent-pair sum, which any size-descending
placement attains. It matches Pisarchyk and Lee's finding that greedy-by-size reaches the
bound on straight-line mobile CNNs and opens a gap only on branchy graphs such as
DeepLab [pisarchyk2020efficient]; first-fit is not optimal in general, with a
performance ratio of at least five on adversarial interval
graphs [kierstead2016firstfit]. With the planner off (one buffer per tensor) the arena
grows to 13,328 B and 66,688 B, i.e. the planner
saves 41.2% and 69.3%
(Sec. [ablations]). To test the prediction that a branchy graph would separate the
strategies, we added `cifar_resnet_tiny`, an untrained
78,042-parameter stem-plus-three-residual-block network whose skip
connections keep three tensors live at the peak. The prediction did not hold: all three
strategies again reach the bound (49,152 B against
114,752 B unplanned, a 57.2% saving),
because every activation in the network is a power-of-two multiple of the alignment and the
three live buffers tile the arena exactly. What separates the strategies is fragmentation,
not concurrency; two hand-built lifetime sets in the planner's test suite, one adversarial
and one shaped like a skip-connection block with non-power-of-two sizes, do separate them,
with hill-climb attaining the bound where first-fit and best-fit do not. The planner
section is therefore a correctness check of the pipeline; the ablation that matters on a
microcontroller is planner on vs. off, and real networks with fragmented lifetimes, where
scheduling or exact placement [ahn2020ordering,steiner2023model] would be needed, are
out of scope.

### Host bit-exactness
Table [bitexact] compares the generated C, built on the host, with the Python int8
simulator on the emitted test set: 0 mismatches in
1,000 images for the trained `mnist_cnn`,
0 in 1,000 for the trained
`cifar_mobilenet`, and 0 in
200 for the random-weight copy. Because the simulator is
what Table [quant] was measured with, the accuracy in Table [quant] is the
accuracy of the C artifact on the host: the quantization bench, the host-built C and the
firmware loop built for the host all report the same `cifar_mobilenet` accuracy on
the same images. The device rows will confirm that the cross-compiled build agrees.

### On-device footprint and latency
Tables [latency] and [memory] are filled from `results/device.csv`.
No board was attached to the measurement host while this paper was written, so the state
of each cell is as follows.

**Measured now, from cross-compiled ELFs.** All ten images, three mcugrad models and
two TFLM models on each board, link. On the RP2040, model-only flash, the footprint
figure, is 52 KB for the trained `mnist_cnn` and
94 KB for the trained `cifar_mobilenet`, with static
RAM of 23 KB and 31 KB; the raw ELF totals in
Table [memory] (818 KB and 1,295 KB) are dominated
by the embedded test set (767 KB and
1,200 KB), which is identical across runtimes. The
`cifar_mobilenet` set is 400 images because a 1000-image set of CIFAR-10
`const` data alone exceeds the Pico's 2 MB flash and the link failed with a
`.rodata` overflow; this bounded the test set, not the model. The planner arena
(7,840 B and 20,480 B) lives inside `.bss`. The TFLM
images link at 172 KB and 222 KB
model-only flash (939 KB and 1,423 KB raw) and
65 KB and 110 KB static RAM with the
shipped, over-provisioned arena capacity. The flash difference is almost entirely code:
on `mnist_cnn`, `.text` is 36 KB for the straight-line
generated C against 136 KB for the interpreter plus six kernels, in line
with the interpreter overhead EON and MicroFlow
report [hymel2022edgeimpulse,carnelos2024microflow]. The static-RAM difference is
mostly the arena capacity; rebuilt with the arena tightened to the host-measured
10,368 B, TFLM's `mnist_cnn` static RAM falls to
28 KB. That tightened build is not yet a result, because
TFLM's used arena on a 32-bit target may differ from the host figure and must be confirmed
from the board's own `arena_bytes` line. The ESP32-S3 rows of
Table [memory] come from the ESP-IDF links in the same way; the ordering between
runtimes is the same as on the RP2040, with mcugrad's images smaller in both flash and
static RAM for both models; the absolute figures are larger on both sides, the
runtime-independent cost of the ESP-IDF image.

**Measured now, on the host: a differential test against TFLM.** The TFLM host build
runs the same emitted test sets and agrees with mcugrad's generated C on every output
logit of every image of both models, so the two runtimes are bit-identical, not merely
argmax-identical, through transpose, pad, conv-ReLU, depthwise and pointwise conv,
max-pool, average-pool, reshape and fully-connected; both score
98.20% on the `mnist_cnn` set and 83.25% on
the `cifar_mobilenet` set (per-element counts in
`results/MILESTONE_8.md`). This was not the first outcome. The first run agreed on
every argmax but differed in the least significant bit of a few `cifar_mobilenet`
logits; in the reading of differential compiler
testing [liu2023nnsmith,liu2022tzer] that is a bug to be located, and a per-node
comparison against TFLM intermediates (`results/notes/tflm_mismatch.md`) placed it
not in any kernel but in the per-channel requantization multiplier: mcugrad derived it
from float64 calibration scales, whereas TFLM re-derives it at `Prepare()` time
from the float32 scales stored in the flatbuffer. Nearly every multiplier of both models
differed in its last bits; `mnist_cnn`'s bit-identity was luck, none of its
multipliers landing on a rounding boundary. The quantizer now rounds every scale to
float32 before deriving multipliers (Sec. [quant]), so `model.c` and
`model.tflite` describe the same integer program by construction; re-running every
bench after the fix changed emitted constants and no reported accuracy. This is a
two-model, two-implementation test, far from the scale of NNSmith-style fuzzing, and we
present it as such. TFLM's used arena on the host is 10,368 B for
`mnist_cnn` and 46,800 B for `cifar_mobilenet`,
against 7,840 B and 20,480 B for mcugrad; this is not a
like-for-like planner comparison, since TFLM's arena also holds per-tensor metadata and
keeps `PAD` outputs as separate buffers. Host wall-clock latencies were recorded
but are not reported: a laptop timing says nothing about an MCU, and the TFLM library was
built at its Makefile's own optimization level.

**PENDING DEVICE.** Every latency, cycle-count, on-device accuracy, stack high-water,
TFLM used-arena and `clock_hz` cell on both boards, for both runtimes. Nothing is
pending for want of a toolchain or a link. The exact flash-and-capture procedure for each
board is in `results/MILESTONE_7.md`, `results/MILESTONE_8.md` and
`results/notes/esp32s3_build.md`; `bench/collect_static.py` merges a
captured log into the CSV without hand editing.

## Ablations

**Effect of fusion and memory planning (mcugrad only). Arena from the host planner on the real IR, flash from the linked ELF; latency PENDING DEVICE.**

| rp2040 | cifar_mobilenet_randinit | on | on | PENDING DEVICE | 20 | 694 |
| - | - | - | - | - | - | - |
| rp2040 | mnist_cnn | on | on | PENDING DEVICE | 8 | 818 |
| esp32s3 | cifar_mobilenet | on | on | PENDING DEVICE | 20 | 1,437 |
| esp32s3 | cifar_mobilenet_randinit | on | on | PENDING DEVICE | 20 | 837 |
| esp32s3 | mnist_cnn | on | on | PENDING DEVICE | 8 | 966 |

}

The arena columns of Table [ablations] are computed on the host from the real IR of
the two trained checkpoints (`bench/bench_ablations.py`,
`results/ABLATIONS.md`); the latency column is PENDING DEVICE. **Planner off**
places every tensor in its own 16-byte-aligned slot with no reuse; **planner on** is the
hill-climbing strategy the code generator emits. The planner reduces the arena from
13,328 B to 7,840 B on `mnist_cnn`
(41.2%) and from 66,688 B to
20,480 B on `cifar_mobilenet` (69.3%),
the larger saving reflecting the deeper graph's many short-lived block outputs. **Fusion
off** runs the same pipeline without the fuse pass, so `bias_add` and `relu`
remain separate nodes with their own buffers; it leaves the weight bytes unchanged and
raises the planned arena on both models (`results/ABLATIONS.md`). Two caveats bound
this table. The quantizer only handles fused nodes, so the fusion-off graph cannot be
quantized or emitted today: there is no fusion-off binary and there will be no fusion-off
latency row. The planner-off latency rows need a build with the `no_planner`
strategy and a board. The quantization-granularity ablation is in Table [quant].

## Limitations
mcugrad targets small CNNs with static shapes; there is no support for dynamic control
flow, recurrent models or attention, and training is host-side only, unlike
TinyEngine [lin2022ondevice]. Kernels are portable scalar C with no SIMD path; the
RP2040 TFLM baseline uses CMSIS-NN kernels [lai2018cmsisnn] and the host baseline
TFLM's reference kernels, and on the ESP32-S3 the baseline uses ESP-NN [espnn]
while mcugrad does not, so the kernel-quality and interpreter-overhead axes are not
separated. EON [hymel2022edgeimpulse], MicroFlow [carnelos2024microflow] and
CMSIS-NN-optimised code generators are not compared against; TFLM is the only baseline.
The workloads are two custom networks, not MLPerf Tiny's [banbury2021mlperftiny].
The quantization and bit-exactness results use the seed-0 checkpoints; only
`mnist_cnn` has a measured seed spread, the CIFAR-10 int8 accuracy is on a
1,000-image subset, and no confidence intervals are reported, so
differences of a few test images are not significant. Calibration is global min/max only;
clipping, percentile or entropy range setting [migacz2017tensorrt,wu2020integer,
banner2019post], cross-layer equalisation and bias correction [nagel2019dfq], and
AdaRound [nagel2020adaround] are the standard next steps if a larger model shows a
drop. The planner fixes the topological order and does no operator reordering, in-place
depthwise convolution or patch-based
inference [ahn2020ordering,liberis2019reordering,lin2020mcunet,lin2021mcunetv2], so on
graphs with skip connections it would inherit first-fit's gap to the bound. No energy is
measured. All on-device latency, accuracy and stack rows are PENDING; only ELF-derived
sizes are reported for either board. The host cross-check against TFLM is the only
external oracle, and it compares two implementations on two models.

**Threats to validity.** Internal: the five latency passes share one boot and one
build, so they capture run-to-run but not boot-to-boot or build-to-build
variation [banbury2021mlperftiny], and the TFLM arena capacity
on the board is inferred from a host measurement. Construct: model-only flash is derived by
subtracting test-set bytes from the ELF rather than read from a linker map per symbol, and
"bit-exact" is defined against mcugrad's own simulator, with TFLM as the only external
oracle. External: two trained chain-like graphs and one untrained residual graph, on two
boards; on the RP2040, build configuration
rather than device-to-device variation is reported to dominate
latency [chhetri2026rp2040], but we have not measured a second board, and nothing here
transfers to branchy graphs or ImageNet-scale networks.

## Conclusion
A complete train-to-C99 pipeline for MCU inference fits in a stdlib-only Python package
with a small C kernel library, and every stage from gradients to on-device integer
arithmetic is testable against the one before it. On MNIST the int8 artifact loses one
test image in 10,000 to fp32; on both trained models it runs in an arena equal to
the LOAD bound and is bit-identical between simulator, generated C and TFLM, the last
after the cross-check caught a float64-versus-float32 scale rounding that the quantizer
now removes by construction. The RP2040 and ESP32-S3 images link for both runtimes and
their model-only flash and static RAM are known; device latency and on-device accuracy
remain to be measured with the harness described here.
