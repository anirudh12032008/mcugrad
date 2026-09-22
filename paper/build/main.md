# mcugrad: A From-Scratch Deep Learning Framework and Ahead-of-Time Compiler for Int8 CNN Inference on Sub-$1 Microcontrollers

## Abstract
Deploying convolutional networks on microcontrollers with a few hundred kilobytes of SRAM
usually means chaining a large training framework, a converter, and an interpreter-based
runtime. We present mcugrad, a dependency-free framework that covers the entire path in one
codebase: a tape-based autograd engine on flat float arrays, a small graph IR with
constant folding, BatchNorm folding, operator fusion and layout normalization, a
lifetime-aware static memory planner, post-training int8 quantization with a bit-exact
simulator, and a code generator that emits a single self-contained C99 file with one static
arena and no dynamic allocation. Two networks are trained in mcugrad, a
9,122-parameter MNIST CNN and a 38,602-parameter
depthwise-separable CIFAR-10 network, and carried through the pipeline. On MNIST,
post-training int8 quantization loses one image in 10,000 to fp32
(98.70% vs. 98.69%); the generated C matches the integer
simulator bit for bit on every compared image of both models; the planner's arena equals
the liveness lower bound for both; and on the host, TensorFlow Lite Micro (TFLM) running
the same int8 graph reproduces the generated C's logits exactly on MNIST. RP2040 firmware
cross-compiles and links for both mcugrad and a TFLM baseline, giving flash and static-RAM
figures from the ELF; latency, on-device accuracy and the ESP32-S3 columns are pending a
board. All numbers in this paper are generated from committed measurement files; cells
marked PENDING have not been measured.

**Keywords:**
TinyML, microcontrollers, deep learning compilers, int8 quantization, memory planning

## Introduction
Microcontroller inference is dominated by interpreter-style runtimes such as TensorFlow
Lite Micro (TFLM) [david2021tflm], which parse a flatbuffer at start-up, dispatch
kernels through a registry, and plan tensor memory on the device at initialisation. This is
flexible but costs flash for the interpreter, RAM for the graph metadata, and cycles for
dispatch. Compiler approaches [chen2018tvm,microtvm,lin2020mcunet] move this work
offline, but they sit on top of large training frameworks and converters, making it hard to
reason about, or verify, the whole chain from gradient to generated C.

mcugrad is a research vehicle for the question: how small can the whole pipeline be while
matching the deployed footprint of production runtimes? The core package depends only on
the Python standard library plus a small C kernel library for fp32 training; the emitted
artifact is one C99 file with a single static arena.

Contributions:

  - A minimal tensor library with reverse-mode autograd, verified by finite-difference
        tests in float64 for every operator (Sec. [autograd]).
  - A graph IR with constant folding, BatchNorm folding, fusion of conv/matmul with
        the resulting bias-add and ReLU, layout normalization to NHWC and dead-code
        elimination, each pass verified against eager execution (Sec. [ir]).
  - A static memory planner implementing the size-descending first-fit heuristic used
        by TFLM's greedy planner, plus best-fit and hill-climbing variants, reported
        against a per-model lower bound (Sec. [planner]).
  - Post-training int8 quantization with a bit-exact simulator, so that simulator
        accuracy equals the accuracy of the generated C (verified on the host; on-device
        confirmation pending) (Sec. [quant]).
  - A C99 code generator and a harness for an apples-to-apples comparison with TFLM
        on two boards, with a host cross-check against TFLM on the same int8 graph
        (Sec. [results]); device measurements are pending.

## Related Work
**TensorFlow Lite Micro** [david2021tflm] is the reference interpreter runtime
for MCUs; its `GreedyMemoryPlanner` follows the greedy-by-size strategy analysed by
Pisarchyk and Lee [pisarchyk2020efficient], and it optionally dispatches to CMSIS-NN.
**CMSIS-NN** [lai2018cmsisnn] provides hand-optimised fixed-point (now
TFLite-int8-compatible) kernels for Cortex-M; our kernels are plain C loops so that the same
source builds on Xtensa. **microTVM** [microtvm,chen2018tvm] compiles models ahead
of time through TVM's IR stack. **TinyEngine / MCUNet** [lin2020mcunet,lin2021mcunetv2]
co-design the network and a code-generating runtime, and later extend it to on-device
training [lin2022ondevice]. **MicroNets** [banbury2021micronets] studies
architecture search under MCU constraints. General deep learning
compilers [chen2018tvm] and frameworks [paszke2019pytorch] target servers and
mobile SoCs and are used as upstream producers by most of the above; mcugrad instead owns
training, quantization [jacob2018quantization,krishnamoorthi2018quantizing] and code
generation in one small codebase, trading generality for end-to-end verifiability.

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
(ii) **BatchNorm folding** [ioffe2015batchnorm], which rewrites the preceding
convolution or matmul as w' = w \gamma/\sqrt{\sigma^2+\epsilon} per output channel and
b' = \beta + (b-\mu) \gamma/\sqrt{\sigma^2+\epsilon};
(iii) **fusion** of a single-user conv/matmul-bias-ReLU chain into one
`conv2d_fused` or `matmul_fused` node;
(iv) **layout normalization**, which sets every 4-D activation to NHWC, re-packs OIHW
weight constants to OHWI, and inserts a transpose only at NCHW boundaries (a graph input or
output trained in NCHW, or a flatten/reshape whose element order assumes NCHW); and
(v) **dead-code elimination**, which drops nodes unreachable from the outputs and the
now-unused pre-fold weights and BatchNorm statistics.
A pure-Python reference interpreter re-executes the graph after each pass. The reference for
verification is the framework's own eager fp32 path with the pure-Python kernels rather than
the C kernels: the C kernels accumulate in a different order, so bit-identity is defined
against the Python path, where the raw trace can be checked byte for byte. Trace and
constant folding are bit-identical to eager; BatchNorm folding and fusion change the
rounding order and are checked by tolerance and argmax agreement (Table [ir]).

### Memory Planner
Liveness analysis assigns each intermediate tensor an interval
[\mathit{first_use}, \mathit{last_use}] in topological order. Buffers whose intervals
overlap must not share addresses. We implement (i) **greedy**: size-descending
first-fit, the heuristic of TFLM's greedy planner; (ii) **best-fit**: the same
size-descending order, but each buffer takes the free gap with the least slack instead of
the lowest one; and (iii) **hill-climb**: random swaps of the placement order, accepting
non-worsening peaks, starting from the greedy order and stopping as soon as the lower bound
is met (on both reported models it therefore never moves). The lower bound is the maximum
over time of the sum of live, alignment-rounded sizes. Hill-climb is the strategy the code
generator emits; its output is a static arena and per-tensor offsets baked into the
generated C.

### Int8 Quantization
We use asymmetric per-tensor int8 affine quantization for activations (TFLite's int8
scheme) and symmetric per-channel (or per-tensor, for ablation)
weights [krishnamoorthi2018quantizing,jacob2018quantization]. Scales come from a
calibration set of n training images. Biases are int32 at scale s_x s_{w,c}; ReLU is
folded into the output clamp; requantization uses a fixed-point multiply and rounding shift;
softmax uses a 16-bit exponential lookup table (exercised by tests only, since neither
reported model ends in softmax). The simulator implements exactly the integer arithmetic
emitted in C, so simulator accuracy is the accuracy of the C artifact, verified by host
bit-exact tests (Table [bitexact]).

### Code Generation
The emitter writes one C99 file: quantized weights as `static const` arrays, one
static `int8_t` arena, and a straight-line `model_run()` that calls fused
kernels with compile-time shapes. There is no `malloc`, no VLA, and the int8 path
never links `libm`. The generated file includes only the freestanding headers
`stdint.h` and `stddef.h` and exports a single symbol, `model_run`.
Built with `-ffreestanding -nostdlib` on the host it has no undefined symbols; the
cross-compiled objects reference only `libgcc` integer helpers (64-bit multiply and
shift for the requantization multiplier, and integer division on Cortex-M0+, which lacks it
in hardware) and no libc or libm symbol. It builds warning-free with Apple clang under
`-Wall -Wextra -pedantic -Werror`; the identical file compiles warning-free and links
into RP2040 firmware with `arm-none-eabi-gcc`, and a compile-only build with
`xtensa-esp32s3-elf-gcc` is part of the build (Sec. [setup]). Alongside the
model, the emitter writes a test-set file of quantized inputs and their class labels, so a
board can report its own accuracy without a host in the loop.

## Experimental Setup
**Models.** `mnist_cnn` (9,122 parameters): two
conv3{\times}3-BN-ReLU-maxpool stages (8 and 16 channels) and a linear head, trained in
NCHW. `cifar_mobilenet` (38,602 parameters): a MobileNet-v1-shaped
network [howard2017mobilenets] of six depthwise-separable blocks with global average
pooling, trained in NHWC. Both are trained in mcugrad with identical optimizer settings:
SGD with momentum 0.9, base learning rate 0.05, batch size 64, and a per-step cosine
schedule over the full run. `mnist_cnn` trains on MNIST [lecun1998gradient] for
5 epochs with no weight decay and no augmentation;
`cifar_mobilenet` trains on CIFAR-10 [krizhevsky2009cifar] for
40 epochs with weight decay 5\times10^{-4} and standard
augmentation (random crop from a 4-pixel zero pad and random horizontal flip). Inputs are
normalized per dataset with fixed mean and standard deviation. Every run uses seed 0; the log
header records the seed, git SHA and dataset hash. The checkpoint with the best validation
accuracy is the one traced, quantized and compiled in the rest of the paper. A random-weight
copy, `cifar_mobilenet_randinit`, is kept only to exercise the depthwise and
average-pool kernels; its accuracy is never reported.

**Boards.** Raspberry Pi RP2040 (dual Cortex-M0+, 264 KB SRAM, 2 MB QSPI flash on
the Pico) and Espressif ESP32-S3 (Xtensa LX7, 512 KB SRAM). The Cortex-M0+ has a 32-bit
multiply only, no hardware divide, no multiply-accumulate or SIMD instructions and no DWT
cycle counter, all of which shape the measurement below. The RP2040 firmware sets the
system clock to 125 MHz and the ESP32-S3 project configures 240 MHz, but the firmware
reports the clock it actually runs at (`clock_hz`) on every run rather than
assuming the configured value.

**Toolchains.** RP2040 images are built with CMake and pico-sdk [picosdk] using
the Arm GNU Toolchain (`arm-none-eabi-gcc` with newlib) at the pico-sdk default
`Release` level (`-O3`). The ESP32-S3 project is an ESP-IDF [espidf]
project, but ESP-IDF was not installed on the measurement host, so at the time of writing
no ESP32-S3 image has been linked. What has been done for Xtensa is a compile-only check:
the generated `model.c` is compiled with `xtensa-esp32s3-elf-gcc` under
`-std=c99 -Wall -Wextra -pedantic -Werror -Os -ffreestanding -nostdlib`, as it is
with `arm-none-eabi-gcc`; both compile warning-free, and on both cross targets
`model_run` remains the only exported symbol (Sec. [codegen]).

**Harness.** One portable loop (`firmware/common/bench_main.c`) is linked
with per-board hooks. The model and its test set are compiled into flash as `const`
arrays emitted by the compiler (`testset.c`); the board runs one untimed warm-up
inference to populate the XIP cache, then times `model_run` on each of the n
images, checks the argmax against the stored label, and prints the summary as
`MCUGRAD_RESULT key=value` lines over USB-CDC/UART. `firmware/parse_uart.py`
turns a captured log into one row of `results/device.csv`.

**Measurement.** Latency is the median over the n timed inferences. On the ESP32-S3
cycles come from the Xtensa `ccount` register and microseconds from
`esp_timer`. The Cortex-M0+ has no DWT, so on the RP2040 "cycles" are the 1 MHz
hardware timer multiplied by the clock in MHz and have 125-cycle granularity;
`us_median` is the primary latency figure there. Flash and static RAM are not read
from the running board but from the cross-compiled ELF with `arm-none-eabi-size -A`,
captured verbatim under `results/sizes/` and classified section by section by
`bench/collect_static.py`: flash is `.boot2 + .text + .rodata +
.binary_info` plus the flash image of `.data`; static RAM is `.data + .bss +
.ram_vector_table`. The link-time reservations `.heap` and `.stack_dummy`
are excluded, and any section the classifier has not seen is an error, not a guess, which
is why the ESP-IDF sections cannot be filled in until an image is linked. Because the test
set is embedded, the flash column of Table [memory] includes it; the text below
also reports model-only flash, i.e. flash minus the test-set bytes. Stack usage is a
painted high-water mark: on the RP2040 the whole 4 KiB core-0 stack is filled with a
pattern at the top of `main` and scanned after the run; on the ESP32-S3 the FreeRTOS
pre-fill is read back through `uxTaskGetStackHighWaterMark` on a 16 KiB main task.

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
TFLM project depends on the `esp-tflite-micro` component [esptflitemicro] and,
like the mcugrad ESP32-S3 project, has not been built for lack of ESP-IDF. TFLM's tensor
arena is a compile-time capacity, set generously to four times mcugrad's planner peak plus
16 KiB, because the requirement is only known after `AllocateTensors()`; the
firmware reports the used figure (`arena_used_bytes()`), and a second build with
the arena tightened to it is the one whose static RAM should be compared.

## Results

**Graph IR after each pass vs. eager fp32 (pure-Python reference). Mismatches are output elements whose f32 value differs from eager; argmax agreement is over compared images.**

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

**On-device latency and accuracy, int8 (fusion and planner on).**

| rp2040 | mcugrad | cifar_mobilenet_randinit | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| - | - | - | - | - | - | - | - |
| rp2040 | mcugrad | mnist_cnn | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mcugrad | cifar_mobilenet | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mcugrad | cifar_mobilenet_randinit | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mcugrad | mnist_cnn | int8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |

}

**On-device memory footprint. Flash includes the embedded test set.**

| rp2040 | mcugrad | cifar_mobilenet_randinit | 20 | 29 | PENDING DEVICE | 694 |
| - | - | - | - | - | - | - |
| rp2040 | mcugrad | mnist_cnn | 8 | 23 | PENDING DEVICE | 818 |
| esp32s3 | mcugrad | cifar_mobilenet | 20 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mcugrad | cifar_mobilenet_randinit | 20 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mcugrad | mnist_cnn | 8 | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE |

}

**Post-training int8 quantization accuracy (bit-exact simulator).**

| mnist_cnn | mnist | per_tensor | 512 | 98.70 | 98.71 | -0.01 |
| - | - | - | - | - | - | - |
| cifar_mobilenet | cifar10 | per_channel | 512 | 83.30 | 82.90 | 0.40 |
| cifar_mobilenet | cifar10 | per_tensor | 512 | 83.30 | 83.30 | 0.00 |

}

**Memory planner peak arena vs. lower bound.**

| mnist_cnn | greedy | 7,840 | 7,840 | 0.0 |
| - | - | - | - | - |
| mnist_cnn | hill_climb | 7,840 | 7,840 | 0.0 |
| mnist_cnn | no_planner | 13,328 | 7,840 | 70.0 |
| cifar_mobilenet | best_fit | 20,480 | 20,480 | 0.0 |
| cifar_mobilenet | greedy | 20,480 | 20,480 | 0.0 |
| cifar_mobilenet | hill_climb | 20,480 | 20,480 | 0.0 |
| cifar_mobilenet | no_planner | 66,688 | 20,480 | 225.6 |

}

**Host bit-exactness: generated C vs. int8 simulator.**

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
**Arena peak per planner strategy; dashed line is the lower bound.**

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
Python training loop and are not a claim about training throughput. Each accuracy is from a
single seed, so differences of a few test images between configurations elsewhere in the
paper are not significant. The CIFAR-10 accuracy is below what the same architecture reaches
with longer schedules in larger frameworks; the model serves as a realistic
depthwise-separable workload for the compiler and the boards rather than as an accuracy
result.

### Graph IR and pass verification
Table [ir] follows the three traced graphs through the pass pipeline of
Sec. [ir]: the trained `mnist_cnn` on the first 1,000 MNIST test
images, the trained `cifar_mobilenet` on the first 100 CIFAR-10 test
images, and `cifar_mobilenet_randinit` on random NHWC inputs, kept because its
weight distribution exercises BatchNorm folding differently from the trained checkpoint. The
reference is the eager fp32 forward pass with the pure-Python kernels, so the comparison is
between two executions of the same floating-point program and not a tolerance test.

**The raw trace is bit-identical to eager.** On every image of all three models the
traced graph reproduces the eager logits with zero differing elements. Constant folding
leaves the graphs unchanged here because the tracer already evaluates constant-only shape
and elementwise ops at trace time.

**BatchNorm folding is the only pass that perturbs bits.** Folding replaces
\mathrm{BN}(\mathrm{conv}(x,w)) by \mathrm{conv}(x, w \gamma/\sqrt{\sigma^2+\epsilon})
plus a bias, which re-associates the per-channel scale from the output into the weights; in
fp32 this changes rounding in the accumulation and moves a large fraction of the logits in
their last bits (7,544 of the 1,000\times10 `mnist_cnn`
logits, 896 of the 100\times10 trained
`cifar_mobilenet` logits). The maximum relative error of the fully optimized graph is
7.2	imes10^{-4 for `mnist_cnn` and 1.4	imes10^{-4 for the
trained `cifar_mobilenet`; the largest relative errors occur on logits near zero.

**Fusion changes accumulation order on the trained nets but not on the random-init
net.** Fusing conv-bias-ReLU into one kernel changes where the bias is added relative to the
accumulation. On the random-init `cifar_mobilenet` the mismatch count is unchanged by
fusion (812 after `fold_bn` and
812 after `fuse`), whereas on the trained checkpoint
it moves from 896 to 909, and on
`mnist_cnn` from 7,544 to 7,310: the bias
magnitudes reached by training make the fused accumulation order observable in the last bit.
Layout normalization and dead-code elimination leave the mismatch counts and errors exactly
unchanged, as expected for passes that only permute element order or delete unreachable nodes.

**Graph size.** Node count falls from 11 to 8\
for `mnist_cnn`, two of the remaining nodes being the NCHW\leftrightarrowNHWC
transposes at the graph boundary because that model was trained in NCHW, and from
43 to 16 for `cifar_mobilenet`
(one fused conv per depthwise or pointwise convolution, average pool, flatten, fused matmul;
no transposes, since it was trained in NHWC). Constants rise at `fold_bn`, which adds
the folded weights and biases alongside the originals, and fall at `dce`, which
removes the originals and the BatchNorm statistics: 13 to
6 and 68 to 28.

**Argmax agreement is total.** At every stage of every model the predicted class of the
optimized graph agrees with eager on every compared image. This is a single-seed, single-run
measurement, and the `cifar_mobilenet` slice of 100 images is a
kernel-coverage check rather than an accuracy estimate.

### Quantization accuracy
Table [quant] evaluates the int8 models through the bit-exact simulator with scales
calibrated on the first 512 training images. On the full 10,000-image MNIST
test set, per-channel weights give 98.69% against 98.70% in fp32;
per-tensor weights give 98.71%. Both differ from fp32 by a single test
image, in opposite directions, so on this model the granularity ablation is inside
single-seed noise. On `cifar_mobilenet` per-channel weights give
82.90% against 83.30% in fp32 and
per-tensor weights 83.30%, so on this checkpoint per-tensor
weights lose nothing and per-channel weights lose a few images; the expectation that
per-channel scales would matter for the depthwise convolutions is not borne out at this
size, and the difference is again within single-seed noise. Fig. [quant] attributes
the drop per layer by rounding only that layer's weights through int8 while keeping
activations and every other layer in fp32: on `mnist_cnn` the linear head is the
largest contributor (0.05 pp per-channel) and the two
convolutions are at or below 0.01 pp.

### Memory planning
Table [planner] and Fig. [planner] report the arena peak of each strategy on
the real traced-and-optimized graphs. All three strategies reach the liveness lower bound
on both models (7,840 B for `mnist_cnn`, 20,480 B for
`cifar_mobilenet`; hill-climb, the strategy the code generator emits, coincides with
the others), so there is nothing for best-fit or hill-climbing to improve here: these
straight-line graphs have few simultaneously live tensors and the bound is attained by any
sane placement. With the planner off (one buffer per tensor) the arena grows to
13,328 B and 66,688 B, i.e. the planner saves
41.2% and 69.3% (Table [planner],
Sec. [ablations]). The planner section therefore serves as a correctness check of
the pipeline rather than as an optimization result; the ablation that matters on a
microcontroller is planner on vs. off.

### Host bit-exactness
Table [bitexact] compares the generated C, built on the host, with the Python int8
simulator on the emitted test set: 0 mismatches in
1,000 images for the trained `mnist_cnn`,
0 in 1,000 for the trained
`cifar_mobilenet`, and 0 in
200 for the random-weight copy. A mismatch is any image whose
int8 logits differ in any position, not merely a changed argmax. Because the simulator is
what Table [quant] was measured with, the accuracy in Table [quant] is the
accuracy of the C artifact on the host; the device rows will confirm that the cross-compiled
build agrees.

### On-device footprint and latency
Tables [latency] and [memory] are filled from `results/device.csv`
and `results/device_tflm_pending.csv`. No board was attached to the measurement
host while this paper was written, so the state of each cell is as follows.

**Measured now, from cross-compiled ELFs.** For the RP2040, both mcugrad images link
and produce a `.uf2`. The trained `mnist_cnn` image occupies
818 KB of flash and 23 KB of static RAM; the random-weight
`cifar_mobilenet_randinit` image, 694 KB and
29 KB. Both flash figures are dominated by the embedded
test set (767 KB and 600 KB
respectively), which is identical across runtimes; net of it, the model-only flash is
51 KB and 94 KB. The planner
arena (7,840 B and 20,480 B) lives inside `.bss`. The TFLM
`mnist_cnn` image also links for the RP2040, at 938 KB flash
(172 KB model-only) and 65 KB static RAM
with the shipped, over-provisioned arena capacity. The flash difference is almost entirely
code: `.text` is 36 KB for the straight-line generated C against
136 KB for the interpreter plus six kernels. The static-RAM difference is
mostly the arena capacity; rebuilt with the arena tightened to the host-measured
10,368 B, TFLM's static RAM falls to
28 KB. That tightened build is not yet a result, because
TFLM's used arena on a 32-bit target may differ from the host figure and must be confirmed
from the board's own `arena_bytes` line.

**Measured now, on the host.** The TFLM host build runs the same emitted test sets. On
`mnist_cnn` it agrees with mcugrad's generated C on every output logit of every
image, so the two runtimes are bit-identical, not merely argmax-identical, through
transpose, pad, conv-ReLU, max-pool, reshape and fully-connected. On the trained
`cifar_mobilenet` the argmax agrees on every image and both runtimes score
82.90%, but a handful of logit elements, in a few images, differ in
the least significant bit (counts in `results/MILESTONE_8.md`). A per-node
comparison against TFLM intermediates (`results/notes/tflm_mismatch.md`) attributes
the difference not to any kernel but to the per-channel requantization multiplier: mcugrad
derives it from its float64 calibration scales, whereas TFLM re-derives it at
`Prepare()` time from the float32 scales stored in the flatbuffer, and the two differ
in the last bits of the fixed-point multiplier. On this reading the MNIST bit-identity is a
property of that model's multipliers never landing on a rounding boundary rather than a
guarantee, and the fix is to round scales to float32 before deriving multipliers; it does not
affect any reported accuracy. TFLM's used arena on the host is 10,368 B for
`mnist_cnn` and 46,800 B for `cifar_mobilenet`,
against 7,840 B and 20,480 B for mcugrad; this is not a
like-for-like planner comparison, since TFLM's arena also holds per-tensor metadata and
keeps `PAD` outputs as separate buffers. Host wall-clock latencies were recorded but
are not reported: a laptop timing says nothing about an MCU, and the TFLM library was built
at its Makefile's own optimization level.

**PENDING DEVICE.** Every latency, cycle-count, on-device accuracy, stack high-water
and `clock_hz` cell on both boards, for both runtimes. Two further groups of cells
are pending for reasons other than the missing board. (i) All ESP32-S3 flash and static-RAM
cells: they come from a linked image, which needs ESP-IDF. (ii) The trained
`cifar_mobilenet` on the RP2040, for both runtimes: with the emitted CIFAR-10 test
set the `const` array alone exceeds the Pico's 2 MB flash and the link fails with a
`.rodata` overflow. This is a property of the emitted test set, not of either
runtime; the fix is to emit a smaller set for both builds, which had not been done at the
time of writing. The exact flash-and-capture procedure for each board is in
`results/MILESTONE_7.md` and `results/MILESTONE_8.md`;
`bench/collect_static.py` and `bench/collect_tflm_static.py` merge a
captured log into the CSVs without hand editing.

## Ablations

**Effect of fusion and memory planning (mcugrad only).**

| rp2040 | cifar_mobilenet_randinit | on | on | PENDING DEVICE | 20 | 694 |
| - | - | - | - | - | - | - |
| rp2040 | mnist_cnn | on | on | PENDING DEVICE | 8 | 818 |
| esp32s3 | cifar_mobilenet | on | on | PENDING DEVICE | 20 | PENDING DEVICE |
| esp32s3 | cifar_mobilenet_randinit | on | on | PENDING DEVICE | 20 | PENDING DEVICE |
| esp32s3 | mnist_cnn | on | on | PENDING DEVICE | 8 | PENDING DEVICE |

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
quantized or emitted today: its arena is planned from the same buffer rule as the fused
graph, there is no fusion-off binary, and there will be no fusion-off latency row. The
planner-off latency rows need a build with the `no_planner` strategy and a board.
The quantization-granularity ablation (per-channel vs. per-tensor) is in
Table [quant].

## Limitations
mcugrad targets small CNNs with static shapes; there is no support for dynamic control
flow, recurrent models or attention. Kernels are portable scalar C; the RP2040 TFLM
baseline uses CMSIS-NN kernels and the host baseline TFLM's reference kernels, and neither
comparison covers ESP-NN. Training is host-side only. Two trained models on two datasets
are covered for tracing, planning, quantization and host bit-exactness; all on-device rows
are PENDING, the ESP32-S3 has not been linked, and every accuracy is from a single seed, so
differences of a few test images are not significant. The host cross-check against TFLM
exposed a last-bit disagreement in the requantization multipliers of `cifar_mobilenet`
that has been diagnosed but not yet fixed.

## Conclusion
A complete train-to-C99 pipeline for MCU inference fits in a stdlib-only Python package
with a small C kernel library, and every stage from gradients to on-device integer
arithmetic is testable in isolation. On MNIST the int8 artifact loses one test image in
10,000 to fp32; on both trained models it runs in an arena equal to the liveness
lower bound, is bit-identical between simulator and generated C, and, on MNIST, between
generated C and TFLM. The RP2040 images link and their flash and static RAM are known;
device latency and footprint relative to TFLM remain to be measured with the harness
described here.
