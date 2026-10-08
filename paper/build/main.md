\bstctlcite{IEEEexample:BSTcontrol}  

# mcugrad: A Verifiable Train-to-C99 Pipeline for Int8 CNNs on Microcontrollers, and the Scale-Precision Rule for Cross-Runtime Bit-Exactness

## Abstract
Microcontroller int8 inference usually chains a training framework, a converter and a
runtime with independent numerics. mcugrad covers the whole path, from autograd to one
static-arena C99 file, in a single dependency-free codebase, and checks every stage against
the previous one. Its differential test against TensorFlow Lite Micro (TFLM) exposed a
portability hazard. We show that deriving requantization
multipliers from float64 instead of float32 scales changes 99.1% of
multipliers across the trained models studied. On a CIFAR-10 MobileNet it changes the int8
logits of 32 of 10,000\
test images and the predicted class of 2. With scales rounded
to float32 first, the generated C agrees with TFLM's reference kernels on every logit of the
1,000 MNIST and 400 CIFAR-10 test images compiled into the
firmware; residual addition and the ResNet-8 model are not yet covered by that check. On the
RP2040 the generated MNIST model needs 14 KB of model and
runtime flash (from the linker map) against 93 KB for TFLM
and 18 KB for the onnx2c code generator, and
23 KB of static RAM against 28 KB for TFLM
with a right-sized arena and 95 KB for onnx2c's float build. Under
ARMv6-M emulation it retires 3.64-3.05\times fewer
instructions per inference than TFLM with reference kernels (instruction counts, not latency),
with logits bit-identical to the host build.

**Keywords:**
TinyML, microcontrollers, deep learning compilers, int8 quantization, bit-exactness

## Introduction
Microcontroller inference is dominated by interpreter runtimes such as TensorFlow Lite Micro
(TFLM) [david2021tflm]. The MCUNet authors attribute up to 65% of peak memory and 22%
of latency to the TFLM interpreter [lin2020mcunet]. Edge Impulse's EON compiler reports a
25-55% SRAM and about 35% flash reduction against it [hymel2022edgeimpulse], MLonMCU
measures 15-30 kB of ROM saved by tflmc at unchanged latency [vankempen2023mlonmcu,tflmc],
and MicroFlow reports a smaller footprint on the same models [carnelos2024microflow].
Per-model code generation with a static memory plan is therefore established:
uTensor [utensor], TinyEngine [lin2020mcunet], DORY [burrello2021dory], EON,
onnx2c [kraiskil_onnx2c], Deeploy [scherer2024deeploy], MicroFlow and microTVM's
ahead-of-time executor [liu2022microtvmaot] all do it. Each consumes a model from an
external framework and converter, so the chain from gradient to C spans several codebases.
The Flashlight authors argue that such complexity keeps framework internals out of reach of
systems researchers [kahn2022flashlight]; micrograd, tinygrad and llm.c make the same
argument as code [karpathy2020micrograd,tinygrad,karpathy2024llmc].

mcugrad puts the whole chain, training included, in one stdlib-only Python package with a
small C kernel library, so that each stage can be tested against the one before it. None of
its components is new. What the single codebase buys is a differential oracle for every
stage, and one of those oracles produced the paper's main result. Two runtimes that execute
the same int8 graph with the same kernels need not agree. The requantization multipliers
they bake in depend on the floating-point precision of the scales they start from, and the
TFLite format fixes that precision at float32 [tflitequantspec]. The TFLite
specification disclaims cross-implementation bit-exactness, and a TensorFlow issue shows the
symptom without naming the cause [tf104605]. A CMSIS-NN kernel-test generator recently hit
and fixed the same multiplier mismatch [heliacoretester215]. We do not claim the rule as
new; we characterize systematically how often it changes multipliers, activations, logits and
classes, and show its end-to-end effect in a compiler that adopts it.

Contributions:

  - A measurement, over every checkpoint we trained and over untrained controls, of how
        often float64-derived multipliers differ from the float32-derived ones TFLM computes,
        how often that changes an int8 activation, a logit or a predicted class, and the rule
        that removes it (Sec. [scale]).
  - mcugrad, a train-to-C99 pipeline whose stages are each verified against the
        previous one: finite-difference gradients, IR passes against eager execution, a
        bit-exact int8 simulator against the generated C, and the generated C against TFLM
        (Sec. [method]).
  - Footprint of the generated C against an interpreter (TFLM, with vendor and with
        reference kernels) and another code generator (onnx2c) on the RP2040 and ESP32-S3,
        with fusion and planner ablations from emitted binaries (Sec. [footprint]).

## Related Work
**Runtimes and generators.** TFLM [david2021tflm] is the reference MCU
interpreter, with a size-descending first-fit planner and optional vendor kernels: CMSIS-NN
on Cortex-M [lai2018cmsisnn] and ESP-NN on Espressif parts [espnn].
NNoM [nnom] and TinyMaix [tinymaix] are lighter interpreters. Model-to-source
generation predates TFLM (uTensor, 2017 [utensor]).
TinyEngine [lin2020mcunet,lin2023tinymlprogress] plans at compile time and lowers peak
memory by changing operator semantics (in-place depthwise, patch-based
inference [lin2021mcunetv2]), later extended to on-device training [lin2022ondevice].
On PULP, DORY [burrello2021dory] tiles over PULP-NN [garofalo2020pulpnn],
Deeploy [scherer2024deeploy] emits a fully static layout, and
CMix-NN [capotondi2020cmixnn] adds mixed precision. EON [hymel2022edgeimpulse],
onnx2c [kraiskil_onnx2c], MicroFlow [carnelos2024microflow] and microTVM's AOT
executor [liu2022microtvmaot,microtvm,chen2018tvm] generate code from TFLite or ONNX
models; Glow [rotem2018glow] and TinyIREE [liu2022tinyiree] reach bare metal from
general compilers. mcugrad's artifact has the same shape (straight-line C, static arena, no
allocator), but it also owns the model instead of importing one from
PyTorch [paszke2019pytorch] or TFLite.

**Memory planning.** Arena placement is offline dynamic storage allocation. The peak
total live size is the LOAD bound [buchsbaum2003opt]; size-descending best-fit reaches it
on five of six mobile CNNs [pisarchyk2020efficient], and first-fit on interval graphs has
a bounded [kierstead1988firstfit] but at least five-fold [kierstead2016firstfit]
ratio. Other work reorders the schedule [ahn2020ordering,liberis2019reordering] or solves
placement exactly [steiner2023model,maas2023telamalloc,moffitt2023minimalloc]; TVM's USMP
ships a hill-climb over placement order [tvmusmp].

**Quantization and its portability.** The int8 scheme is TFLite's [tflitequantspec]:
asymmetric per-tensor activations, symmetric per-channel weights, int32 biases and a
fixed-point requantization multiplier [jacob2018quantization,gemmlowp].
Krishnamoorthi motivates per-channel weights [krishnamoorthi2018quantizing]; Nagel et
al. and Gholami et al. survey the field [nagel2021whitepaper,gholami2021survey].
Per-tensor weights collapse ImageNet MobileNets through BatchNorm-spread depthwise
ranges [krishnamoorthi2018quantizing,sheng2018quantfriendly]; the remedies are
equalisation and bias correction [nagel2019dfq], clipping
calibration [migacz2017tensorrt,wu2020integer,banner2019post] and
AdaRound [nagel2020adaround]. On portability, Shin finds that int8 outputs agree exactly
only between targets sharing an integer kernel [shin2026int8portable], and Chen shows on
GPU kernels that the scale representation decides cross-implementation
bit-exactness [chen2026deterministic], localizing INT8 GPU kernel divergence to scale
application and output rounding [chen2026integeralibi]. Closest to our finding, the
AmbiqAI helia-core-tester project traced single-LSB output differences in its CMSIS-NN kernel tests
to per-channel multipliers derived from float32 rather than double scales, and fixed it by
computing in float64 against TFLite's `QuantizeMultiplier` [heliacoretester215].
That report states the mechanism for a test generator; we measure its incidence and effect
across trained and untrained models and the deployed artifact.

**Benchmarking and testing.** MLPerf Tiny [banbury2021mlperftiny,mlperftinyrules]
fixes workloads and a latency protocol; MLonMCU [vankempen2023mlonmcu] and
EdgeMark [hasanpour2025edgemark] automate cross-toolchain comparison;
MicroNets [banbury2021micronets] reports model flash separately from binary size.
Differential compiler testing treats a numerical mismatch between two implementations of one
graph as a bug [liu2023nnsmith,liu2022tzer,lin2023deepdiffer].

## mcugrad
**Tensors and autograd.** Tensors are flat `array('f')` buffers with explicit
shape, strides and, for 4-D tensors, layout (`NCHW`/`NHWC`). Every operator
defines `forward` and `backward` in one file and passes a float64
finite-difference test (\text{rtol}=10^{-3}, \text{atol}=10^{-4}) on the pure-Python path.
Training runs fp32 C kernels, tested against that path, through ctypes.

**Graph IR.** A trained module is traced into a static single-assignment graph. Five passes
run in order: constant folding; BatchNorm folding into the preceding conv or matmul
(w' = w\gamma/\sqrt{\sigma^2+\epsilon},
b' = \beta + (b-\mu)\gamma/\sqrt{\sigma^2+\epsilon} [ioffe2015batchnorm,
jacob2018quantization,krishnamoorthi2018quantizing]); fusion of conv/matmul-bias-ReLU chains;
layout normalization to NHWC with transposes only at NCHW boundaries; and dead-code
elimination. A reference interpreter re-runs the graph after each pass against eager fp32. On
both trained models the trace is bit-identical to eager, and after all passes every image
keeps its eager argmax; BatchNorm folding and fusion change only last bits, as reassociation
must (maximum relative logit error 7.2	imes10^{-4 and 1.4	imes10^{-4).

**Memory planner.** Liveness gives each intermediate tensor a
[\mathit{first_use}, \mathit{last_use}] interval [pisarchyk2020efficient]. The emitted
plan is TFLM's size-descending first-fit, refined by a USMP-style hill-climb [tvmusmp]
that stops at the LOAD bound [buchsbaum2003opt]. It reaches the bound on every graph in
this paper, including a residual one, so the ablation that matters is planner on versus off
(Sec. [footprint]).

**Int8 quantization.** Activations are asymmetric per-tensor int8, weights symmetric
per-channel (per-tensor for ablation), biases int32 at scale s_x s_{w,c}, following
TFLite [tflitequantspec,jacob2018quantization,krishnamoorthi2018quantizing]. Ranges are
the global min/max over n{=}512 training images [krishnamoorthi2018quantizing].
Each output channel c is requantized by
M_c = s_x s_{w,c}/s_y, encoded as a Q31 multiplier and shift [jacob2018quantization]
and applied with gemmlowp's saturating rounding doubling high multiply and rounding right
shift [gemmlowp]. Every scale is rounded to float32 before M_c is derived
(Sec. [scale]). A bit-exact simulator implements exactly the integer arithmetic
emitted in C, so simulator accuracy is the accuracy of the C artifact.

**Code generation.** The emitter writes one C99 file: quantized weights as
`static const` arrays, one static `int8_t` arena at the planner's offsets, and a
straight-line `model_run()` calling fused kernels with compile-time shapes. It includes
only `stdint.h` and `stddef.h`, has no `malloc` or VLA, never links
`libm`, and exports one symbol. Compiled with `-std=c99 -Wall -Wextra -pedantic
-Werror -ffreestanding -nostdlib` by Apple clang, `arm-none-eabi-gcc` and
`xtensa-esp32s3-elf-gcc`, it builds warning-free and references only `libgcc`
integer helpers (64-bit multiply and shift; division on the Cortex-M0+).

## Experimental Setup
**Models.** `mnist_cnn` (9,122 parameters) has two
conv3{\times}3-BN-ReLU-maxpool stages and a linear head. `cifar_mobilenet`
(38,602) is a MobileNet-v1-shaped [howard2017mobilenets] network of six
depthwise-separable blocks. `resnet8` (78,042) has the topology of
MLPerf Tiny's image-classification reference [banbury2021mlperftiny]: a 16-channel stem
and three residual stages of 16, 32 and 64 channels with 1\times1 projections, with BatchNorm
in place of convolution biases. All three train in mcugrad with SGD (momentum 0.9,
learning rate 0.05, batch 64, per-step cosine schedule). MNIST [lecun1998gradient] uses
no weight decay or augmentation; CIFAR-10 [krizhevsky2009cifar] uses weight decay
5\times10^{-4}, random crop from a 4-pixel pad and horizontal flip, for 40 epochs. Seed 0
checkpoints are deployed; other seeds measure spread. Logs record seed, git SHA and dataset
hash.

**Boards and toolchains.** RP2040 (Cortex-M0+, 264 KB SRAM, 2 MB flash on the Pico;
no hardware divide, SIMD or DWT counter) built with pico-sdk [picosdk] and
`arm-none-eabi-gcc` at `-O3`; ESP32-S3 (Xtensa LX7, 512 KB SRAM) built with
ESP-IDF [espidf] v5.5.5. Flash and static RAM come from each toolchain's `size -A`
of the linked ELF, captured under `results/sizes/`. The GNU `ld` map of each link
attributes every flash byte to the **model** (weights, requantization tables), the
**runtime** (kernels, interpreter), the **platform** (SDK, C library, harness) or the
embedded **test set**, which is identical across runtimes [banbury2021micronets]; the
groups sum to the ELF total to the byte. Runtimes are compared on model plus runtime. The firmware harness (`firmware/common/
bench_main.c`) times `model_run` under MLPerf Tiny's median-of-runs
protocol [banbury2021mlperftiny,mlperftinyrules,hoefler2015scientific] and checks
on-device accuracy against labels compiled into flash. No board was available, so every latency
and on-device accuracy cell is pending. Sec. [footprint] reports what the ELFs and the
host determine, and Sec. [emu] what QEMU determines.

**Baselines.** The same int8 graph (identical weights, scales and zero points) is
written by a hand-encoded TFLite flatbuffer exporter, with no TensorFlow dependency and with its
structure verified by reflection. TFLM [tflitemicro] links the same board hooks and test
set; the two firmware images differ only in the inference call. It is built three ways:
reference kernels on the host, CMSIS-NN kernels on the RP2040
(`pico-tflmicro` [picotflmicro]) and ESP-NN kernels on the
ESP32-S3 [esptflitemicro,espnn], and, so that a later latency comparison can separate
interpreter overhead from kernel quality, reference kernels on both boards. The TFLM arena is a
compile-time capacity; we report it as shipped and, for `mnist_cnn`, tightened to the
host-measured requirement. onnx2c [kraiskil_onnx2c], a code generator rather than an interpreter, is the second
baseline; it links the same hooks and test set (Sec. [footprint]).

## Results

### Scale precision and cross-runtime bit-exactness

**float64- vs. float32-derived requantization multipliers, same int8 weights, biases and zero points. Mult. diff: multipliers that differ. Img. diff: test images with any differing int8 logit. Max: largest logit difference (LSB). Flips: images whose predicted class changes. \Deltaacc: f64 minus f32 accuracy (pp). Full 10,000-image test sets; the untrained controls are summarized in the text.**

\fittable{
| mnist-sgd-s0-nofuse | off | 84 / 92 | 3 / 10,000 | 3 | 1 | 0 | +0.00 |
| - | - | - | - | - | - | - | - |
| cifar10-sgd-s0 | on | 803 / 810 | 32 / 10,000 | 52 | 1 | 2 | +0.00 |
| cifar10-sgd-s0-nofuse | off | 2,403 / 2,420 | 133 / 10,000 | 352 | 2 | 1 | +0.01 |
| mnist-sgd-s1 | on | 34 / 34 | 3 / 10,000 | 5 | 1 | 0 | +0.00 |
| mnist-sgd-s1-nofuse | off | 92 / 92 | 0 / 10,000 | 0 | 0 | 0 | +0.00 |
| mnist-sgd-s2 | on | 34 / 34 | 1 / 10,000 | 1 | 1 | 0 | +0.00 |
| mnist-sgd-s2-nofuse | off | 90 / 92 | 1 / 10,000 | 1 | 1 | 0 | +0.00 |

}

The first host differential test between the generated C and TFLM, both running the
`cifar_mobilenet` int8 graph, agreed on every argmax but not on every logit. Dumping
every intermediate tensor from both (`results/notes/tflm_mismatch.md`) located the
divergence in the requantization multipliers, not in any kernel. mcugrad had derived M_c from
its float64 calibration scales, whereas TFLM re-derives it at `Prepare()` time from the
float32 scales stored in the flatbuffer. Any converter or runtime that keeps float64 scales
(a Python quantizer, an ONNX float64 initializer) builds the same kind of program.

To measure how much this matters, `bench/bench_scale_rounding.py` quantizes each
checkpoint twice from the same calibration ranges, once with float64 scales and once with
every scale rounded to float32, which is bit-identical to TFLM on the host. It diffs the two
int8 graphs and runs both through the bit-exact simulator on the full test set.
We ran it on 26 graphs: four trained checkpoints (`mnist_cnn` seeds 0-2,
`cifar_mobilenet` seed 0), each fused and unfused (8 graphs,
Table [scale]), and 18 untrained controls (three seeds each of
`mnist_cnn`, `cifar_mobilenet` and `resnet8`, fused and unfused).
Across all of them the two variants differ in 0 biases,
0 zero points and 2 int8 weights (one weight of one
untrained checkpoint, counted in its fused and unfused graph). What differs is the multipliers:
3,574 of 3,608 (99.1%) in the
trained graphs, each by at most 1.3	imes10^{-7 relative. A changed multiplier alters an
output only when the product lands within that distance of a rounding boundary. That is rare
per activation but common per image.

On the trained `cifar_mobilenet`, the int8 logits of
32 of 10,000 test
images differ (52 logits, each by one LSB), and
2 images change predicted class. Accuracy is unchanged
because the flips cancel. Unfused, the same checkpoint has three times as many
requantization steps, and 133 images differ, by up
to 2 LSB. On the deployed `mnist_cnn`
all 34 multipliers differ, yet no logit of any of
10,000 images does. Seeds 1 and 2 of the same recipe differ on
3 and 1 images, so the
deployed model's earlier agreement with TFLM was luck, not construction. In total,
6 of the 8 trained graphs and
13 of the 18 controls produce at least one
differing logit, and 4 images change class.

Two conclusions follow. First, argmax agreement, the usual acceptance test for a port, hides
the divergence: most divergent images keep their class. Second, the fix is a rule, not a
kernel change. A runtime or converter that must agree bit-for-bit with a `.tflite`
consumer has to round every scale to float32 before deriving any multiplier. After mcugrad
adopted the rule, the host TFLM build (reference kernels) agrees with the generated C on every
logit of the 1,000 MNIST and 400 CIFAR-10 images compiled
into the firmware (98.20% and 83.25% accuracy), through
pad, conv-ReLU, depthwise and pointwise conv, pooling, reshape and fully-connected. The
residual `add` has no TFLM check yet, and the trained ResNet-8 has not been quantized. Re-running every bench after the fix changed emitted constants and no reported
accuracy. The result covers one requantization scheme (TFLite's double-rounding path) and
the models in Table [scale]. Implementations that use single rounding or float
requantization diverge for other reasons that this rule does not address.

### Training and seed variance
`mnist_cnn` reaches 98.70% after 5\
epochs. The deployed five-epoch recipe is not seed-robust: across 3 seeds the
best accuracy is 98.21 \pm 2.26% (95% t-interval;
std 0.91 pp), because seed 1 has not converged in five epochs. With ten
epochs, 5 seeds give 98.64 \pm 
0.45% (95% t-interval; std 0.36 pp; worst seed
98.01%), so the short schedule, not seed 1 itself, caused most of the spread. The deployed seed-0
`cifar_mobilenet` reaches 83.34% after
40 epochs, and 3 seeds give
83.88 \pm 1.33% (95% t-interval; std
0.54 pp; the deployed seed is the lowest of the three, so the int8 results
below are not a favourable draw). The seed-0 `resnet8` reaches
86.11% in fp32 (best of 40\
epochs at epoch 38, 101.7 h),
above the 85% top-1 quality target that the MLPerf Tiny rules set for this task's closed
division (a literature figure [banbury2021mlperftiny,mlperftinyrules], not our
measurement). Being retrained in mcugrad, with BatchNorm in place of convolution biases, and
selected on the test split from a single seed, it is not a closed-division model; we make no
MLPerf Tiny quality claim and do not report its int8 accuracy.\footnote{Host reboots interrupted CIFAR-10 seeds 1
and 2 once, after epoch 29, and `resnet8` twice, after epochs 13 and 32. Each interrupted run
resumed from its best-validation checkpoint: epoch 29 for the seeds, and epochs 10 and 32 for
`resnet8`. Its logged epochs 11-13 were discarded and re-run. The learning-rate schedule and
data order were replayed exactly, and SGD momentum was reset to zero at each resume. Every resume
is recorded in the run logs.} Every run keeps the checkpoint with the best accuracy on the test split, which also serves
as the validation set; on every completed run, best and final-epoch accuracy differ by at most
0.11 pp, so this selection does not inflate the reported numbers. The trainer is a Python autograd loop
over C kernels on one core: the CIFAR-10 run took 42.3 h. That
is adequate for a verification vehicle and inadequate as a training framework, and we make no
claim for it as one.

### Quantization accuracy

**Post-training int8 accuracy (bit-exact simulator) on the full 10,000-image test sets, seed 0, and host mismatches between the generated C and the simulator.**

\fittable{
| mnist_cnn | per_tensor | 512 | 98.70 | 98.71 | -0.01 | 0 / 1,000 |
| - | - | - | - | - | - | - |
| cifar_mobilenet | per_channel | 512 | 83.34 | 83.08 | 0.26 | 0 / 1,000 |
| cifar_mobilenet | per_tensor | 512 | 83.34 | 83.21 | 0.13 | 0 / 1,000 |

}

Table [quant] gives int8 accuracy through the simulator. On MNIST, per-channel and
per-tensor weights are within 0.22 pp of fp32, the 95% binomial
half-width at n{=}10{,}000. On `cifar_mobilenet` both are within
0.73 pp. Neither difference is resolvable at this test-set
size [jordan2024variance], and both are smaller than the seed spread
above [bouthillier2021variance,picard2021seed]. We therefore claim only that the
int8 artifacts lose no accuracy that one seed and one test set can detect. We do not claim
that per-tensor weights are free: 16-128-channel CIFAR models cannot reproduce the ImageNet
MobileNet collapse [krishnamoorthi2018quantizing,sheng2018quantfriendly]. The generated C
matches the simulator on every emitted image of every model, fused and unfused
(0 mismatches in 1,000 MNIST images,
0 in 1,000 CIFAR-10 images), so the table's
accuracy is the C artifact's accuracy on the host.

**Random-model fuzzing.** To test the compiler beyond the shipped models,
a seeded generator builds random valid CNNs from the supported operators (convolutions with
mixed kernel shapes, strides, padding and groups; BatchNorm; pooling; residual blocks; pads;
layout-switching transposes and reshapes; linear heads), with fusion on or off and per-channel
or per-tensor weights, and takes each through the shipped pipeline to C built with
`-Werror` (`results/notes/fuzz_codegen.md`). All 1,000 models compiled
cleanly, and 0 of 201,104 output bytes over 8,000 inputs differed from
the simulator. The campaign found no kernel or planner bug, but it found and we fixed bugs
upstream of them: a bias axis inferred from tensor sizes during tracing, a layout pass that
transposed user transposes and reshapes a second time, unused helpers that broke clang
`-Werror` builds, and quantization that replaced non-zero pad values with the zero
point. Weights and data are random, so this tests the compiler, not accuracy.

### Footprint

**Flash excluding the embedded test set (so still including SDK, C library and harness), static RAM (.data + .bss, including the arena) and planned arena, in KB, from the linked ELFs. TFLM's arena is the shipped capacity.**

\fittable{
| rp2040 | mcugrad | mnist_cnn | 52 | 23 | 8 |
| - | - | - | - | - | - |
| esp32s3 | mcugrad | cifar_mobilenet | 238 | 37 | 20 |
| esp32s3 | mcugrad | mnist_cnn | 200 | 29 | 8 |
| rp2040 | tflm | cifar_mobilenet | 222 | 110 | n/a |
| rp2040 | tflm | mnist_cnn | 172 | 65 | n/a |
| esp32s3 | tflm | cifar_mobilenet | 359 | 113 | n/a |
| esp32s3 | tflm | mnist_cnn | 287 | 68 | n/a |
| rp2040 | tflm_ref | cifar_mobilenet | 187 | 110 | n/a |
| rp2040 | tflm_ref | mnist_cnn | 149 | 65 | n/a |
| esp32s3 | tflm_ref | cifar_mobilenet | 325 | 113 | n/a |
| esp32s3 | tflm_ref | mnist_cnn | 272 | 68 | n/a |
| rp2040 | onnx2c | cifar_mobilenet | 103 | 203 | 192 |
| rp2040 | onnx2c | mnist_cnn | 56 | 95 | 80 |
| esp32s3 | onnx2c | cifar_mobilenet | 242 | 209 | 192 |
| esp32s3 | onnx2c | mnist_cnn | 200 | 101 | 80 |

}

**Flash by linker-map attribution (KB): model constants, runtime code (kernels, interpreter), platform (SDK, C library, harness) and test set; M+R is model plus runtime. Groups sum to the ELF total.**

\fittable{
| esp32s3 | onnx2c | cifar_mobilenet | 46 | 8 | 189 | 1,200 | 53 |
| - | - | - | - | - | - | - | - |
| esp32s3 | tflm | cifar_mobilenet | 66 | 89 | 204 | 1,200 | 156 |
| esp32s3 | tflm_ref | cifar_mobilenet | 66 | 56 | 203 | 1,200 | 122 |
| esp32s3 | mcugrad | cifar_mobilenet_nofuse | 64 | 5 | 189 | 1,200 | 70 |
| esp32s3 | mcugrad | mnist_cnn | 9 | 2 | 189 | 767 | 11 |
| esp32s3 | onnx2c | mnist_cnn | 9 | 2 | 189 | 767 | 11 |
| esp32s3 | tflm | mnist_cnn | 13 | 71 | 203 | 767 | 84 |
| esp32s3 | tflm_ref | mnist_cnn | 13 | 56 | 203 | 767 | 69 |
| esp32s3 | mcugrad | mnist_cnn_nofuse | 10 | 3 | 189 | 767 | 13 |
| rp2040 | mcugrad | cifar_mobilenet | 46 | 18 | 38 | 1,200 | 64 |
| rp2040 | onnx2c | cifar_mobilenet | 45 | 20 | 38 | 1,200 | 65 |
| rp2040 | tflm | cifar_mobilenet | 66 | 76 | 79 | 1,200 | 143 |
| rp2040 | tflm_ref | cifar_mobilenet | 66 | 43 | 77 | 1,200 | 110 |
| rp2040 | mcugrad | cifar_mobilenet_nofuse | 64 | 21 | 38 | 1,200 | 85 |
| rp2040 | mcugrad | mnist_cnn | 9 | 5 | 38 | 767 | 14 |
| rp2040 | onnx2c | mnist_cnn | 9 | 9 | 38 | 767 | 18 |
| rp2040 | tflm | mnist_cnn | 13 | 80 | 79 | 767 | 93 |
| rp2040 | tflm_ref | mnist_cnn | 13 | 59 | 77 | 767 | 72 |
| rp2040 | mcugrad | mnist_cnn_nofuse | 10 | 6 | 38 | 767 | 16 |

}

All images in Table [device] link, and Table [linkmap] splits each one's flash
by the linker map. On the RP2040, the generated `mnist_cnn` needs
14 KB of model plus runtime flash against
93 KB for TFLM, and `cifar_mobilenet`
64 against
143 KB. The model constants are of similar size
(9,472 against 13,308 B for `mnist_cnn`);
the difference is runtime code, 4,932 B of straight-line C against
81,816 B for the interpreter plus its kernels. This matches the
interpreter overhead reported on larger
cores [lin2020mcunet,hymel2022edgeimpulse,vankempen2023mlonmcu,carnelos2024microflow]; we
know of no published figure for a Cortex-M0+. For `mnist_cnn` the platform
(38,708 B under mcugrad's harness) outweighs model and runtime
together, which is why flash net of the test set alone (Table [device]) overstates the cost of a model.
Static RAM is 23 against
65 KB with TFLM's over-provisioned arena, and 28 KB
for TFLM tightened to its host-measured 10,368 B arena. That arena (against
mcugrad's 7,840 B) also holds per-tensor metadata, so it is not a planner comparison.
The ESP32-S3 rows show the same ordering (11 against
84 KB of model plus runtime for `mnist_cnn`) above a
larger ESP-IDF platform.

With reference kernels instead of CMSIS-NN, TFLM on the RP2040 needs
72 and 110 KB
of model plus runtime, so the vendor kernels account for only part of the gap and the
interpreter for the rest; static RAM is unchanged. TFLM's runtime figures are lower bounds:
`ld` merges string sections across objects, and on some links the pool that holds TFLM's
error messages is charged to the platform. The code-generator baseline is closer. onnx2c cannot compile this graph with integer
operators, because its `QLinearConv` rejects per-channel weight scales and its
`ConvInteger` rejects depthwise convolution. We therefore export the same int8 weights,
biases, scales and zero points in ONNX's quantize-dequantize form, which onnx2c compiles
to float32 convolutions over weights dequantized into RAM at run time, linking `libm`
(`results/notes/onnx2c_baseline.md`). Its model plus runtime flash is
18 and 65 KB
on the RP2040, close to mcugrad's, but its static RAM is 95 and
203 KB, above even TFLM's. Because it requantizes in float, its
logits do not match the integer program bit for bit, and on `cifar_mobilenet` its argmax
differs from the generated C on a few of the 400 emitted images. That is the same portability
hazard as Sec. [scale], with a larger cause. Against a code generator, the
footprint advantage of mcugrad is therefore in RAM, from integer kernels and a planned arena,
not in flash.

**Fusion and planner ablations from emitted binaries: planned arena and flash excluding the test set (KB) of the linked images. Latency is pending a board.**

\fittable{
| rp2040 | cifar_mobilenet | off | on | 32 | 123 |
| - | - | - | - | - | - |
| rp2040 | mnist_cnn | on | on | 8 | 52 |
| rp2040 | mnist_cnn | off | on | 12 | 54 |
| esp32s3 | cifar_mobilenet | on | on | 20 | 238 |
| esp32s3 | cifar_mobilenet | off | on | 32 | 259 |
| esp32s3 | mnist_cnn | on | on | 8 | 200 |
| esp32s3 | mnist_cnn | off | on | 12 | 201 |

}

**Ablations.** Without the planner (each tensor in its own slot), the arena grows to
13,328 and 66,688 B, so planning saves
41.2% and 69.3%, and
57.2% on `resnet8`. Without fusion, `bias_add` and
`relu` survive as separate int8 affine nodes, each with its own output scale and
requantization table, as an unfused runtime would execute them (Table [ablations]).
The arena grows by 60.0% and
60.0%, and RP2040 static RAM by exactly that delta.
Accuracy drops by 0.10 and 0.20 pp
from the extra rounding; the unfused models remain bit-exact against the simulator.

### Target-ISA execution under emulation
With no board available, we ran the cross-compiled images under QEMU
(`results/notes/emulation.md`). The ARMv6-M build ran on QEMU's Cortex-M0 model with the
Pico's memory sizes; that model faults on any ARMv7-M instruction. The Xtensa build ran as the
real ESP-IDF application on Espressif's `esp32s3` machine. In all 12 runs every image
produced int8 logits byte-identical to the host build: 1000 of 1000 for
`mnist_cnn` and 400 of 400 for `cifar_mobilenet` on
both ISAs, fused and unfused, and likewise for TFLM with reference kernels. The wide-integer
requantization path, including the `libgcc` helpers it needs on the Cortex-M0, is
therefore exact on both targets.

Emulation also gives a deterministic work count. On ARMv6-M we count exactly retired
instructions with a TCG plugin checked on a known loop. On Xtensa we use the cycle counter under
`-icount`, calibrated at 25 instructions per tick, which also counts a
small share of timer-interrupt work. Per inference, mcugrad retires 2.7 M and
16.1 M instructions on ARMv6-M against 10.0 M
and 49.2 M for TFLM with reference kernels
(3.64\times and 3.05\times fewer, the lower end of the
3.1-8.4\times range). On Xtensa the
counts are 2.9 and 19.0 M against
24.3 and 142.6 M (8.41\times and
7.49\times, the upper end); we have not yet explained why the Xtensa
ratio is larger, and the two builds differ in optimization level (below), so we do not
generalize from it.
Turning fusion off costs mcugrad 1.48\times and
1.52\times the instructions on ARMv6-M, and
1.26\times and 1.28\times on Xtensa.
These are instruction counts, not latency. QEMU models no flash wait states, XIP cache or
pipeline, so CPI can differ between runtimes, and counts are not comparable across ISAs (the
Xtensa application is built at `-O2`, the ARM image at `-O3`). The Cortex-M0
model is also not an RP2040: it links `libgcc` instead of pico-sdk's hardware-divider
and ROM wrappers. The comparison is against TFLM's portable kernels only, so it isolates
interpreter and kernel-structure overhead from vendor SIMD. CMSIS-NN and ESP-NN latency still
needs a board.

## Limitations and Threats to Validity
Every latency, cycle-count, on-device accuracy and stack cell awaits a board (emulated
instruction counts, Sec. [emu], are not a substitute); the flash and
flashing procedure is in `results/MILESTONE_7.md` and `MILESTONE_8.md`. The
kernels are scalar C, so against CMSIS-NN or ESP-NN TFLM builds a latency gap would mix kernel
quality with interpreter overhead; the reference-kernel TFLM builds exist to separate them.
mcugrad supports small static-shape CNNs only, with host-side training and global min/max
calibration [migacz2017tensorrt,wu2020integer,banner2019post,nagel2019dfq,
nagel2020adaround]. The planner keeps the topological order and operator semantics, so it
cannot go below LOAD [ahn2020ordering,liberis2019reordering,lin2021mcunetv2].
Bit-exactness is defined against mcugrad's simulator, with TFLM as the only external integer
oracle. The random-model fuzzer (Sec. [fuzz]) is narrower than
NNSmith [liu2023nnsmith]: it draws only operators the compiler supports, runs no sanitizer
or cross-compiler, and compares against the same simulator, so a bug shared by the simulator
and the C kernels would escape it. The scale-precision study covers three architectures and one
requantization scheme. Flash is attributed from linker maps whose groups sum to each ELF total,
but merged string pools make TFLM's runtime group a lower bound (Sec. [footprint]).
On the RP2040, build configuration rather than chip-to-chip variation is reported to dominate
latency [chhetri2026rp2040], and the only published int8 reference point for TFLM there is
a vendor figure (588 ms for 96\times$96 person detection on both cores with
CMSIS-NN [rpi2024tflm]).

**Artifact.** `make -C paper tables` regenerates every table and scalar in this paper
from committed measurement files, and the per-milestone `make` targets regenerate those
files [acmbadging,pineau2021reproducibility]. A PENDING cell is one
that no committed capture supports.

## Conclusion
A train-to-C99 pipeline for MCU inference fits in one small, dependency-free codebase with a
differential check at every stage. The checks found one real portability rule. Requantization
multipliers must be derived from float32 scales, or a runtime silently disagrees with TFLM on
a measurable fraction of images, occasionally in the predicted class, while agreeing on
accuracy. On the RP2040 the generated code needs a fraction of the interpreter's flash and, against
onnx2c, a fraction of the RAM.
On-device latency, with interpreter overhead separated from kernel quality, is the next
measurement.
