# Differential fuzzing of the compiler (emitted C vs the int8 simulator)

Before this, bit-exactness was a two-implementation differential test on the shipped models only.
`bench/fuzz_codegen.py` (`make fuzz`) extends it to random models. **Random weights and random
data: this tests the compiler, never accuracy.**

## Method

For each seed, `generate(seed)` builds a random but valid `nn.Module` using only what the
compiler says it supports (`mcugrad/ir/OPS.md`, `mcugrad/quant/QUANT.md`,
`mcugrad/codegen/CODEGEN.md`). Every choice is drawn from `random.Random(seed)`, and parameter
init uses `mcugrad.seed(seed)`, so a seed rebuilds the same model exactly.

- Input: authored in NCHW or NHWC, N in {1, 2}, C in 1..4, H and W in 3..12.
- Body: 1 to 5 steps. Each step is one of:
  - Conv2d: kernel sizes {1, 2, 3, 5} per axis, including non-square kernels; stride 1..3 per
    axis; padding 0..k-1 per axis; groups 1, depthwise (multiplier 1 or 2), or another divisor
    of C; optional bias; weights rescaled by up to 20x; sometimes an all-zero output channel.
    Optionally followed by BatchNorm (random gamma, beta and running stats) and/or ReLU.
  - Max or avg pool: kernel 1..3 per axis, stride equal to or different from the kernel,
    padding up to k//2.
  - A residual block: an identity skip, or a strided 1x1-conv(+BN) projection skip, with or
    without the post-add ReLU.
  - A spatial pad with value 0, or a random non-zero value in 15% of pads.
  - A standalone ReLU.
  - An explicit layout-switching transpose (NCHW to NHWC or back).
  - A 4-D to 4-D reshape.
- Head: flatten followed by 1-2 Linear layers (with or without bias or ReLU), optionally
  preceded by a global avgpool; or a 4-D graph output. An optional softmax on 2-D outputs.
- Pipeline knobs: fusion on (75%) or off (the M6 ablation pipeline), per-channel (80%) or
  per-tensor weights, and 2-4 random calibration inputs.

The pipeline is exactly the shipped one: `trace` -> `passes.optimize` -> `collect_ranges` ->
`quantize` -> `codegen.emit` -> `codegen.hosttest.compile_and_load`
(`cc -O2 -std=c99 -Wall -Wextra -pedantic -Werror`). Each case then runs 8 int8 inputs:
uniform random bytes plus the quantized calibration inputs. The case **fails** if any of these
happens:
- any stage raises;
- model.c contains `malloc`, `float`, `double` or `math.h`;
- the optimized fp32 IR differs from the eager model by more than 1e-3 relative (`ir_semantics`;
  measured max 1.7e-06 over the 1000 cases);
- any output byte of `model_run` differs from `quant.sim.run_int8` (pure-Python `int8ops`).

There is also a **report-only** fp32 check. It runs the dequantized calibration inputs through
the fp32 IR. Their activations lie inside the calibrated ranges, so the error it records
(`fp32_max_err_lsb`, in output LSBs) reflects rounding, not clipping.

`tests/test_fuzz_codegen.py` runs seeds 0..29 plus the regression tests below inside `make test`
(about 10 s). Host: arm64 macOS, Apple clang 21.0.0.

## Results (seeds 0..999, this branch; generated block, rewritten by `make fuzz`)

<!-- fuzz:summary -->
- cases: 1000 (seeds 0..999)
- outcome: ok 989, rejected 11
- compiled with -Werror: 989
- inputs compared: 7912, output bytes compared: 199808, mismatched bytes: 0
- fp32 vs int8 max error (output LSBs, per case, report-only): median 1.61, p90 4.79, max 68.81
- fp32 vs int8 argmax agreement: 3118/3155

| feature | cases exercising it |
|---|---|
| `add` | 360 |
| `add_relu` | 237 |
| `avgpool` | 197 |
| `avgpool_pad>0` | 44 |
| `avgpool_stride!=kernel` | 96 |
| `batch2` | 196 |
| `batchnorm` | 644 |
| `conv` | 959 |
| `conv_asym_pad` | 479 |
| `conv_asym_stride` | 122 |
| `conv_bias` | 644 |
| `conv_depthwise` | 193 |
| `conv_depthwise_mult2` | 69 |
| `conv_grouped` | 71 |
| `conv_k1x1` | 468 |
| `conv_k1x2` | 21 |
| `conv_k1x3` | 20 |
| `conv_k1x5` | 21 |
| `conv_k2x1` | 14 |
| `conv_k2x2` | 127 |
| `conv_k2x3` | 4 |
| `conv_k2x5` | 2 |
| `conv_k3x1` | 23 |
| `conv_k3x2` | 27 |
| `conv_k3x3` | 546 |
| `conv_k3x5` | 27 |
| `conv_k5x1` | 12 |
| `conv_k5x2` | 10 |
| `conv_k5x3` | 11 |
| `conv_k5x5` | 205 |
| `conv_nonsquare_k` | 184 |
| `conv_pad>0` | 743 |
| `conv_stride>1` | 562 |
| `conv_window>input` | 287 |
| `conv_zero_channel` | 174 |
| `fusion_off` | 271 |
| `global_avgpool` | 229 |
| `kernel:mg_conv1x1_nhwc_s8` | 412 |
| `kernel:mg_conv2d_nhwc_s8` | 740 |
| `kernel:mg_dwconv2d_nhwc_s8` | 236 |
| `layout_switch` | 219 |
| `linear` | 880 |
| `linear_nobias` | 209 |
| `maxpool` | 193 |
| `maxpool_pad>0` | 41 |
| `maxpool_stride!=kernel` | 86 |
| `op:add` | 360 |
| `op:affine` | 402 |
| `op:avgpool2d` | 384 |
| `op:conv2d` | 410 |
| `op:conv2d_fused` | 659 |
| `op:flatten` | 880 |
| `op:matmul` | 376 |
| `op:matmul_fused` | 547 |
| `op:maxpool2d` | 193 |
| `op:pad` | 246 |
| `op:reshape` | 242 |
| `op:softmax` | 277 |
| `op:transpose` | 600 |
| `output_4d` | 109 |
| `pad` | 204 |
| `pad_nonzero_value` | 30 |
| `per_tensor` | 193 |
| `relu_after_conv` | 716 |
| `relu_after_linear` | 173 |
| `relu_standalone` | 205 |
| `reshape_4d` | 242 |
| `residual_identity` | 178 |
| `residual_projection` | 215 |
| `softmax` | 277 |
<!-- /fuzz:summary -->

`wall_s` per case over the 1000-case run: median 0.53 s, max 1.69 s.

**Emitted C vs simulator: 0 mismatched bytes in every run, before and after the fixes.** No
kernel or planner bug was found. The kernels were already proven per kernel in
`tests/test_int8_kernels.py`. Every finding sits upstream (trace, layout pass, quantize) or in
whether the C compiles at all.

## Findings

The counts in this section come from development runs of earlier versions of the generator on
the unfixed compiler. Those runs are not the CSV above: the generator gained steps and changed
its seed-to-model mapping between them, which is why the same seed numbers appear in more than
one run. The CSV reflects the fixed compiler.

The first 30 seeds on `5285b78` gave: 21 ok, 6 compile failures, 2 quantize rejections, 1 emit
rejection. After fixes 1 and 3, 200 seeds gave 1 calibrate crash and 1 quantize crash. After
adding the reshape step, 150 seeds gave 2 emit rejections, 1 run crash and 1 quantize crash
(those led to fix 2). Each finding has a minimised reproducer in `tests/test_fuzz_codegen.py`.
All six regression tests fail on `5285b78` and pass here. Fix 5 (avgpool padding) was a design
decision on the fixed compiler; its two tests fail on the parent of that fix.

| # | symptom (seeds) | root cause | fix |
|---|---|---|---|
| 1 | `quantize: int8 bias_add only on the channel axis` (11); `batchnorm` left unfolded (21); `emit: int8 add needs equal shapes` (24) | `trace` found a bias's axis by searching `x.shape` for `b.numel()`. An `[N, M]` matmul with `N == M` got `bias_add{axis=0}`, so the fp32 IR itself added the bias along the batch. A 1-channel conv bias (numel 1) stayed a broadcasting `add`, so `fold_bn` could not fold the BN after it | `fix(ir)`: the axis comes from the bias's broadcast shape (the layout's channel axis for 4-D, axis 1 for 2-D) |
| 2 | 0-width conv, calibrate `min()` of empty (39), NaN scale (86); `emit: only spatial padding` (0, 30); `run` IndexError (87) | The layout pass marked every `transpose`/`reshape` output as unknown-layout, and `infer_shapes` reset 4-D `reshape` outputs to `None`. An NHWC-authored user transpose or reshape output was then treated as NCHW and transposed a second time by the next elementwise op, so the IR no longer computed the model | `fix(ir)`: those outputs keep their authored layout (their inputs are already restored to authored order) |
| 3 | `cc -Werror`: unused function `mg_sum_s8` (4, 5, 8, 9, 13, 14, ...) | The `static inline` helpers in `mg_int8.h` are pasted into model.c, and clang's `-Wunused-function` flags unused static functions in the .c file. Any model without the general conv kernel (e.g. only 1x1, depthwise and fc) failed to build | `fix(codegen)`: paste only the helpers the used kernels reach. gcc does not warn, so the ARM and Xtensa builds were not affected |
| 4 | fp32 check only: median 7.0 vs 1.6 LSB on cases with a non-zero pad value | `quantize` overwrote every pad value with the zero point, silently padding with 0.0 | `fix(quant)`: `value = clamp(round(v/s)+zp)` on the input's grid (still the zp for 0.0) |
| 5 | fp32 check only: median 36.7 vs 1.6 LSB on the 44 cases with padded avgpool; 7 of the 8 worst cases | fp32 avgpool (`ir.interp`, eager op) divides by `kh*kw`, counting padded zeros (count_include_pad); `mg_avgpool2d_nhwc_s8` and `int8ops` divide by the in-bounds count (TFLite). C and sim agreed bit for bit; the int8 model was a different function at the borders | `fix(quant)`: quantize lowers `avgpool2d{pad>0}` to `pad(0.0 -> zp, exact)` + `avgpool2d{pad=0}`. The int8 kernel keeps TFLite parity. Same 1000 seeds after the fix: median 2.15 LSB (max 17.68) on those 44 cases, none in the 8 worst, argmax agreement on them 114/137 -> 134/137; overall p90 5.95 -> 4.94, argmax 3123/3183 -> 3143/3183; still 0 mismatched bytes |

Shipped models after fixes 1-4: `mnist_cnn` and `mnist_cnn_nofuse` were rebuilt (1000 test
images, calib 512) and `cifar_mobilenet` and `cifar_mobilenet_nofuse` (100 images each, calib 512). Their `model.c` is
byte-identical to the committed `firmware/generated/*/model.c`, with 0 C-vs-sim mismatches. All
of them use `mg_conv2d_nhwc_s8`, which needs every helper, and none has a pad or a 4-D
reshape.

### Not fixed: design questions

- **A pad value outside the input's range is clamped.** Pad is pass-through in quantize (output
  qparams = input qparams), so the value has to live on the input's grid. Worst case, seed 373:
  a ReLU that is all-zero at calibration gets the degenerate scale 1.0, and a 0.94 pad value
  rounds to 1.0, which the next matmul amplifies to 255 LSB. The alternatives are to give pad its
  own output qparams (with a requant) or to reject such values.

### Not covered

`relu6` and `mul` appear in OPS.md, but there is no eager `relu6`, and neither op is supported
by int8 quantize (QUANT.md). The same goes for softmax on a non-last axis and broadcasting add,
so the generator never emits any of them. The output check compares against `quant.sim`, so a
bug shared by `int8ops` and `mg_int8.c` would not show up; the report-only fp32 check is the
only guard against that (it is how findings 4 and 5 surfaced). There was no
sanitizer build (UBSan) and no cross-compiler run inside the fuzzer; the cross builds stay in
`make m7-firmware`.
