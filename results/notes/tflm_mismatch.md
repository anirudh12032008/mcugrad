# cifar_mobilenet: the 13 / 10000 int8 logit mismatch vs TFLite Micro

Diagnosis only — **no source file was changed**. The proposed patch is at the bottom.

Machine: macOS (Apple silicon), Apple clang 21.0.0, TFLM checkout `/tmp/claude-501/tflite-micro`
with `gen/osx_arm64_default_gcc/lib/libtensorflow-microlite.a` (1,640,120 B), python
`/Users/anirudh/.local/share/mise/shims/python3`. All scratch under `$TMPDIR/tflmdiag`.

## TL;DR

The difference is **not** in any kernel, and **not** in depthwise conv. Both runtimes execute
byte-identical weights, biases, zero-points and the same gemmlowp arithmetic. They disagree only
on the per-channel **requantization multiplier**: mcugrad bakes
`quantize_multiplier(s_in * s_w[c] / s_out)` computed from its **float64** calibration scales,
while TFLM re-derives it at `Prepare()` time from the **float32** scales stored in the
`.tflite` (`PopulateConvolutionQuantizationParams` → `QuantizeMultiplier`). The float32 rounding
of those three scales moves the Q31 multiplier by up to ~1.5e-7 relative (observed max 159
counts out of 2^31), which flips a result only when `SRDHM` lands within that distance of a
rounding boundary. It does so for **803 of 810** multipliers in `cifar_mobilenet` and **34 of 34**
in `mnist_cnn` — `mnist_cnn`'s "bit-exact 1000/1000" is **luck, not agreement**.

## 1. Reproduction (exact commands, exact counts)

```sh
cd /Users/anirudh/mcugrad
mkdir -p "$TMPDIR/tflmdiag"

# TFLM side (same build script as M8, plus the per-image logit dump)
TFLM_ROOT=/tmp/claude-501/tflite-micro OUT="$TMPDIR/tflmdiag" \
  firmware/tflm/build_host.sh cifar_mobilenet -DTFLM_DUMP_ARGMAX
"$TMPDIR/tflmdiag/bench_tflm_cifar_mobilenet" > "$TMPDIR/tflmdiag/tflm_cifar.log"

# mcugrad side: firmware/generated/cifar_mobilenet/{model.c,testset.c} + a 20-line driver
#   ($TMPDIR/tflmdiag/dump_mcugrad.c; prints the same MCUGRAD_ARGMAX lines)
cc -O2 -std=c99 -Wall -Wextra -pedantic -I firmware/generated/cifar_mobilenet \
   "$TMPDIR/tflmdiag/dump_mcugrad.c" firmware/generated/cifar_mobilenet/model.c \
   firmware/generated/cifar_mobilenet/testset.c -o "$TMPDIR/tflmdiag/dump_mcugrad"
"$TMPDIR/tflmdiag/dump_mcugrad" > "$TMPDIR/tflmdiag/mcugrad_cifar.log"
```

Result — the M8 row reproduces exactly:

```
n 1000  argmax_agree 1000  identical_images 995
differing elements 13  max_abs 1
  img=300 logit=6 mcugrad=60  tflm=59     img=456 logit=2 mcugrad=-7  tflm=-6
  img=300 logit=7 mcugrad=-59 tflm=-58    img=456 logit=4 mcugrad=26  tflm=27
  img=385 logit=3 mcugrad=-53 tflm=-52    img=456 logit=8 mcugrad=-95 tflm=-94
  img=385 logit=5 mcugrad=-88 tflm=-87    img=456 logit=9 mcugrad=-88 tflm=-87
  img=385 logit=7 mcugrad=-79 tflm=-78    img=468 logit=5 mcugrad=-29 tflm=-30
  img=385 logit=8 mcugrad=-7  tflm=-8     img=468 logit=6 mcugrad=-47 tflm=-46
  img=479 logit=1 mcugrad=-96 tflm=-95
images: [300, 385, 456, 468, 479]      both runtimes: correct=829/1000
```

## 2. Localisation — per-node, real TFLM intermediates

`$TMPDIR/tflmdiag/tflm_dump.cc`: a standalone program linked against the *same*
`libtensorflow-microlite.a` and the same `cifar_mobilenet_model.o`, constructing
`tflite::MicroInterpreter(model, resolver, arena, size, nullptr, nullptr, /*preserve_all_tensors=*/true)`
and dumping every int8 tensor via `interp.GetTensor(i)` (`preserve_all_tensors=1`,
`arena_used=150080`). On the mcugrad side `model.c` was copied to `$TMPDIR` and a
`mg_node_dump(k, buf, n)` call inserted after each `op_<k>_*()` in `model_run`.

**Image 300** (mcugrad vs TFLM, per node; `patched` = section 4):

| node | tensor | n | mcugrad != TFLM | patched != TFLM |
|---|---|---|---|---|
| 0 | relu (CONV_2D 3x3 s1, 3->16) | 16384 | 0 | 0 |
| 1..5 | relu_1 … relu_5 (DW + PW) | – | 0 | 0 |
| **6** | **relu_6 (CONV_2D 1x1, 32->64)** | 4096 | **1** | **0** |
| 7 | relu_7 (DEPTHWISE 3x3) | 4096 | 3 | 0 |
| 8 | relu_8 (CONV_2D 1x1) | 4096 | 11 | 0 |
| 9 | relu_9 (DEPTHWISE 3x3 s2) | 1024 | 2 | 0 |
| 10 | relu_10 (CONV_2D 1x1) | 2048 | 11 | 0 |
| 11 | relu_11 (DEPTHWISE 3x3) | 2048 | 15 | 0 |
| 12 | relu_12 (CONV_2D 1x1) | 2048 | 84 | 0 |
| 13 | avgpool2d | 128 | 2 | 0 |
| 15 | bias_add (FULLY_CONNECTED) | 10 | 2 | 0 |

**First differing node, all five images** (plus image 0 as a control):

| image | first differing node | total node-element diffs |
|---|---|---|
| 0 | none | 0 |
| 300 | node 6 — `CONV_2D` 1x1 | 131 |
| 385 | **node 0 — `CONV_2D` 3x3, the very first op** | 976 |
| 456 | node 5 — `DEPTHWISE_CONV_2D` | 576 |
| 468 | node 7 — `DEPTHWISE_CONV_2D` | 138 |
| 479 | node 6 — `CONV_2D` 1x1 | 244 |

The first divergence is a plain `CONV_2D` on two of the five images and on image 385 it is the
*first operator in the graph*. **The M8 note's "the depthwise requant is [the likely cause]"
is wrong** — depthwise is simply the majority of the remaining ops. `avgpool2d` and `PAD` are
innocent, as M8 suspected.

## 3. Root cause — the arithmetic, on the actual differing element

Image 300, node 6 (`CONV_2D` 1x1, 32->64, `x_zp=-128`, `y_zp=-128`), flat index 3394 of
`relu_6` = (oy=6, ox=5, **channel 2**). The input `relu_5` is bit-identical on both sides, so the
int32 accumulator is identical:

```
acc = b_6[2] + sum_{ci=0..31} (relu_5[(6*8+5)*32+ci] + 128) * w_6[2*32+ci]  =  12707
```

Scales for that channel:

```
s_w[2] double  (mcugrad quantize.py, max|w_c|/127) = 0.00244189223905248
s_w[2] float32 (as stored in cifar_mobilenet.tflite) = 0.0024418921675533056   (rel -2.928e-08)
s_in  float32 (relu_5) = 0.013710008934140205
s_out float32 (relu_6) = 0.008424603380262852
```

Requant multipliers (shifts are **identical**, `-7`, everywhere):

```
mcugrad  mult = 1092331821   real = 0.0039738800151098985   (from float64 scales)
TFLM     mult = 1092331835   real = 0.0039738800660416018   (from float32 scales)
delta = +14 counts = 1.282e-08 relative      (float32 eps = 1.192e-07)
```

The integer trace of the single element — it straddles a rounding boundary *twice*:

```
mcugrad: acc*mult = 13880260449447   (acc*mult)/2^31 = 6463.499949
         SRDHM = (acc*mult + 2^30) >> 31          = 6463
         RDBPOT(6463, 7): rem=63, thr=63, 63 > 63 false -> 6463>>7      = 50
         + y_zp(-128)                                                   = -78
TFLM   : acc*mult = 13880260627345   (acc*mult)/2^31 = 6463.500032
         SRDHM                                       = 6464
         RDBPOT(6464, 7): rem=64, thr=63, 64 > 63 true  -> (6464>>7)+1  = 51
         + y_zp(-128)                                                   = -77
```

That is the whole bug: `6463.499949` vs `6463.500032`.

### Why the multipliers differ — proven, not asserted

TFLM (`tensorflow/lite/kernels/kernel_util.cc:249-265`, `PopulateConvolutionQuantizationParams`):

```cpp
const float input_scale = input->params.scale;        // float32 from the flatbuffer
const float output_scale = output->params.scale;
const double effective_output_scale =
    static_cast<double>(input_scale) * filter_scale / static_cast<double>(output_scale);
QuantizeMultiplier(effective_output_scale, &significand, &channel_shift);
```

mcugrad (`mcugrad/quant/quantize.py:103,120`): `bscale = [xs * s for s in wscale]`, then
`quantize_multiplier(s / ys)` — same association `(s_in * s_w) / s_out`, same algorithm
(`int8ops.quantize_multiplier` is a line-for-line copy of `QuantizeMultiplier`'s
non-`TFLITE_SINGLE_ROUNDING` path; the library is built without that macro, so both sides use
the double-rounding `SRDHM`+`RDBPOT` kernel). The **only** difference is the precision of the
three inputs: mcugrad feeds float64, TFLM can only see the float32 the `.tflite` can hold.

Two independent checks (`$TMPDIR/tflmdiag/kproof.py`):

1. For every one of the 810 channels, `float32(s_w_double[c])` is **bit-equal** to the scale in
   `cifar_mobilenet.tflite` — the exporter is a faithful float32 cast, it introduces nothing else.
2. Write `r_c = m_mcugrad_c / m_TFLM_c`. The model predicts
   `r_c = K * (s_w_double[c] / float32(s_w_double[c]))` with `K = (s_in_d/s_in_f)*(s_out_f/s_out_d)`
   **constant per node**. Dividing out the (independently known) weight-scale factor leaves a `K`
   whose spread across channels is 8e-10 … 1.6e-9 — i.e. exactly the Q31 quantization noise of the
   multipliers themselves (2^-31 = 4.7e-10, two of them) — and whose magnitude is
   6.8e-9 … 7.0e-8, inside float32's half-ulp band. Per node:

   | node | op | ch | K spread | K − 1 |
   |---|---|---|---|---|
   | relu | CONV_2D | 16 | 1.0e-09 | −1.4e-09 |
   | relu_1 | DEPTHWISE | 16 | 9.7e-10 | +1.7e-08 |
   | relu_3 | DEPTHWISE | 32 | 8.9e-10 | +7.0e-08 |
   | relu_6 | CONV_2D | 64 | 1.6e-09 | −4.2e-08 |
   | relu_12 | CONV_2D | 128 | 1.3e-09 | +2.6e-08 |
   | bias_add | FULLY_CONNECTED | 10 | 7.7e-10 | +1.3e-08 |

   (all 14 nodes in the script's output; the float64 weight scales come from re-running
   `trace + optimize + _weight_scales` on `results/weights/cifar10-sgd-s0.mcg`, ~6 s, no
   calibration needed since weight scales do not depend on it.)
3. Refitting `quantize_multiplier(R * s_w_double[c])` with `R = s_in_d/s_out_d` estimated from
   the baked multipliers themselves reproduces **789 / 810** of mcugrad's `mult_*[]` entries
   exactly; the 21 misses are channels within 1e-9 of a Q31 boundary, i.e. the precision of the
   estimated `R`, not a failure of the model.

Scope of the divergence:

```
mnist_cnn      :  34/34  per-channel multipliers differ from TFLM's recomputation
cifar_mobilenet: 803/810 per-channel multipliers differ from TFLM's recomputation
```

**`mnist_cnn`'s bit-exactness is a coincidence.** Its 10 ops and 34 channels simply never put an
`SRDHM` result within ~3e-8 of a `.5`. The M8 claim "confirms that … requant … match TFLite's to
the last bit" is not supported; it should be restated.

## 4. The decisive experiment

`$TMPDIR/tflmdiag/patch_model.py` copies `firmware/generated/cifar_mobilenet/model.c` to
`$TMPDIR` and rewrites **only** the `mult_*[]` arrays with
`QuantizeMultiplier(f32(s_in) * f32(s_w[c]) / f32(s_out))` read from the `.tflite`. Nothing else
changes — same weights, same biases, same zero points, same `shift_*[]` (they already agreed),
same kernels.

```
patched vs TFLM : identical images 1000/1000   differing elements    0/10000
patched vs orig : identical images  995/1000   differing elements   13/10000
```

and at the **tensor level**, on all five differing images plus the control, the patched build is
bit-identical to TFLM at *every* one of the 15 intermediate tensors (right-hand column of the
table in §2). The requant multiplier accounts for 100% of the discrepancy.

## 5. Is it a bug or a spec difference?

It is a **bug on mcugrad's side**, not an inherent spec difference, and not TFLM double-rounding
(both sides use the identical double-rounding `MultiplyByQuantizedMultiplier`).

The `.tflite` format stores quantization scales as `float32`. That is the only thing TFLM — or
any other consumer of the exported model — can ever see. mcugrad keeps the calibration scales as
Python `float` (float64) and bakes multipliers from them, so **the C it emits does not implement
the model it exports**: `model.c` and `model.tflite` are two slightly different models. Even the
generated header is dishonest about it — `MODEL_INPUT_SCALE 0.015586520643795237f` prints 17
float64 digits and then truncates to float32 at the `f` suffix.

The fix therefore belongs on **mcugrad's side**: make the quantizer's scales float32-representable
at the point they are created. Then `quantize_multiplier(s_in*s_w/s_out)` is evaluated on exactly
the same three doubles TFLM will see, `mcugrad/quant/QUANT.md`'s scheme becomes verifiably
identical to TFLite's, and the paper can claim identical arithmetic *by construction* rather than
by measurement.

## 6. Proposed minimal fix (not applied)

One helper and two call sites in `mcugrad/quant/quantize.py`. **No change is needed in
`int8ops.py` or `mg_int8.c`** — the kernels and `quantize_multiplier` were never wrong.

```diff
--- a/mcugrad/quant/quantize.py
+++ b/mcugrad/quant/quantize.py
@@
 import copy
 import math
+import struct
 from array import array
@@
 def _clamp(v, lo, hi):
     return lo if v < lo else hi if v > hi else v
 
 
+def _f32(v: float) -> float:
+    """Round a scale to float32 -- the only precision a .tflite (and MODEL_*_SCALE) can hold.
+
+    TFLM re-derives the requant multiplier at Prepare() time from the float32 scales in the
+    flatbuffer (kernel_util.cc PopulateConvolutionQuantizationParams). Keeping float64 scales
+    here makes the emitted C implement a *different* model from the exported one: the Q31
+    multiplier moves by up to ~1.5e-7 relative, which flips SRDHM results that sit on a
+    rounding boundary. See results/notes/tflm_mismatch.md.
+    """
+    return struct.unpack("<f", struct.pack("<f", v))[0]
+
+
 def act_qparams(lo: float, hi: float) -> tuple[float, int]:
     """Per-tensor asymmetric int8 params: scale=(max-min)/255, zp=round(-128-min/scale)."""
     lo, hi = min(lo, 0.0), max(hi, 0.0)
-    scale = (hi - lo) / 255 or 1.0
+    scale = _f32((hi - lo) / 255) or 1.0
     return scale, _clamp(_round(-128 - lo / scale), -128, 127)
@@ def _weight_scales(...)
     if not per_channel:
         mx = [max(mx)] * n
-    return [m / 127 or 1.0 for m in mx]
+    return [_f32(m / 127) or 1.0 for m in mx]
```

Everything downstream then sees one consistent scale: weight/bias quantization, the requant
multipliers, `softmax_exp_lut`, the `add` `twice_max` path (which TFLite's `PrepareAdd` also
computes from float32 scales), `emit`'s `MODEL_*_SCALE`, and the exporter's float32 cast — which
becomes a no-op round trip.

### Blast radius (measured, not estimated)

- **int8 weights: 0 of 9,064 (`mnist_cnn`) and 0 of 36,992 (`cifar_mobilenet`) change.**
  (`$TMPDIR/tflmdiag/churn.py`: re-quantized both trained models with `_f32`-rounded weight
  scales and diffed; 34/34 and 806/810 scales were not already float32-exact, yet no `round()`
  crossed a boundary.)
- **int32 biases: ~30 of 810 may move by ±1** in `cifar_mobilenet` (`q = round(b/(s_in*s_w))`,
  `max|q| = 467,237`, relative perturbation ≤1.2e-7 ⇒ ~0.03 expected flips per channel). This is
  *not* a correctness problem — the same int32 values are exported, so both runtimes stay in
  sync — but it does change `model.c` bytes.
- **Activation zero points: essentially never** (`|lo/scale| ≤ 255`, perturbation ≤3e-5).
- **`mnist_cnn` bit-exactness: preserved, and upgraded from luck to guarantee.** Its multipliers
  all change, but they change *to TFLM's values*, so the 1000/1000 result becomes structural.
- Artifacts to regenerate afterwards: `firmware/generated/*/model.{c,h}`,
  `firmware/tflm/models/*`, `results/host_bitexact.csv`, `results/quant.csv`, `results/sizes/*`,
  and the M5/M6/M8 tables. `model.c` size and the planner/arena numbers do not change.

### Test to leave behind (tests are the spec)

1. `tests/test_quant.py`: after `quantize(...)`, assert every `quant["scale"]` entry satisfies
   `struct.unpack("<f", struct.pack("<f", s))[0] == s`, for `Value`s and `Const`s alike.
2. `tests/test_tflite_export.py`: for each conv/depthwise/fc op in an exported model, recompute
   `quantize_multiplier(s_in * s_w[c] / s_out)` from the **float32 scales read back out of the
   flatbuffer** and assert it equals the IR node's `out_mult[c] / out_shift[c]` exactly. That is
   the property the M8 bit-exactness claim actually rests on, and it is the test that would have
   caught this at export time instead of 10,000 logits later.

## 7. Unresolved / latent

- **Closed: `shift > 30`.** An earlier version of this section said
  `int8ops.quantize_multiplier` clamps `shift > 30` to `(INT32_MAX, 30)`. That clamp was removed
  in 9742d2b; `quantize_multiplier` is TFLite's double-rounding `QuantizeMultiplier` (no clamp
  outside `TFLITE_SINGLE_ROUNDING`; `shift < -31` flushes to `(0, 0)`, so the right shift never
  exceeds 31). What remained was a sim/C gap for left shifts > 31 (real multiplier >= 2^31):
  the simulator wrapped `acc << ls` to 0 while `mg_requant` executed a C shift >= 32 (UB; on the
  arm64 host it returned 1 for `requant(1, 2^30, 32)`, where the simulator returns 0). TFLite's
  own `1 << left_shift` is undefined there too. Such a multiplier is not a meaningful requant
  scale, so it is now rejected: `int8ops.check_shift` raises `ValueError` for a shift outside
  `[-31, 31]` in the simulator's `requant`, and `codegen.emit` raises for any node whose
  `out_shift` / `x1_shift` / `x2_shift` is outside it. The C kernels are unchanged, so emitted
  `model.c` bytes are unchanged. `tests/test_quant_large_shift.py` checks the unclamped
  `quantize_multiplier` outputs, numpy transcription of the TFLite formula == simulator ==
  requant in an emitted `model.c` (host `cc -Werror -pedantic`) == a whole emitted conv layer for
  shifts up to 31 and down to -31, and that shift 32+ raises at emit time and in the simulator.
  Every shift in the shipped models' `model.c` is in `[-17, 2]`.
- `add` and `softmax` are not present in either model, so the float32-scale change to their
  multiplier paths is argued from TFLite's source, not measured here.
- On-device behaviour is unchanged by all of this (integer-only), but the RP2040/ESP32-S3 rows
  remain `PENDING DEVICE`.

## Scratch artifacts

`$TMPDIR/tflmdiag/`: `dump_mcugrad.c`, `tflm_dump.cc` (preserve_all_tensors), `cmp_mult.py`,
`patch_model.py`, `kproof.py`, `churn.py`, `trace.py`, and the logs/tensor dumps. Nothing under
`mcugrad/`, `firmware/`, `bench/` or `tests/` was modified.
