# mcugrad int8 post-training quantization (M5)

Input: an *optimized* fp32 IR graph (`passes.optimize`: NHWC, BN folded, `conv2d_fused` /
`matmul_fused`). Output: an int8 IR graph with the same nodes, int8/int32 consts, and requant
attrs, executable bit-exactly by `sim.run_int8` (Python) and by the C kernels in
`codegen/kernels/mg_int8.{h,c}`.

The **fusion-off** graph (same pipeline without `ir.passes.fuse`, the M6 ablation) is quantized
too: see "Unfused chains" below.

## Pipeline

```python
from mcugrad.quant import collect_ranges, quantize, quantize_input, run_int8, dequantize
ranges = collect_ranges(g, batches, n_samples=512)      # {value_name: (min, max)} via fp32 interp
gq     = quantize(g, ranges, per_channel=True)          # int8 graph (deep copy)
xq     = quantize_input(x_f32, *gq.values["x"].quant["scale"], *gq.values["x"].quant["zero_point"])
yq     = run_int8(gq, {"x": (xq, shape)})["y"]          # array('b')
```

`collect_ranges` runs `interp.eval_node` per node in topo order and records plain global
min/max per activation (baseline). `moving_average=True` uses an EMA of per-batch min/max
(momentum 0.9). Consts are never ranged.

## Scheme (fixed)

| tensor | dtype | granularity | formula |
|---|---|---|---|
| activation | int8 | per-tensor asymmetric | `min=min(min,0)`, `max=max(max,0)`, `scale=(max-min)/255` (0 -> 1.0), `zp=clamp(round(-128-min/scale),-128,127)`; `round` = floor(v+0.5) |
| weight | int8 | per-output-channel symmetric | `scale_c=max|w_c|/127` (0 -> 1.0), `q=clamp(round(w/scale_c),-127,127)`, zp 0. `per_channel=False`: one scale = max over channels, replicated per channel (M8 ablation) |
| bias | int32 | per channel | `scale_c = x_scale*w_scale_c`, `q=clamp(round(b/scale_c), int32)` |
| requant | – | per channel | `(mult,shift)=quantize_multiplier(x_scale*w_scale_c/y_scale)`; `y = clamp(requant(acc,mult,shift)+y_zp, act_min, act_max)` |
| relu fusion | – | – | `act_min = y_zp`, `act_max = 127` (else `-128..127`) |

Every activation and weight scale is rounded to **float32** at the point it is computed
(`quantize._f32`): a `.tflite` stores float32 scales and TFLM re-derives `(mult,shift)` from them
at `Prepare()`, so deriving ours from float64 would make the emitted C a slightly different model
(13/10 000 logits off by 1 on `cifar_mobilenet` before this; `results/notes/tflm_mismatch.md`).
The int32 bias scale (`bscale = x_scale*w_scale_c`) is the exception: it is the float64 product of
the two already-float32-exact input scales, left unrounded, because TFLM never computes with the
stored bias scale — the requant multiplier is derived from `x_scale`/`w_scale_c` in double on both
sides, so only those two need to be float32-exact. `quantize_multiplier` follows TFLite's
double-rounding path exactly, including the absence of a `shift > 30` clamp.
| relu fusion | – | – | `act_min = y_zp`, `act_max = 127` (else `-128..127`); also applies to `add{has_relu}` (residual blocks) |
| add | – | TFLite PrepareAdd | `twice_max=2*max(s1,s2)`, `x1_real=s1/twice_max`, `x2_real=s2/twice_max`, `out_real=twice_max/((1<<20)*s_out)`, each through `quantize_multiplier`; `left_shift=20` |
| softmax | int8 | fixed output | `exp_lut[d]=round(exp(-d*x_scale)*2^16)`, `d in 0..255`; output scale `1/256`, zp `-128` |
| pool / pad / transpose / reshape / flatten | int8 | pass-through | output quant == input quant; `pad.value` v becomes `clamp(round(v/s)+zp)` on that grid (the zp for v = 0). An `avgpool2d{pad>0}` is first rewritten as `pad(0.0)` + `avgpool2d{pad=0}`, so int8 keeps fp32's count_include_pad while the kernel divides by the in-bounds count (TFLite) |
| `affine` (unfused `bias_add` / `relu`) | – | per channel (last axis) | `(mult,shift)=quantize_multiplier(x_scale/y_scale)` replicated per channel; `bias_add`: `bias_q_c=round(b_c/y_scale)` (int32), `act_min=-128`; `relu`: `bias_q=0`, `act_min=y_zp`. `y = clamp(requant(x - x_zp, mult_c, shift_c) + bias_q_c + y_zp, act_min, act_max)` |

Graph inputs are quantized from their calibration range like any activation.

## Int8 IR schema

- Activation `Value`: `dtype="i8"`, `quant={"scale":[s], "zero_point":[zp], "axis":None}`.
- Conv weight `Const` (OHWI `[O,KH,KW,Cg]`): `dtype="i8"`, `array('b')`,
  `quant={"scale":[per O], "zero_point":[0,...], "axis":0}`.
- Matmul weight `Const` (IR `[K,M]` layout kept): same, `"axis":1` (per M). The sim / codegen
  transposes to the kernel's `[M,K]` at load time.
- Bias `Const`: `dtype="i32"`, `array('i')`, `quant={"scale":[per ch], "zero_point":[0...], "axis":0}`.
  A conv/matmul with `has_bias=False` gets a zero int32 bias const `<out>_bias` and `has_bias=True`
  (kernels always take a bias).
- Node attrs added:
  - `conv2d_fused` / `matmul_fused`: `x_zp, y_zp, out_mult[], out_shift[], act_min, act_max`.
  - `add`: `x1_zp, x2_zp, y_zp, left_shift=20, x1_mult, x1_shift, x2_mult, x2_shift, out_mult, out_shift, act_min, act_max`
    (`act_min = y_zp` when `fuse` set `has_relu`, i.e. a residual `add -> relu`).
  - `softmax`: `x_zp, exp_lut[256], lut_bits=16`.
  - `maxpool2d, avgpool2d, pad, transpose, reshape, flatten`: nothing new.
- `graph.inputs` / `graph.outputs` `Value`s carry their quant; JSON (`to_json`/`from_json`)
  preserves `quant` on both `Value` and `Const` (attr lists come back as tuples).

  - `affine`: `x_zp, y_zp, out_mult[C], out_shift[C], act_min, act_max`, plus an int32 bias
    `Const` as `inputs[1]` (synthesized zeros for a `relu`, which has no bias of its own).

Unsupported in int8: `mul`, `batchnorm`, non-spatial `pad`, broadcasting `add`, `bias_add` on a
non-channel axis, `softmax` on a non-last axis (quantize/sim raise).

## Unfused chains (fusion off)

With `ir.passes.fuse` removed the graph keeps bare `conv2d`/`matmul` followed by `bias_add` and
`relu` nodes. `quantize` handles all four:

* a bare `conv2d`/`matmul` is quantized exactly like its fused form -- same weight/bias/requant
  scheme, same conv/fc kernels (`mcugrad/codegen/CODEGEN.md`) -- with a **zero int32 bias** const and
  `act_min, act_max = -128, 127`. No new conv kernel exists or is needed.
* `bias_add` and `relu` both become one new op, `affine` (kernel `mg_affine_s8`), per the table
  above. The channel axis is the tensor's last axis (NHWC channel, or the matmul output column);
  a `bias_add` on any other axis raises.

Each node's output scale/zero point comes from the calibration range of **its own** output
(`collect_ranges` records every activation), so an unfused conv -> bias_add -> relu chain pays
three requants and three roundings to int8 where the fused node pays one. That is the honest
arithmetic cost of not fusing, and it is why the fusion-off model can score slightly differently
from the fused one on the same images (`results/ABLATIONS.md`, `results/MILESTONE_6.md`).

## Bit-exactness

`sim.run_int8` executes every node with the integer-only functions in `int8ops.py`
(`conv2d_nhwc_s8`, `fc_s8`, `affine_s8`, `maxpool2d/avgpool2d_nhwc_s8`, `add_s8`, `softmax_s8`,
`pad_s8`, `transpose_nchw_to_nhwc_s8`); reshape/flatten/other transposes are pure index shuffles.
`int8ops` mirrors `mg_int8.h` line for line (SRDHM / RDBPOT / requant rounding documented there),
except that the C conv/fc kernels run on a codegen-time zero-point-folded bias (`int8ops.fold_bias`,
an exact integer identity; `mcugrad/codegen/CODEGEN.md`) while `int8ops` keeps the unfolded
reference formula; `load_c()` folds before calling C, so both take the same arguments.
`run_int8(gq, inputs, ops=int8ops.load_c())` runs the identical node sequence through the C
library via ctypes; `tests/test_quant.py` asserts the two outputs are byte-identical, and
`tests/test_int8_kernels.py` asserts each kernel is identical on random inputs.

## Per-layer sensitivity

There is no mixed-precision runtime. `layer_sensitivity(graph, ranges, eval_fn)` instead, for each
fused conv/matmul node, deep-copies the fp32 graph, replaces only that node's weights with
`dequant(quant(w))` (same per-channel scheme), and returns `{node_output_name: eval_fn(graph_fp32)}`.
`eval_fn` is any metric on an fp32 graph (accuracy, max error). This isolates each layer's
weight-rounding cost without activation quantization.
