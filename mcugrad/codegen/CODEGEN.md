# mcugrad.codegen — INT8 IR → C99

`emit(graph_int8, plan_strategy="hill_climb", alignment=16, model_name="model", quant_name="int8")`
returns `{"model.h": str, "model.c": str}`; `emit_testset(images, labels, n)` returns
`{"testset.h", "testset.c"}`. Both follow `firmware/common/model_api.h` / `testset_api.h`.

## Input schema (INT8 IR, produced by `mcugrad.quant.quantize`)
- Activations: `Value.dtype == "i8"`, `Value.quant = {"scale":[s], "zero_point":[zp], "axis": None}`
  (read via `getattr(value, "quant", None)`; missing → zp 0, scale 1.0 in `model.h` only).
  All 4-D activations are NHWC.
- Consts: conv weights `i8` OHWI `[O,KH,KW,C/groups]`; matmul weights `i8` `[K,M]` (transposed to
  the fc kernel's `[M,K]` at emit time); biases `i32` (`has_bias` always true).
- Node attrs: `conv2d_fused`/`matmul_fused` (and the fusion-off bare `conv2d`/`matmul`, which
  emit the same kernels) add `x_zp,y_zp,out_mult[],out_shift[],act_min,act_max`;
  `affine` (the fusion-off `bias_add`/`relu`, kernel `mg_affine_s8`) has the same attrs plus an
  int32 bias const, per-channel on the last axis;
  `add` has `x1_zp,x2_zp,y_zp,left_shift(=20),x1_mult,x1_shift,x2_mult,x2_shift,out_mult,out_shift`
  (equal input shapes, no broadcast); `softmax` has `x_zp,exp_lut[256],lut_bits` (last axis only);
  `pad` uses `before/after` on H,W only with `value` = the fp32 pad value quantized to the output grid (the zp for 0.0); `maxpool2d/avgpool2d` take
  `kernel,stride,pad` (+ optional `act_min/act_max`, default -128/127); `transpose` supports only
  `(0,2,3,1)` and `(0,3,1,2)`. Exactly one graph input and one graph output.

## What model.c contains, in order
1. `#include "model.h"` (the only include; `model.h` pulls `<stdint.h>`).
2. `mg_int8.h` pasted verbatim minus its prototypes (rounding docs + `static inline` requant helpers).
3. The kernel definitions from `mg_int8.c` that this model actually uses, made `static`
   (unused ones are dropped so `-Wunused-function` stays clean).
4. The arena: `static int8_t mg_arena[MODEL_ARENA_BYTES] __attribute__((aligned(N)))` under
   `__GNUC__`, else a union with an `int64_t` member. No `float`/`double` anywhere in model.c.
5. Weights: `w_<i>`, `b_<i>`, `mult_<i>`, `shift_<i>`, `exp_lut_<i>` (`static const`, 16 values per
   line, `<i>` = node index), so they live in flash / XIP. For conv/matmul `b_<i>` is the
   zero-point-folded bias, not the IR's int32 bias (see "Conv / fc kernels" below).
6. One `static void op_<i>_<op>(...)` per executed node calling a kernel with `mg_arena + OFFSET`,
   `input`, or `output` pointers, then `model_run` calling them in graph order.

`MODEL_NUM_OPS` counts emitted op functions (alias nodes excluded).

## Conv / fc kernels
The int8 IR is unchanged; two things happen at emit time.

* **Zero-point fold.** `b_<i>[o] = bias[o] - x_zp * sum_k w[o][k]` (`int8ops.fold_bias`), so the
  inner loops are `acc += x * w` with no per-MAC subtraction. That is the exact integer identity
  `sum (x - x_zp) w + bias = sum x w + b_<i>`; a padded tap, which the reference skips (it reads
  `x_zp`, contributing 0), contributes `x_zp * w` in the folded form, and the kernels add exactly
  that (`acc += x_zp * (sum of w over padded taps)`). `fold_bias` refuses a layer where
  `|b_<i>| + K * 128 * 128` exceeds int32, which bounds every partial sum the kernels form.
  `mg_fc_s8` and `mg_conv1x1_nhwc_s8` have no padding and take no `x_zp`.
* **Kernel choice** (`int8ops.conv_kernel`, shared with `int8ops.load_c()`):

  | shape | kernel | inner loop |
  |---|---|---|
  | `groups == 1`, 1x1, no pad (any stride) | `mg_conv1x1_nhwc_s8` | dot over C, two output channels per pass over the pixel |
  | `groups == C == O` (depthwise, multiplier 1) | `mg_dwconv2d_nhwc_s8` | channel-outer (weights, bias, mult/shift hoisted); interior pixels unchecked, 3x3 fully unrolled; border pixels add `x_zp * w` for padded taps |
  | anything else | `mg_conv2d_nhwc_s8` | in-bounds tap range computed once per pixel (no per-tap checks); a `groups == 1` interior pixel is `KH` contiguous row dot products (`KW*C` long), two output channels at a time; border pixels and grouped convs one channel at a time |

  Only the kernels a model calls are pasted into `model.c`. Every kernel is checked against the
  unfolded Python reference `int8ops.conv2d_nhwc_s8` in `tests/test_int8_kernels.py`, the general
  kernel also forced onto the 1x1 and depthwise shapes. The Python mirror (and `sim.py`) keep the
  unfolded formula on purpose: they are the spec the folded C is proven equal to.

## Buffers, aliasing, planning
- One planner `Buffer` per activation, size = element count (int8), `first_use` = producer node
  index (graph input → 0), `last_use` = max consumer index (graph output → `len(nodes)`).
- `reshape`/`flatten` are aliases: the output shares the input's buffer (lifetimes merged, no
  code emitted). A graph output that aliases the graph input is rejected.
- The graph input and output are **not** in the arena: kernels read `input` and write `output`
  directly, so no memcpy and `MODEL_ARENA_BYTES == plan.peak` over intermediates only.
- `transpose (0,3,1,2)` (NHWC→NCHW) reuses `mg_transpose_nchw_to_nhwc_s8` with dims
  `(N, H*W, C, 1)`: both perms are the same `[N][A][B] → [N][B][A]` 2-D transpose.
- `plan_graph(graph)` exposes `(buffers, plan, ptr)` for tests/diagrams; `build_buffers(graph)`
  gives the raw buffers + alias map.

## Host bit-exactness (`hosttest.py`)
`compile_and_load(files, workdir)` builds with
`cc -O2 -std=c99 -Wall -Wextra -pedantic -Werror -fPIC -shared model.c` and returns a ctypes lib;
`run_c(lib, x)` runs one inference; `verify(graph, inputs, sim_fn)` counts inputs whose C output
differs byte-for-byte from `sim_fn(graph, x)`; `write_bitexact_csv(model, n, mismatches)` appends
to `results/host_bitexact.csv` (schema in `results/schema.md`).

## Regenerate
```python
from mcugrad.codegen import emit, emit_testset
files = emit(graph_int8, model_name="lenet5")
files.update(emit_testset(images, labels, 1000))
for name, text in files.items():
    open(f"firmware/generated/{name}", "w").write(text)
```
Tests: `python -m pytest -q tests/test_codegen.py`.
