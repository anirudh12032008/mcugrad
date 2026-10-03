# mcugrad IR op set

Graph = SSA DAG. `Value(name, shape, dtype, layout)` with `layout ∈ {"NCHW","NHWC",None}` (only
meaningful on 4-D activations; consts and non-4-D values carry `None`). `Node(op, inputs, outputs,
attrs)`; `graph.nodes` is kept topological. Every const name also has a `Value`. Shapes are
computed by `infer_shapes(graph)`; `interp.run` is the fp32 reference semantics for every op below.

| op | inputs | attrs | output shape / notes |
|---|---|---|---|
| `conv2d` | x, w | `stride=(sh,sw)`, `pad=(ph,pw)` (symmetric zero pad), `groups`, `layout` (of x/out), `weight_layout` `"OIHW"`\|`"OHWI"` | `OH=(H+2ph-kh)//sh+1`. w is `[O, C/groups, kh, kw]` (OIHW) or `[O, kh, kw, C/groups]` (OHWI). Depthwise = `groups==C`. |
| `conv2d_fused` | x, w, [b] | conv2d attrs + `has_bias`, `has_relu` | Produced by `fuse`. `relu(conv(x,w)+b)` per flags; b is `[O]`. |
| `bias_add` | x, b | `axis` | x + b broadcast along `axis` (channel axis: 1 for NCHW/2-D, 3 for NHWC). |
| `batchnorm` | x, gamma, beta, mean, var | `eps` | Inference BN: `(x-mean)/sqrt(var+eps)*gamma+beta`. Channel axis is taken from x's `Value.layout` (3 if NHWC else 1). |
| `relu`, `relu6` | x | – | same shape |
| `maxpool2d`, `avgpool2d` | x | `kernel=(kh,kw)`, `stride` (default = kernel), `pad`, `layout` | Same formula as conv. avgpool divides by `kh*kw` (count_include_pad); maxpool pads with -inf. |
| `matmul` | x `[N,K]`, w `[K,M]` | – | `[N,M]` |
| `matmul_fused` | x, w, [b] | `has_bias`, `has_relu` | Produced by `fuse`; b is `[M]`. |
| `add`, `mul` | a, b | `has_relu` (add only, from `fuse`) | numpy broadcasting; layout = first input that has one. |
| `reshape` | x | `shape` (one `-1` allowed) | row-major reinterpretation; a 4-D result keeps the layout its `Value` was authored with (as `transpose`), else `None`. |
| `flatten` | x | – | `[N, prod(rest)]` in x's element order; layout `None`. |
| `transpose` | x | `perm` | `out[i] = x[perm[i]]` dims. Output layout is whatever its `Value` says (passes set it). |
| `pad` | x | `before`, `after` (per dim), `value` (default 0) | keeps layout |
| `softmax` | x | `axis` | same shape |

Data: consts are flat `array.array` (`'f'` for f32; `'b'`/`'i'` reserved for int8/int32),
row-major in the declared shape. JSON serialization base64-encodes `tobytes()` in native byte order.

## Passes (`mcugrad.ir.passes`, each `run(graph) -> graph`, in place)

`PIPELINE = [fold_const, fold_bn, fuse, layout, dce]`; `optimize(graph, passes=None)`.

- **fold_const** – evaluates `reshape/flatten/transpose/add/mul/pad` nodes whose inputs are all
  consts via the interpreter and replaces them with consts. conv/matmul on consts are left alone.
- **fold_bn** – `conv2d|matmul → [bias_add] → batchnorm` (single-user chain, bn params const):
  `w' = w·γ/√(var+ε)` per output channel (O is the outer dim for both OIHW and OHWI; the inner
  dim M for matmul), `b' = β + (b − mean)·γ/√(var+ε)`. The bn node becomes / is merged into a
  `bias_add`. **Not bit-exact**: fp32 rounding order changes (tests use 1e-5).
- **fuse** – `conv2d|matmul → [bias_add(const b, channel axis)] → [relu]` single-user chain with at
  least one follower → `conv2d_fused` / `matmul_fused` with `has_bias`/`has_relu` flags. A residual
  `add → relu` (single user) becomes `add{has_relu}`, clamped by the add kernel's `act_min`. The fused
  node keeps the chain's last output name. A bare conv/matmul without followers is left as is.
- **dce** – drops nodes not reachable from `graph.outputs` and consts nobody reads.
- **layout** – normalizes all 4-D activations to NHWC: conv/pool `layout` attrs → NHWC, OIHW
  weights transposed to OHWI consts, `bias_add`/`softmax` `axis` and `pad` `before/after` remapped,
  4-D const operands of `add/mul` transposed. A `transpose(0,2,3,1)` is inserted on NCHW graph
  inputs (and any other non-NHWC 4-D value feeding a converted op). Because `flatten`/`reshape`/
  `transpose` depend on element order, a `transpose(0,3,1,2)` back to NCHW is inserted immediately
  before them (and before 4-D graph outputs) whenever the value was authored in NCHW, so the graph
  computes exactly the same function. Those re-transposed values are the only 4-D activations that
  stay NCHW after the pass. Values authored as NHWC are left untouched.
