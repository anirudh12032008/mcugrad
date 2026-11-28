"""Emit a self-contained CUDA ``model.cu`` from an fp32 or int8 IR graph (docs/gpu-backend.md).

One ``__global__`` kernel launch per executed IR node, kernels from ``kernels.cuh`` (pasted in),
activations in one device arena planned by ``mcugrad.planner`` (the same buffers and lifetimes as
the C backend, ``codegen.emit.build_buffers``), all weights and per-node constants in one device
weight buffer uploaded once by ``model_init``. Stdlib only.
"""
from __future__ import annotations

import math
import os
from array import array

from ...ir.interp import _channel_axis, _strides
from ...ir.nodes import Graph, Node, prod
from ...planner import Buffer, Plan
from ...planner import plan as plan_buffers
from ...quant.int8ops import check_shift
from ..emit import ALIAS_OPS, build_buffers

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.cuh")
ALIGN = 256  # device arena / weight offsets; model_init asserts the base pointers too
# G6 optimisations (docs/gpu-backend.md §7), each off by default so "before" is the baseline:
#   graph  -- capture the whole launch sequence once as a CUDA Graph, replay it per inference
#   cblock -- conv threads compute 4 output channels each (input loads reused 4x)
#   dp4a   -- int8 conv inner loop as packed 4-byte dot products
OPTS = frozenset({"graph", "cblock", "dp4a"})


class _Blob:
    """All constants in one byte buffer, each entry ALIGN-aligned. -> offsets."""

    def __init__(self):
        self.data = bytearray()
        self.cache: dict[str, int] = {}

    def add(self, arr: array, key: str | None = None) -> int:
        if key is not None and key in self.cache:
            return self.cache[key]
        self.data += bytes(-len(self.data) % ALIGN)
        off = len(self.data)
        self.data += arr.tobytes()  # native byte order: little-endian on x86/ARM hosts and GPUs
        if key is not None:
            self.cache[key] = off
        return off


def is_int8(g: Graph) -> bool:
    return g.values[g.inputs[0]].dtype == "i8"


def plan_device(g: Graph, strategy: str = "hill_climb") -> tuple[list[Buffer], Plan, dict[str, str]]:
    """Device arena plan: the C backend's buffers (graph I/O outside the arena, reshape/flatten
    aliased) scaled to element bytes, ALIGN-aligned. -> (buffers, plan, value -> buffer root)."""
    esize = 1 if is_int8(g) else 4
    bufs, root = build_buffers(g)
    bufs = [Buffer(b.name, b.size * esize, b.first_use, b.last_use) for b in bufs]
    p = plan_buffers(bufs, strategy, ALIGN) if bufs else Plan(alignment=ALIGN)
    return bufs, p, root


def _nd(**kw) -> str:
    """mg_nd_p initializer; every field a rank-4 list (left-padded by the caller)."""
    f = [kw.get(k, [0, 0, 0, 0]) for k in ("os", "sa", "sb", "lo", "is_")]
    return "mg_nd_p{" + ", ".join("{" + ", ".join(str(int(v)) for v in a) + "}" for a in f) + "}"


def _pad4(xs, fill) -> list:
    if len(xs) > 4:
        raise ValueError(f"rank {len(xs)} > 4 not supported")
    return [fill] * (4 - len(xs)) + list(xs)


def _bstrides(shape, out_rank):
    sh = (1,) * (out_rank - len(shape)) + tuple(shape)
    return [0 if d == 1 else s for d, s in zip(sh, _strides(sh))]


def _shift_ok(n: Node) -> None:
    for k, v in n.attrs.items():
        if k.endswith("shift") and k != "left_shift":
            for s in v if isinstance(v, (list, tuple, array)) else [v]:
                check_shift(s)


def _emit_node(g: Graph, n: Node, ptr, blob: _Blob, q8: bool, opts=frozenset()) -> tuple[str, str, int]:
    """-> (kernel name, comma-separated kernel arguments, total threads)."""
    a, op = n.attrs, n.op
    x, y = n.inputs[0], n.outputs[0]
    xs, ys = g.values[x].shape, g.values[y].shape
    T = "int8_t" if q8 else "float"
    Y = f"({T} *)({ptr(y)})"
    rq = (f"mg_rq_p{{{a.get('x_zp', 0)}, {a.get('y_zp', 0)}, {a.get('act_min', -128)}, {a.get('act_max', 127)}}}"
          if q8 else "")

    def wconst(name, ctype):
        return f"(const {ctype} *)(mg_w + {blob.add(g.consts[name].data, name)})"

    def operand(name):  # a second operand may be an activation or a const tensor
        return wconst(name, T) if name in g.consts else f"(const {T} *)({ptr(name)})"

    X = operand(x)  # a const first operand only occurs when fold_const did not run

    def i32(vals):
        return f"(const int32_t *)(mg_w + {blob.add(array('i', [int(v) for v in vals]))})"

    def f32(vals):
        return f"(const float *)(mg_w + {blob.add(array('f', vals))})"

    if op in ("conv2d", "conv2d_fused"):
        if a.get("layout", "NCHW") != "NHWC" or a.get("weight_layout", "OIHW") != "OHWI":
            raise ValueError(f"{y}: CUDA conv expects NHWC/OHWI (run passes.optimize)")
        N, H, Wd, C = xs
        O, KH, KW, _ = g.consts[n.inputs[1]].shape
        G = a.get("groups", 1)
        _, OH, OW, _ = ys
        sh, sw = a.get("stride", (1, 1))
        ph, pw = a.get("pad", (0, 0))
        p = f"mg_conv_p{{{N}, {H}, {Wd}, {C}, {O}, {KH}, {KW}, {sh}, {sw}, {ph}, {pw}, {G}, {OH}, {OW}}}"
        dw = G == C and C > 1
        c4 = "cblock" in opts and not dw and (O // G) % 4 == 0
        total = N * OH * OW * (O // 4 if c4 else O)
        if q8:
            # dp4a needs every 4-byte group aligned: channel offsets and group width multiples of 4
            v4 = "dp4a" in opts and not dw and (C // G) % 4 == 0 and C % 4 == 0
            k = "k_dwconv_s8" if dw else "k_conv_s8_c4" if c4 else "k_conv_s8_v4" if v4 else "k_conv_s8"
            args = (f"{X}, {wconst(n.inputs[1], 'int8_t')}, {wconst(n.inputs[2], 'int32_t')}, {Y}, {p}, "
                    f"{i32(a['out_mult'])}, {i32(a['out_shift'])}, {rq}" + (f", {int(v4)}" if c4 else ""))
        else:
            k = "k_dwconv_f32" if dw else "k_conv_f32_c4" if c4 else "k_conv_f32"
            b = wconst(n.inputs[2], "float") if a.get("has_bias") else "(const float *)0"
            args = f"{X}, {wconst(n.inputs[1], 'float')}, {b}, {Y}, {p}, {int(bool(a.get('has_relu')))}"
        return k, args, total
    if op in ("matmul", "matmul_fused"):
        N, K = xs
        M = g.consts[n.inputs[1]].shape[1]
        if q8:
            args = (f"{X}, {wconst(n.inputs[1], 'int8_t')}, {wconst(n.inputs[2], 'int32_t')}, {Y}, "
                    f"{N}, {K}, {M}, {i32(a['out_mult'])}, {i32(a['out_shift'])}, {rq}")
            return "k_fc_s8", args, N * M
        b = wconst(n.inputs[2], "float") if a.get("has_bias") else "(const float *)0"
        args = f"{X}, {wconst(n.inputs[1], 'float')}, {b}, {Y}, {N}, {K}, {M}, {int(bool(a.get('has_relu')))}"
        return "k_fc_f32", args, N * M
    if op in ("maxpool2d", "avgpool2d"):
        if len(xs) != 4 or (not q8 and a.get("layout", "NCHW") != "NHWC"):
            raise ValueError(f"{y}: CUDA pool expects NHWC")
        N, H, Wd, C = xs
        _, OH, OW, _ = ys
        kh, kw = a["kernel"]
        sh, sw = a.get("stride", a["kernel"])
        ph, pw = a.get("pad", (0, 0))
        p = f"mg_pool_p{{{N}, {H}, {Wd}, {C}, {kh}, {kw}, {sh}, {sw}, {ph}, {pw}, {OH}, {OW}}}"
        return "k_pool_s8" if q8 else "k_pool_f32", f"{X}, {Y}, {p}, {int(op == 'maxpool2d')}", N * OH * OW * C
    if op == "affine":  # int8 only
        args = (f"{X}, {wconst(n.inputs[1], 'int32_t')}, {Y}, {prod(ys)}, {ys[-1]}, "
                f"{i32(a['out_mult'])}, {i32(a['out_shift'])}, {rq}")
        return "k_affine_s8", args, prod(ys)
    if op == "bias_add":
        axis = a.get("axis", 1) % len(xs)
        args = f"{X}, {wconst(n.inputs[1], 'float')}, {Y}, {prod(xs)}, {prod(xs[axis + 1:])}, {xs[axis]}"
        return "k_bias_add_f32", args, prod(xs)
    if op == "batchnorm":
        axis = _channel_axis(xs, g.values[x].layout)
        gm, bt, mu, var = (g.consts[i].data for i in n.inputs[1:])
        s = [gv / math.sqrt(v + a.get("eps", 1e-5)) for gv, v in zip(gm, var)]
        args = f"{X}, {f32(mu)}, {f32(s)}, {f32(bt)}, {Y}, {prod(xs)}, {prod(xs[axis + 1:])}, {xs[axis]}"
        return "k_batchnorm_f32", args, prod(xs)
    if op in ("relu", "relu6"):
        return "k_relu_f32", f"{X}, {Y}, {prod(xs)}, {'6.0f' if op == 'relu6' else '-1.0f'}", prod(xs)
    if op in ("add", "mul"):
        x2 = n.inputs[1]
        x2s = g.values[x2].shape
        if q8:
            if op != "add" or tuple(x2s) != tuple(xs):
                raise ValueError(f"{y}: int8 {op} needs add with equal shapes")
            args = (f"{X}, {operand(x2)}, {Y}, {prod(ys)}, "
                    f"{a['x1_zp']}, {int(a['x1_mult'])}, {a['x1_shift']}, {a['x2_zp']}, {int(a['x2_mult'])}, "
                    f"{a['x2_shift']}, {int(a['out_mult'])}, {a['out_shift']}, {rq}")
            return "k_add_s8", args, prod(ys)
        r = len(ys)
        p = _nd(os=_pad4(ys, 1), sa=_pad4(_bstrides(xs, r), 0), sb=_pad4(_bstrides(x2s, r), 0))
        args = f"{X}, {operand(x2)}, {Y}, {p}, {int(op == 'mul')}, {int(bool(a.get('has_relu')))}"
        return "k_binary_f32", args, prod(ys)
    if op == "pad":
        v = a.get("value", 0)
        val = f"(mg_w + {blob.add(array('b', [int(v)]) if q8 else array('f', [float(v)]))})"
        p = _nd(os=_pad4(ys, 1), sa=_pad4(_strides(xs), 0), lo=_pad4(a["before"], 0), is_=_pad4(xs, 1))
        return "k_pad", f"{X}, {Y}, {p}, {1 if q8 else 4}, {val}", prod(ys)
    if op == "transpose":
        st = _strides(xs)
        p = _nd(os=_pad4(ys, 1), sa=_pad4([st[q] for q in a["perm"]], 0))
        return "k_transpose", f"{X}, {Y}, {p}, {1 if q8 else 4}", prod(ys)
    if op == "softmax":
        axis = a.get("axis", -1) % len(xs)
        if q8:
            if axis != len(xs) - 1:
                raise ValueError(f"{y}: int8 softmax only on the last axis")
            rows = prod(xs[:-1])
            return "k_softmax_s8", f"{X}, {i32(a['exp_lut'])}, {Y}, {rows}, {xs[-1]}", rows
        outer, inner = prod(xs[:axis]), prod(xs[axis + 1:])
        return "k_softmax_f32", f"{X}, {Y}, {outer}, {xs[axis]}, {inner}", outer * inner
    raise ValueError(f"cuda codegen: unsupported op {op!r}")


def emit_cuda(g: Graph, model_name: str = "model", plan_strategy: str = "hill_climb",
              opts=frozenset()) -> dict[str, str]:
    """-> {"model.cu": source}. `opts` is a subset of OPTS. Raises on an op/shape the backend
    does not support."""
    opts = frozenset(opts)
    if opts - OPTS:
        raise ValueError(f"unknown opts {sorted(opts - OPTS)}; choose from {sorted(OPTS)}")
    if len(g.inputs) != 1 or len(g.outputs) != 1:
        raise ValueError("cuda codegen expects exactly one graph input and one output")
    q8 = is_int8(g)
    esize = 1 if q8 else 4
    _, p, root = plan_device(g, plan_strategy)
    in_root, out_root = root[g.inputs[0]], root[g.outputs[0]]

    def ptr(name):
        r = root[name]
        return "mg_in" if r == in_root else "mg_out" if r == out_root else f"mg_arena + {p.offsets[r]}"

    blob = _Blob()
    launches, names = [], []
    for n in g.nodes:
        if n.op in ALIAS_OPS:
            continue
        if q8:
            _shift_ok(n)
        k, args, total = _emit_node(g, n, ptr, blob, q8, opts)
        launches.append(f"    /* {n.outputs[0]} = {n.op}({', '.join(n.inputs)}) */\n"
                        f"    MG_OP_BEGIN({len(names)});\n    MG_LAUNCH({k}, {total}, {args});")
        names.append(f"{n.op}:{n.outputs[0]}")
    if not blob.data:
        blob.add(array("b", [0]))
    with open(KERNELS) as f:
        kernels = f.read()
    in_bytes = prod(g.values[g.inputs[0]].shape) * esize
    out_bytes = prod(g.values[g.outputs[0]].shape) * esize
    rows = [", ".join(str(b) for b in blob.data[i:i + 32]) for i in range(0, len(blob.data), 32)]
    wbytes = ",\n    ".join(rows)
    op_names = "".join(f'"{s}", ' for s in names)
    body = "\n".join(launches)
    tmpl = _TEMPLATE
    for key, val in (("@KERNELS@", kernels), ("@NAME@", model_name), ("@KIND@", "int8" if q8 else "fp32"),
                     ("@IN@", str(in_bytes)), ("@OUT@", str(out_bytes)), ("@ARENA@", str(p.peak)),
                     ("@WBYTES@", str(len(blob.data))), ("@NOPS@", str(len(names))), ("@WBLOB@", wbytes),
                     ("@OPNAMES@", op_names), ("@LAUNCHES@", body), ("@ALIGN@", str(ALIGN)),
                     ("@OPTS@", ",".join(sorted(opts)) or "none"),
                     ("@GRAPH@", "#define MG_CUDA_GRAPH 1" if "graph" in opts else "")):
        tmpl = tmpl.replace(key, val)
    return {"model.cu": tmpl}


_TEMPLATE = r"""/* Generated by mcugrad.codegen.cuda -- do not edit. Model: @NAME@ (@KIND@), opts: @OPTS@.
 * Build: nvcc -O3 -arch=sm_XX -shared -Xcompiler -fPIC model.cu   (GPU)
 *        c++ -O2 -x c++ -shared -fPIC model.cu                     (host shim, same kernels as loops) */
@GRAPH@
@KERNELS@
#define MODEL_INPUT_BYTES  @IN@
#define MODEL_OUTPUT_BYTES @OUT@
#define MODEL_ARENA_BYTES  @ARENA@
#define MODEL_WEIGHT_BYTES @WBYTES@
#define MODEL_NUM_OPS      @NOPS@

static const unsigned char mg_wblob[MODEL_WEIGHT_BYTES] = {
    @WBLOB@
};
static const char *mg_op_names[MODEL_NUM_OPS + 1] = { @OPNAMES@0 };
static unsigned char *mg_w, *mg_arena, *mg_in, *mg_out;

/* ---- per-op profiling (-DMG_PROFILE): an event before every launch and one after the last ---- */
#if defined(MG_PROFILE) && defined(__CUDACC__)
static cudaEvent_t mg_ev[MODEL_NUM_OPS + 1];
#define MG_OP_BEGIN(k) cudaEventRecord(mg_ev[k], mg_stream)
#define MG_OP_END() cudaEventRecord(mg_ev[MODEL_NUM_OPS], mg_stream)
#elif defined(MG_PROFILE)
static double mg_t[MODEL_NUM_OPS + 1];
#define MG_OP_BEGIN(k) (mg_t[k] = mg_now_ms())
#define MG_OP_END() (mg_t[MODEL_NUM_OPS] = mg_now_ms())
#else
#define MG_OP_BEGIN(k) ((void)0)
#define MG_OP_END() ((void)0)
#endif

static int mg_enqueue_kernels(void)
{
@LAUNCHES@
    MG_OP_END();
    return mg_last_error();
}

/* ---- opt "graph": capture the launch sequence once (cudaStreamBeginCapture ... EndCapture),
 * instantiate it, and replay it with one cudaGraphLaunch per inference. Profiling and the host
 * shim always use the plain launches. */
#if defined(MG_CUDA_GRAPH) && defined(__CUDACC__) && !defined(MG_PROFILE)
static cudaGraphExec_t mg_exec;
static int mg_graph_init(void)
{
    cudaGraph_t gr;
    MG_TRY(cudaStreamBeginCapture(mg_stream, cudaStreamCaptureModeGlobal));
    const int rc = mg_enqueue_kernels();
    const cudaError_t e = cudaStreamEndCapture(mg_stream, &gr);
    if (rc) return rc;
    MG_TRY(e);
    MG_TRY(cudaGraphInstantiate(&mg_exec, gr, 0));
    MG_TRY(cudaGraphDestroy(gr));
    return 0;
}
static void mg_graph_free(void) { if (mg_exec) cudaGraphExecDestroy(mg_exec); mg_exec = 0; }
static int mg_enqueue(void) { MG_TRY(cudaGraphLaunch(mg_exec, mg_stream)); return 0; }
#else
static int mg_graph_init(void) { return 0; }
static void mg_graph_free(void) {}
static int mg_enqueue(void) { return mg_enqueue_kernels(); }
#endif

extern "C" {
long model_input_bytes(void) { return MODEL_INPUT_BYTES; }
long model_output_bytes(void) { return MODEL_OUTPUT_BYTES; }
long model_arena_bytes(void) { return MODEL_ARENA_BYTES; }
long model_weight_bytes(void) { return MODEL_WEIGHT_BYTES; }
int model_num_ops(void) { return MODEL_NUM_OPS; }
const char *model_op_name(int k) { return (k >= 0 && k < MODEL_NUM_OPS) ? mg_op_names[k] : 0; }
int model_is_cuda(void)
{
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}

void model_free(void)
{
    mg_graph_free();
    mg_dev_free(mg_w); mg_dev_free(mg_arena); mg_dev_free(mg_in); mg_dev_free(mg_out);
    mg_w = mg_arena = mg_in = mg_out = 0;
    mg_stream_free();
}

int model_init(void)
{
    MG_TRY(mg_stream_init());
    MG_TRY(mg_dev_alloc((void **)&mg_w, MODEL_WEIGHT_BYTES));
    MG_TRY(mg_dev_alloc((void **)&mg_arena, MODEL_ARENA_BYTES));
    MG_TRY(mg_dev_alloc((void **)&mg_in, MODEL_INPUT_BYTES));
    MG_TRY(mg_dev_alloc((void **)&mg_out, MODEL_OUTPUT_BYTES));
#ifdef __CUDACC__
    /* offsets inside the arena / weight buffer are @ALIGN@-aligned; the bases must be too
     * (the cudaMalloc docs promise only "suitably aligned for any kind of variable") */
    if ((uintptr_t)mg_w % @ALIGN@ || (uintptr_t)mg_arena % @ALIGN@) return -1;
#endif
#if defined(MG_PROFILE) && defined(__CUDACC__)
    for (int k = 0; k <= MODEL_NUM_OPS; ++k) MG_TRY(cudaEventCreate(&mg_ev[k]));
#endif
    MG_TRY(mg_h2d(mg_w, mg_wblob, MODEL_WEIGHT_BYTES));
    MG_TRY(mg_sync());
    return mg_graph_init();
}

/* one inference: copy in, every kernel, copy out, wait */
int model_run(const void *in, void *out)
{
    MG_TRY(mg_h2d(mg_in, in, MODEL_INPUT_BYTES));
    MG_TRY(mg_enqueue());
    MG_TRY(mg_d2h(out, mg_out, MODEL_OUTPUT_BYTES));
    return mg_sync();
}

/* Timing (docs/gpu-backend.md section 6): `warmup` untimed inferences, then `repeats` timed
 * windows of `iters` back-to-back inferences each; ms[r] = window r in milliseconds.
 * with_copies = 1 adds the H2D input copy and D2H output copy to every inference.
 * GPU: cudaEventRecord around the window, cudaEventSynchronize(end) before
 * cudaEventElapsedTime (which does not wait). Host shim: CLOCK_MONOTONIC. */
static int mg_one(int with_copies, const void *in, void *out)
{
    if (with_copies) MG_TRY(mg_h2d(mg_in, in, MODEL_INPUT_BYTES));
    MG_TRY(mg_enqueue());
    if (with_copies) MG_TRY(mg_d2h(out, mg_out, MODEL_OUTPUT_BYTES));
    return 0;
}

int model_time(int warmup, int iters, int repeats, int with_copies, const void *in, void *out, float *ms)
{
    for (int k = 0; k < warmup; ++k) MG_TRY(mg_one(with_copies, in, out));
    MG_TRY(mg_sync());
#ifdef __CUDACC__
    cudaEvent_t a, b;
    MG_TRY(cudaEventCreate(&a));
    MG_TRY(cudaEventCreate(&b));
    for (int r = 0; r < repeats; ++r) {
        MG_TRY(cudaEventRecord(a, mg_stream));
        for (int k = 0; k < iters; ++k) MG_TRY(mg_one(with_copies, in, out));
        MG_TRY(cudaEventRecord(b, mg_stream));
        MG_TRY(cudaEventSynchronize(b));
        MG_TRY(cudaEventElapsedTime(&ms[r], a, b));
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
#else
    for (int r = 0; r < repeats; ++r) {
        const double t0 = mg_now_ms();
        for (int k = 0; k < iters; ++k) MG_TRY(mg_one(with_copies, in, out));
        ms[r] = (float)(mg_now_ms() - t0);
    }
#endif
    return 0;
}

/* Per-op times of one inference (needs -DMG_PROFILE): ms[k] for op k, after `warmup` runs. */
int model_profile(int warmup, float *ms)
{
#ifdef MG_PROFILE
    for (int k = 0; k < warmup; ++k) MG_TRY(mg_enqueue());
    MG_TRY(mg_sync());
    MG_TRY(mg_enqueue());
    MG_TRY(mg_sync());
    for (int k = 0; k < MODEL_NUM_OPS; ++k) {
#ifdef __CUDACC__
        MG_TRY(cudaEventElapsedTime(&ms[k], mg_ev[k], mg_ev[k + 1]));
#else
        ms[k] = (float)(mg_t[k + 1] - mg_t[k]);
#endif
    }
    return 0;
#else
    (void)warmup; (void)ms;
    return -2;
#endif
}
} /* extern "C" */
"""
