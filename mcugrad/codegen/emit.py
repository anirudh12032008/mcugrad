"""Emit a self-contained C99 ``model.c`` / ``model.h`` (and ``testset.c/.h``) from an INT8 IR graph.

Consumes the INT8 IR (see CODEGEN.md for the schema) plus a memory plan from ``mcugrad.planner``.
Stdlib only. The int8 kernels in ``kernels/mg_int8.{h,c}`` are pasted into ``model.c`` at emit time
so the output is one translation unit with no external dependencies beyond ``<stdint.h>``.
"""
from __future__ import annotations

import os
import re
from array import array

from ..ir.nodes import Graph, Node, prod
from ..planner import Buffer, Plan
from ..planner import plan as plan_buffers
from ..quant.int8ops import check_shift, conv_kernel, fold_bias

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
ALIAS_OPS = ("reshape", "flatten")  # output shares the input buffer, no code emitted
INT32_MIN = -(1 << 31)


# ---------------------------------------------------------------- graph -> buffers -> plan
def _quant(g: Graph, name: str) -> tuple[int, float]:
    q = getattr(g.values[name], "quant", None)
    if not q:
        return 0, 1.0
    return int(q["zero_point"][0]), float(q["scale"][0])


def _canonical(g: Graph) -> dict[str, str]:
    """value name -> name of the buffer it lives in (root of the reshape/flatten alias chain)."""
    root = {name: name for name in g.values if name not in g.consts}
    for n in g.nodes:
        if n.op in ALIAS_OPS:
            root[n.outputs[0]] = root[n.inputs[0]]
    return root


def build_buffers(g: Graph) -> tuple[list[Buffer], dict[str, str]]:
    """Planner Buffers for every arena-resident activation, plus the value->buffer alias map.

    Graph inputs/outputs (and everything aliasing them) are not in the arena: the emitted
    ``model_run`` reads ``input`` and writes ``output`` directly.
    """
    root = _canonical(g)
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for name in g.inputs:
        first[root[name]] = 0
    for i, n in enumerate(g.nodes):
        for o in n.outputs:
            first.setdefault(root[o], i)
        for x in n.inputs:
            if x in root:
                last[root[x]] = max(last.get(root[x], i), i)
    for name in g.outputs:
        last[root[name]] = len(g.nodes)
    io_roots = {root[v] for v in g.inputs} | {root[v] for v in g.outputs}
    if {root[v] for v in g.inputs} & {root[v] for v in g.outputs}:
        raise ValueError("a graph output aliases a graph input; insert a copy op")
    sizes = {name: prod(g.values[name].shape) for name in root.values()}
    bufs = [Buffer(b, sizes[b], first[b], last.get(b, first[b])) for b in first if b not in io_roots]
    return bufs, root


def plan_graph(g: Graph, strategy: str = "hill_climb", alignment: int = 16) -> tuple[list[Buffer], Plan, dict[str, str]]:
    """-> (buffers, plan, ptr) where ptr maps every activation value name to its C pointer expression."""
    bufs, root = build_buffers(g)
    p = plan_buffers(bufs, strategy, alignment) if bufs else Plan(alignment=alignment)
    ptr = {}
    in_roots = {root[v] for v in g.inputs}
    out_roots = {root[v] for v in g.outputs}
    for name, r in root.items():
        if r in in_roots:
            ptr[name] = "input"
        elif r in out_roots:
            ptr[name] = "output"
        else:
            ptr[name] = f"mg_arena + {p.offsets[r]}"
    return bufs, p, ptr


# ---------------------------------------------------------------- C formatting helpers
def _c_int(v: int) -> str:
    return "(-2147483647-1)" if v == INT32_MIN else str(int(v))


def _c_array(ctype: str, name: str, data, per_line: int = 16) -> str:
    vals = [_c_int(v) for v in data]
    lines = [", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line)]
    body = ",\n    ".join(lines)
    return f"static const {ctype} {name}[{len(vals)}] = {{\n    {body}\n}};\n"


def _c_float(v: float) -> str:
    return f"{float(v)!r}f"


# ---------------------------------------------------------------- kernel source inlining
def _kernel_sources() -> tuple[str, dict[str, str]]:
    """-> (header text without prototypes, {function name: static definition})."""
    with open(os.path.join(_KDIR, "mg_int8.h")) as f:
        hdr = f.read().splitlines()
    with open(os.path.join(_KDIR, "mg_int8.c")) as f:
        src = f.read().splitlines()
    out, skipping = [], False
    for line in hdr:
        if not skipping and re.match(r"^(void|int32_t) mg_\w+\(", line):
            skipping = True
        if skipping:
            if line.rstrip().endswith(";"):
                skipping = False
            continue
        out.append(line)
    funcs: dict[str, str] = {}
    cur, name = [], None
    for line in src:
        if line.startswith("#include"):
            continue
        m = re.match(r"^(void|int32_t) (mg_\w+)\(", line)
        if m:
            name, cur = m.group(2), ["static " + line]
            continue
        if name:
            cur.append(line)
            if line.startswith("}"):
                funcs[name] = "\n".join(cur) + "\n"
                name = None
    return "\n".join(out) + "\n", funcs


_HELPER = re.compile(r"(?:/\*[^\n]*\*/\n)?static inline [^\n]*?\b(mg_\w+)\(.*?\n}\n", re.S)


def _used_helpers_only(hdr: str, code: str) -> str:
    """Drop the header's ``static inline`` helpers that nothing in ``code`` calls (transitively).

    clang's -Wunused-function fires on unused static functions defined in the .c file itself
    (the header is pasted into model.c), so a model without the general conv kernel -- the only
    user of mg_sum_s8 -- failed -Werror (results/notes/fuzz_codegen.md). Any model that uses
    mg_conv2d_nhwc_s8 needs every helper, so its model.c is unchanged.
    """
    helpers = {m.group(1): m.group(0) for m in _HELPER.finditer(hdr)}
    need: set[str] = set()
    todo = [code]
    while todo:
        for name in re.findall(r"\bmg_\w+\b", todo.pop()):
            if name in helpers and name not in need:
                need.add(name)
                todo.append(helpers[name])
    return _HELPER.sub(lambda m: m.group(0) if m.group(1) in need else "", hdr)


# ---------------------------------------------------------------- per-node emission
def _nhwc(g: Graph, name: str) -> tuple[int, int, int, int]:
    s = g.values[name].shape
    if len(s) != 4:
        raise ValueError(f"{name}: expected 4-D NHWC, got {s}")
    return s


def _emit_node(g: Graph, i: int, n: Node, ptr: dict[str, str]) -> tuple[str, str, str]:
    """-> (const decls, call statement, kernel name)."""
    a, op = n.attrs, n.op
    x, y = n.inputs[0], n.outputs[0]
    amin, amax = a.get("act_min", -128), a.get("act_max", 127)
    decls = ""
    if op in ("conv2d", "conv2d_fused"):
        N, H, W, C = _nhwc(g, x)
        w = g.consts[n.inputs[1]]
        O, KH, KW, _ = w.shape
        sh, sw = a.get("stride", (1, 1))
        ph, pw = a.get("pad", (0, 0))
        groups = a.get("groups", 1)
        decls += _c_array("int8_t", f"w_{i}", w.data)
        # b_<i> is the zero-point-folded bias (int8ops.fold_bias; mg_int8.h "conv/fc")
        decls += _c_array("int32_t", f"b_{i}", fold_bias(w.data, g.consts[n.inputs[2]].data, a["x_zp"], O))
        decls += _c_array("int32_t", f"mult_{i}", a["out_mult"])
        decls += _c_array("int32_t", f"shift_{i}", a["out_shift"])
        rq = f"{a['y_zp']}, mult_{i}, shift_{i}, {amin}, {amax});"
        k = conv_kernel(KH, KW, ph, pw, groups, C, O)
        if k == "mg_conv1x1_nhwc_s8":
            call = f"{k}({ptr[x]}, {N}, {H}, {W}, {C}, w_{i}, {O}, b_{i}, {ptr[y]}, {sh}, {sw}, {rq}"
        elif k == "mg_dwconv2d_nhwc_s8":
            call = (f"{k}({ptr[x]}, {N}, {H}, {W}, {C}, w_{i}, {KH}, {KW}, b_{i}, {ptr[y]}, "
                    f"{sh}, {sw}, {ph}, {pw}, {a['x_zp']}, {rq}")
        else:
            call = (f"{k}({ptr[x]}, {N}, {H}, {W}, {C}, w_{i}, {O}, {KH}, {KW}, b_{i}, {ptr[y]}, "
                    f"{sh}, {sw}, {ph}, {pw}, {groups}, {a['x_zp']}, {rq}")
        return decls, call, k
    if op in ("matmul", "matmul_fused"):
        N, K = g.values[x].shape
        w = g.consts[n.inputs[1]]
        K2, M = w.shape
        if K2 != K:
            raise ValueError(f"{y}: matmul K mismatch {K} vs {K2}")
        wt = [w.data[k * M + m] for m in range(M) for k in range(K)]  # [K,M] -> [M,K]
        decls += _c_array("int8_t", f"w_{i}", wt)
        decls += _c_array("int32_t", f"b_{i}", fold_bias(wt, g.consts[n.inputs[2]].data, a["x_zp"], M))
        decls += _c_array("int32_t", f"mult_{i}", a["out_mult"])
        decls += _c_array("int32_t", f"shift_{i}", a["out_shift"])
        call = (f"mg_fc_s8({ptr[x]}, {N}, {K}, w_{i}, {M}, b_{i}, {ptr[y]}, {a['y_zp']}, "
                f"mult_{i}, shift_{i}, {amin}, {amax});")
        return decls, call, "mg_fc_s8"
    if op == "affine":   # unfused bias_add / relu: per-channel requant on the last axis
        s = g.values[y].shape
        decls += _c_array("int32_t", f"b_{i}", g.consts[n.inputs[1]].data)
        decls += _c_array("int32_t", f"mult_{i}", a["out_mult"])
        decls += _c_array("int32_t", f"shift_{i}", a["out_shift"])
        call = (f"mg_affine_s8({ptr[x]}, {prod(s)}, {s[-1]}, b_{i}, {ptr[y]}, "
                f"{a['x_zp']}, {a['y_zp']}, mult_{i}, shift_{i}, {amin}, {amax});")
        return decls, call, "mg_affine_s8"
    if op in ("maxpool2d", "avgpool2d"):
        N, H, W, C = _nhwc(g, x)
        kh, kw = a["kernel"]
        sh, sw = a.get("stride", a["kernel"])
        ph, pw = a.get("pad", (0, 0))
        fn = "mg_maxpool2d_nhwc_s8" if op == "maxpool2d" else "mg_avgpool2d_nhwc_s8"
        call = f"{fn}({ptr[x]}, {N}, {H}, {W}, {C}, {ptr[y]}, {kh}, {kw}, {sh}, {sw}, {ph}, {pw}, {amin}, {amax});"
        return decls, call, fn
    if op == "add":
        x2 = n.inputs[1]
        if g.values[x].shape != g.values[x2].shape:
            raise ValueError(f"{y}: int8 add needs equal shapes (no broadcast)")
        if a.get("left_shift", 20) != 20:
            raise ValueError(f"{y}: add left_shift must be 20")
        call = (f"mg_add_s8({prod(g.values[y].shape)}, {ptr[x]}, {a['x1_zp']}, {_c_int(a['x1_mult'])}, {a['x1_shift']}, "
                f"{ptr[x2]}, {a['x2_zp']}, {_c_int(a['x2_mult'])}, {a['x2_shift']}, {ptr[y]}, {a['y_zp']}, "
                f"{_c_int(a['out_mult'])}, {a['out_shift']}, {amin}, {amax});")
        return decls, call, "mg_add_s8"
    if op == "softmax":
        s = g.values[x].shape
        if a.get("axis", len(s) - 1) not in (-1, len(s) - 1):
            raise ValueError(f"{y}: softmax only on the last axis")
        decls += _c_array("int32_t", f"exp_lut_{i}", a["exp_lut"])
        call = f"mg_softmax_s8({ptr[x]}, {prod(s[:-1])}, {s[-1]}, exp_lut_{i}, {ptr[y]});"
        return decls, call, "mg_softmax_s8"
    if op == "pad":
        N, H, W, C = _nhwc(g, x)
        b, e = a["before"], a["after"]
        if b[0] or e[0] or b[3] or e[3]:
            raise ValueError(f"{y}: only spatial (H,W) padding is supported")
        call = f"mg_pad_s8({ptr[x]}, {N}, {H}, {W}, {C}, {ptr[y]}, {b[1]}, {e[1]}, {b[2]}, {e[2]}, {a.get('value', 0)});"
        return decls, call, "mg_pad_s8"
    if op == "transpose":
        perm = tuple(a["perm"])
        s = g.values[x].shape
        if perm == (0, 2, 3, 1):  # NCHW -> NHWC
            args = f"{s[0]}, {s[1]}, {s[2]}, {s[3]}"
        elif perm == (0, 3, 1, 2):  # NHWC -> NCHW == [N][HW][C] -> [N][C][HW], same 2-D transpose
            args = f"{s[0]}, {s[1] * s[2]}, {s[3]}, 1"
        else:
            raise ValueError(f"{y}: unsupported transpose perm {perm}")
        call = f"mg_transpose_nchw_to_nhwc_s8({ptr[x]}, {args}, {ptr[y]});"
        return decls, call, "mg_transpose_nchw_to_nhwc_s8"
    raise ValueError(f"codegen: unsupported op {op!r}")


# ---------------------------------------------------------------- public API
def emit(graph_int8: Graph, plan_strategy: str = "hill_climb", alignment: int = 16,
         model_name: str = "model", quant_name: str = "int8") -> dict[str, str]:
    """-> {"model.h": ..., "model.c": ...}."""
    g = graph_int8
    if len(g.inputs) != 1 or len(g.outputs) != 1:
        raise ValueError("codegen expects exactly one graph input and one output")
    _, p, ptr = plan_graph(g, plan_strategy, alignment)
    hdr_src, kfuncs = _kernel_sources()

    consts, ops, used = [], [], []
    for i, n in enumerate(g.nodes):
        if n.op in ALIAS_OPS:
            continue
        for k, v in n.attrs.items():  # every requant (mult, shift) the C will see; add's left_shift is fixed 20
            if k.endswith("shift") and k != "left_shift":
                for s in v if isinstance(v, (list, tuple, array)) else [v]:
                    try:
                        check_shift(s)
                    except ValueError as e:
                        raise ValueError(f"{n.outputs[0]} ({n.op}) {k}: {e}") from None
        decls, call, kname = _emit_node(g, i, n, ptr)
        if kname not in used:
            used.append(kname)
        if decls:
            consts.append(f"/* {n.op} -> {n.outputs[0]} */\n{decls}")
        ops.append((f"op_{i}_{n.op}", call, n))
    for k in used:
        if k not in kfuncs:
            raise ValueError(f"kernel {k} not found in mg_int8.c")
    hdr_src = _used_helpers_only(hdr_src, "".join(kfuncs[k] for k in used))

    in_zp, in_scale = _quant(g, g.inputs[0])
    out_zp, out_scale = _quant(g, g.outputs[0])
    h = f"""/* Generated by mcugrad.codegen -- do not edit. */
#ifndef MODEL_H
#define MODEL_H
#include <stdint.h>
#define MODEL_NAME         "{model_name}"
#define MODEL_QUANT        "{quant_name}"
#define MODEL_INPUT_BYTES  {prod(g.values[g.inputs[0]].shape)}
#define MODEL_OUTPUT_BYTES {prod(g.values[g.outputs[0]].shape)}
#define MODEL_ARENA_BYTES  {p.peak}
#define MODEL_INPUT_ZP     ({in_zp})
#define MODEL_INPUT_SCALE  {_c_float(in_scale)}
#define MODEL_OUTPUT_ZP    ({out_zp})
#define MODEL_OUTPUT_SCALE {_c_float(out_scale)}
#define MODEL_NUM_OPS      {len(ops)}
void model_run(const int8_t *input, int8_t *output);
#endif /* MODEL_H */
"""
    c = ["/* Generated by mcugrad.codegen -- do not edit. C99, no malloc, no libm, one static arena. */",
         '#include "model.h"', "", "/* ---- int8 kernels (inlined from mcugrad/codegen/kernels/mg_int8.h) ---- */",
         hdr_src, "/* ---- kernel definitions (only the ones this model uses) ---- */"]
    c += [kfuncs[k] for k in used]
    if p.peak:
        c.append(f"""/* ---- scratch arena ({p.peak} bytes, {alignment}-byte aligned) ---- */
#if defined(__GNUC__)
static int8_t mg_arena[MODEL_ARENA_BYTES] __attribute__((aligned({alignment})));
#else
static union {{ int8_t b[MODEL_ARENA_BYTES]; int64_t align; }} mg_arena_u;
#define mg_arena (mg_arena_u.b)
#endif
""")
    c.append("/* ---- weights (const -> flash) ---- */")
    c += consts
    c.append("/* ---- one function per op ---- */")
    body = []
    for fname, call, n in ops:
        ins = ", ".join(n.inputs)
        params = [p for p in ("input", "output") if re.search(rf"\b{p}\b", call)]
        decl = ", ".join({"input": "const int8_t *input", "output": "int8_t *output"}[p] for p in params) or "void"
        c.append(f"static void {fname}({decl})\n{{\n    /* {n.outputs[0]} = {n.op}({ins}) */\n    {call}\n}}\n")
        body.append(f"    {fname}({', '.join(params)});")
    c.append("void model_run(const int8_t *input, int8_t *output)\n{\n" + "\n".join(body) + "\n}\n")
    return {"model.h": h, "model.c": "\n".join(c)}


def emit_testset(images: list[array], labels: list[int], n: int | None = None) -> dict[str, str]:
    """-> {"testset.h": ..., "testset.c": ...} per firmware/common/testset_api.h."""
    n = len(images) if n is None else min(n, len(images))
    if len(labels) < n:
        raise ValueError("fewer labels than images")
    rows = []
    for img in images[:n]:
        vals = [_c_int(v) for v in img]
        rows.append("    {\n        " + ",\n        ".join(", ".join(vals[i : i + 16]) for i in range(0, len(vals), 16)) + "\n    }")
    labs = ", ".join(str(int(v)) for v in labels[:n])
    h = f"/* Generated by mcugrad.codegen */\n#ifndef TESTSET_H\n#define TESTSET_H\n#define TESTSET_N {n}\n#endif\n"
    c = ('/* Generated by mcugrad.codegen -- quantised int8 NHWC images + labels. */\n'
         '#include <stdint.h>\n#include "model.h"\n#include "testset.h"\n\n'
         f"const int8_t testset_images[TESTSET_N][MODEL_INPUT_BYTES] = {{\n{',\n'.join(rows)}\n}};\n"
         f"const uint8_t testset_labels[TESTSET_N] = {{ {labs} }};\n")
    return {"testset.h": h, "testset.c": c}
