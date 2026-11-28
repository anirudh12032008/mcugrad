"""Build an emitted model.cu and drive it through ctypes (mirrors codegen/hosttest.py).

target "cuda": nvcc, real GPU. target "host": the same file as host C++ (kernels.cuh's loop shim),
so tests and the differential fuzz run on machines without a GPU. "auto" = cuda iff nvcc exists.
"""
from __future__ import annotations

import copy
import ctypes
import functools
import os
import shutil
import subprocess
import sys
from array import array

from ...ir.nodes import Graph

HOST_FLAGS = ["-O2", "-std=c++14", "-x", "c++", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
              "-fPIC", "-shared"]


@functools.cache
def gpu_arch() -> list[str]:
    """["-arch=sm_XY"] for GPU 0 from nvidia-smi (compute_cap '7.5' -> sm_75); [] if the query
    fails, which leaves nvcc on its default target (sm_75 per the nvcc docs)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.split()[0]
        return [f"-arch=sm_{out.replace('.', '')}"]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return []


def resolve_target(target: str = "auto") -> str:
    if target == "auto":
        return "cuda" if shutil.which("nvcc") else "host"
    return target


def compile_cmd(target: str, src: str, out: str, profile: bool = False, extra=(), werror: bool = False) -> list[str]:
    defs = ["-DMG_PROFILE"] if profile else []
    if target == "cuda":
        # decision D3 requires `-Werror all-warnings` to pass; tests/test_cuda_fp32.py checks that on
        # the shipped models, while benchmark builds do not let a warning abort a whole GPU session
        return ["nvcc", "-O3", *gpu_arch(), *(["-Werror", "all-warnings"] if werror else []), "-shared",
                "-Xcompiler", "-fPIC", *defs, *extra, src, "-o", out]
    cxx = os.environ.get("CXX", "c++")
    return [cxx, *HOST_FLAGS, *defs, *extra, src, "-o", out]


def build(files: dict[str, str], workdir: str, target: str = "auto", profile: bool = False,
          extra=(), werror: bool = False) -> ctypes.CDLL:
    """Write files, compile model.cu to a shared library, load it and call model_init."""
    target = resolve_target(target)
    os.makedirs(workdir, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(workdir, name), "w") as f:
            f.write(text)
    lib_path = os.path.join(workdir, "libmodel_cuda." + ("dylib" if sys.platform == "darwin" else "so"))
    r = subprocess.run(compile_cmd(target, "model.cu", lib_path, profile, extra, werror), cwd=workdir,
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{target} build failed:\n{r.stderr[-4000:]}")
    lib = ctypes.CDLL(lib_path)
    for f in ("model_input_bytes", "model_output_bytes", "model_arena_bytes", "model_weight_bytes"):
        getattr(lib, f).restype = ctypes.c_long
    lib.model_op_name.restype = ctypes.c_char_p
    lib.model_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.model_time.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.model_profile.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    rc = lib.model_init()
    if rc:
        raise RuntimeError(f"model_init failed: CUDA error {rc}")
    lib.target = target
    return lib


def _buf(a: array):
    return ctypes.c_void_p(a.buffer_info()[0])


def run(lib: ctypes.CDLL, x: array) -> array:
    """One inference. x is array('f') or array('b'); the output has the same typecode."""
    if len(x) * x.itemsize != lib.model_input_bytes():
        raise ValueError(f"input has {len(x) * x.itemsize} bytes, model wants {lib.model_input_bytes()}")
    y = array(x.typecode, bytes(lib.model_output_bytes()))
    rc = lib.model_run(_buf(x), _buf(y))
    if rc:
        raise RuntimeError(f"model_run failed: CUDA error {rc}")
    return y


def time_ms(lib: ctypes.CDLL, x: array, warmup: int, iters: int, repeats: int, with_copies: bool) -> list[float]:
    """Per-window times (ms) from the emitted model_time; one window = `iters` inferences."""
    y = array(x.typecode, bytes(lib.model_output_bytes()))
    if lib.model_run(_buf(x), _buf(y)):  # make the input resident for device-only timing
        raise RuntimeError("model_run failed")
    ms = (ctypes.c_float * repeats)()
    rc = lib.model_time(warmup, iters, repeats, int(with_copies), _buf(x), _buf(y), ms)
    if rc:
        raise RuntimeError(f"model_time failed: CUDA error {rc}")
    return list(ms)


def profile_ms(lib: ctypes.CDLL, warmup: int = 10) -> list[tuple[str, float]]:
    """[(op name, ms)] for one inference; needs build(..., profile=True)."""
    n = lib.model_num_ops()
    ms = (ctypes.c_float * max(n, 1))()
    rc = lib.model_profile(warmup, ms)
    if rc:
        raise RuntimeError(f"model_profile failed ({rc}); build with profile=True")
    return [(lib.model_op_name(k).decode(), ms[k]) for k in range(n)]


def with_batch(g: Graph, n: int) -> Graph:
    """Deep copy of `g` with batch size n: dim 0 of every activation, and the leading entry of a
    reshape target that equals the old batch. Consts and quant params do not depend on N."""
    old = g.values[g.inputs[0]].shape[0]
    g2 = copy.deepcopy(g)
    for name, v in g2.values.items():
        if name not in g2.consts and v.shape:
            if v.shape[0] != old:
                raise ValueError(f"{name}: leading dim {v.shape[0]} is not the batch {old}")
            v.shape = (n, *v.shape[1:])
    for node in g2.nodes:
        if node.op == "reshape":
            s = list(node.attrs["shape"])
            if s[0] == old:
                s[0] = n
            elif s[0] != -1:
                raise ValueError(f"reshape {node.outputs[0]}: leading dim {s[0]} is not the batch")
            node.attrs["shape"] = tuple(s)
    return g2
