"""Host-side proof that emitted C is byte-identical to the Python int8 simulator.

compile_and_load -> ctypes.CDLL of model.c; run_c -> one inference; verify -> mismatch count
over a list of inputs; write_bitexact_csv -> results/host_bitexact.csv row (results/schema.md).
"""
from __future__ import annotations

import csv
import ctypes
import os
import re
import subprocess
import sys
import tempfile
from array import array
from collections.abc import Callable

from ..ir.nodes import Graph
from .emit import emit

CFLAGS = ["-O2", "-std=c99", "-Wall", "-Wextra", "-pedantic", "-Werror", "-fPIC", "-shared"]


def compile_and_load(files: dict[str, str], workdir: str) -> ctypes.CDLL:
    """Write ``files`` into ``workdir``, build model.c as a shared lib, load it via ctypes."""
    os.makedirs(workdir, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(workdir, name), "w") as f:
            f.write(text)
    lib_name = "libmodel." + ("dylib" if sys.platform == "darwin" else "so")
    subprocess.run(["cc", *CFLAGS, "model.c", "-o", lib_name], cwd=workdir, check=True)
    lib = ctypes.CDLL(os.path.join(workdir, lib_name))
    lib.model_run.restype = None
    lib.model_run.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8)]
    macros = dict(re.findall(r"#define\s+(MODEL_\w+)\s+(\d+)", files["model.h"]))
    lib.model_input_bytes = int(macros["MODEL_INPUT_BYTES"])
    lib.model_output_bytes = int(macros["MODEL_OUTPUT_BYTES"])
    return lib


def run_c(lib: ctypes.CDLL, input_bytes) -> array:
    x = input_bytes if isinstance(input_bytes, array) else array("b", input_bytes)
    if len(x) != lib.model_input_bytes:
        raise ValueError(f"input has {len(x)} bytes, model wants {lib.model_input_bytes}")
    y = array("b", bytes(lib.model_output_bytes))
    lib.model_run((ctypes.c_int8 * len(x)).from_buffer(x), (ctypes.c_int8 * len(y)).from_buffer(y))
    return y


def verify(graph_int8: Graph, inputs: list[array], sim_fn: Callable[[Graph, array], array],
           workdir: str | None = None, **emit_kw) -> int:
    """Emit, build, and compare C vs ``sim_fn(graph, x)`` byte for byte. Returns #mismatching inputs."""
    workdir = workdir or tempfile.mkdtemp(prefix="mcugrad_host_")
    lib = compile_and_load(emit(graph_int8, **emit_kw), workdir)
    return sum(1 for x in inputs if run_c(lib, x) != sim_fn(graph_int8, x))


def write_bitexact_csv(model: str, n: int, mismatches: int, path: str = "results/host_bitexact.csv") -> None:
    """Write/replace this model's row per results/schema.md: one row per model, existing rows of
    other models kept in order, a re-run of the same model replaces its earlier row in place."""
    rows: list[list[str]] = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.reader(f) if r][1:]
    hit = [i for i, r in enumerate(rows) if r[0] == model]
    row = [model, str(n), str(mismatches)]
    if hit:
        rows[hit[0]] = row
        rows = [r for i, r in enumerate(rows) if i == hit[0] or r[0] != model]
    else:
        rows.append(row)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_images", "mismatches"])
        w.writerows(rows)
