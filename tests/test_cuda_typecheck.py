"""Type-check the nvcc branch (__CUDACC__) of generated model.cu without a CUDA SDK.

The host-shim tests compile only the non-CUDA branch of kernels.cuh, so a bug that exists only
under nvcc (found this way: MG_TRY assigned int-returning helpers to cudaError_t, which C++
rejects) would surface only on the GPU host. clang -x cuda with -nocudainc and the stub header in
tests/cuda_stub/ checks both the host and the device (sm_75) sides with -Wall -Wextra -Werror.
Skipped where clang has no CUDA front end. Not a substitute for nvcc: run_all.sh's tests are.
"""
import math
import os
import shutil
import subprocess

import pytest
from test_cuda_fp32 import rnd
from test_cuda_int8 import int8_graph

from mcugrad import models
from mcugrad.codegen.cuda import emit_cuda
from mcugrad.codegen.cuda.emit import OPTS
from mcugrad.ir.passes import optimize
from mcugrad.ir.trace import trace
from mcugrad.tensor import Tensor

STUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda_stub")
CLANG = shutil.which("clang++")


def _check(src: str, tmp_path, defs=()):
    f = tmp_path / "model.cu"
    f.write_text(src)
    for side in ("--cuda-host-only", "--cuda-device-only"):
        r = subprocess.run([CLANG, "-x", "cuda", side, "--cuda-gpu-arch=sm_75", "-nocudainc", "-nocudalib",
                            "-D__CUDACC__", *defs, "-I", STUB, "-include", "cuda_runtime.h", "-fsyntax-only",
                            "-Wall", "-Wextra", "-Werror", str(f)], capture_output=True, text=True)
        errs = [ln for ln in r.stderr.splitlines() if ("error:" in ln or "warning:" in ln) and "xcrun" not in ln]
        assert not errs, f"{side}:\n" + "\n".join(errs[:10])


def _clang_has_cuda(tmp_path) -> bool:
    if not CLANG:
        return False
    f = tmp_path / "probe.cu"
    f.write_text("__attribute__((global)) void k(void) {}\n")
    r = subprocess.run([CLANG, "-x", "cuda", "--cuda-host-only", "--cuda-gpu-arch=sm_75", "-nocudainc", "-nocudalib",
                        "-fsyntax-only", str(f)], capture_output=True, text=True)
    return r.returncode == 0


@pytest.fixture
def need_clang_cuda(tmp_path):
    if not _clang_has_cuda(tmp_path):
        pytest.skip("clang++ without a CUDA front end")


@pytest.mark.parametrize("profile", [False, True], ids=["plain", "profile"])
def test_fp32_cuda_branch_typechecks(tmp_path, need_clang_cuda, profile):
    m = models.cifar_resnet_tiny()
    m.eval()
    g = optimize(trace(m, Tensor(rnd(math.prod((1, 32, 32, 3))), (1, 32, 32, 3), layout="NHWC")))
    _check(emit_cuda(g, opts=set() if profile else OPTS)["model.cu"], tmp_path, ["-DMG_PROFILE"] if profile else [])


def test_int8_cuda_branch_typechecks(tmp_path, need_clang_cuda):
    gq = int8_graph(models.cifar_mobilenet(), (1, 32, 32, 3), "NHWC")
    _check(emit_cuda(gq, opts=OPTS)["model.cu"], tmp_path)
