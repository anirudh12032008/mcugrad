"""Python vs C kernel timing for the M2 training hot spots. Run: python3 bench/bench_ops.py"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcugrad.ops import conv, matmul, pool  # noqa: E402
from mcugrad.tensor import Tensor  # noqa: E402

MODS = (conv, matmul, pool)


def dw_sep_block():
    """CIFAR: 32x32x32 NHWC batch 32, depthwise 3x3 (pad 1) + pointwise 1x1 -> 64ch."""
    x = Tensor.rand((32, 32, 32, 32), layout="NHWC", requires_grad=True)
    wd = Tensor.rand((32, 3, 3, 1), layout="NHWC", requires_grad=True)
    wp = Tensor.rand((64, 1, 1, 32), layout="NHWC", requires_grad=True)
    return lambda: conv.conv2d(conv.conv2d(x, wd, padding=1, groups=32), wp)


def mnist_conv():
    """MNIST: 1x28x28 NCHW batch 64, 3x3 conv -> 16ch."""
    x = Tensor.rand((64, 1, 28, 28), requires_grad=True)
    w = Tensor.rand((16, 1, 3, 3), requires_grad=True)
    return lambda: conv.conv2d(x, w, padding=1)


def time_it(fwd, use_c, iters):
    for m in MODS:
        m.USE_C = use_c
    fwd().sum().backward()  # warm-up
    t0 = time.perf_counter()
    for _ in range(iters):
        fwd().sum().backward()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    print(f"{'op':<40}{'python ms':>12}{'C ms':>10}{'speedup':>10}")
    for name, make, py_iters in [("dw3x3+pw1x1 32x32x32 NHWC b32", dw_sep_block, 1),
                                 ("conv3x3 1x28x28->16 NCHW b64", mnist_conv, 1)]:
        fwd = make()
        c = time_it(fwd, True, 5)
        py = time_it(fwd, False, py_iters)
        print(f"{name:<40}{py:>12.1f}{c:>10.1f}{py / c:>9.0f}x")


if __name__ == "__main__":
    main()
