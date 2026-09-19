"""Reference models for M2: a small MNIST CNN and a CIFAR-10 MobileNet.

Both are plain ``nn.Sequential`` so the IR tracer (M3) sees one linear chain.
Convolutions that feed a BatchNorm carry no bias (it is folded away by BN anyway).
"""
from __future__ import annotations

from mcugrad import nn
from mcugrad.tensor import Tensor


def param_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# --- weight naming ------------------------------------------------------------
# ponytail: nn.Module has parameters() but no named_parameters(), which is what
# mcugrad.io.save_module wants. This adapter bridges the two; move it into nn.Module
# if anything besides checkpointing ever needs stable names.
def _named(module: nn.Module, prefix: str, requires_grad: bool):
    for k, v in vars(module).items():
        if isinstance(v, Tensor):
            if v.requires_grad == requires_grad:
                yield f"{prefix}{k}", v
        elif isinstance(v, nn.Module):
            yield from _named(v, f"{prefix}{k}.", requires_grad)
        elif isinstance(v, (list, tuple)):
            for i, c in enumerate(v):
                if isinstance(c, nn.Module):
                    yield from _named(c, f"{prefix}{k}.{i}.", requires_grad)


class State:
    """``named_parameters`` / ``named_buffers`` view over a Module, for ``mcugrad.io``."""

    def __init__(self, module: nn.Module) -> None:
        self.module = module

    def named_parameters(self):
        return _named(self.module, "", True)

    def named_buffers(self):
        return _named(self.module, "", False)


# --- models -------------------------------------------------------------------
def mnist_cnn(layout: str = "NCHW") -> nn.Sequential:
    """28x28x1 -> 10. Two conv-bn-relu-pool stages, then a linear head."""
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1, bias=False, layout=layout),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1, bias=False, layout=layout),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10),
    )


def _dw_block(cin: int, cout: int, stride: int, layout: str) -> list[nn.Module]:
    """Depthwise 3x3 (stride) + BN + ReLU, then pointwise 1x1 + BN + ReLU."""
    return [
        nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False, layout=layout),
        nn.BatchNorm2d(cin),
        nn.ReLU(),
        nn.Conv2d(cin, cout, 1, bias=False, layout=layout),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
    ]


def cifar_mobilenet(layout: str = "NHWC", width: float = 1.0) -> nn.Sequential:
    """32x32x3 -> 10. MobileNet-v1 shape, shrunk so CPU-Python training is feasible."""
    def ch(c: int) -> int:
        return max(8, int(round(c * width)))

    stem = ch(16)
    layers: list[nn.Module] = [
        nn.Conv2d(3, stem, 3, stride=1, padding=1, bias=False, layout=layout),
        nn.BatchNorm2d(stem),
        nn.ReLU(),
    ]
    prev = stem
    for c, stride in ((32, 2), (32, 1), (64, 2), (64, 1), (128, 2), (128, 1)):
        layers += _dw_block(prev, ch(c), stride, layout)
        prev = ch(c)
    layers += [nn.AvgPool2d(4), nn.Flatten(), nn.Linear(prev, 10)]
    return nn.Sequential(*layers)


MODELS = {"mnist": ("mnist_cnn", mnist_cnn), "cifar10": ("cifar_mobilenet", cifar_mobilenet)}

__all__ = ["MODELS", "State", "cifar_mobilenet", "mnist_cnn", "param_count"]


if __name__ == "__main__":
    for name, model in (("mnist_cnn", mnist_cnn()), ("cifar_mobilenet", cifar_mobilenet())):
        print(f"{name}: {param_count(model)} params")
    assert param_count(cifar_mobilenet()) < 150_000
