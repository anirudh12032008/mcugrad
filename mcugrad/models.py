"""Reference models: a small MNIST CNN, a CIFAR-10 MobileNet, and a CIFAR-10 residual net.

``mnist_cnn`` / ``cifar_mobilenet`` are plain ``nn.Sequential`` so the IR tracer (M3) sees one
linear chain. ``cifar_resnet_tiny`` is the first model with a branch: its residual ``add``
gives the int8 ``add`` kernel a traced-model user and the memory planner a non-chain
lifetime graph (see results/MILESTONE_4.md, "Residual model, added later").
Convolutions that feed a BatchNorm carry no bias (it is folded away by BN anyway).
"""
from __future__ import annotations

from mcugrad import nn, ops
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


class ResBlock(nn.Module):
    """conv3x3-BN-ReLU-conv3x3-BN, plus an identity (or 1x1-conv-BN projection) skip, then ReLU.

    The post-add ReLU is what the ``fuse`` pass folds into the ``add`` node (``has_relu``), so the
    int8 graph is conv2d_fused / conv2d_fused / add{has_relu} and needs no standalone relu kernel.
    """

    def __init__(self, cin: int, cout: int, stride: int = 1, layout: str = "NHWC") -> None:
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False, layout=layout)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, layout=layout)
        self.bn2 = nn.BatchNorm2d(cout)
        # identity skip when shape is unchanged, else a 1x1 projection (He et al. option B)
        self.proj = None if (stride == 1 and cin == cout) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False, layout=layout),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        y = self.bn2(self.conv2(ops.relu(self.bn1(self.conv1(x)))))
        return ops.relu(y + (x if self.proj is None else self.proj(x)))


def cifar_resnet_tiny(layout: str = "NHWC", width: float = 1.0) -> nn.Sequential:
    """32x32x3 -> 10. Stem conv-BN-ReLU, then 3 residual stages (16/32/64 ch at 32/16/8 px),
    global avgpool + linear head. 78,042 params at width=1.0 (well under the 150k budget).

    Stage 1 keeps the identity skip; stages 2 and 3 downsample (stride 2) so their skip is a
    1x1 conv + BN. ``width`` scales every channel count (floor 8), as in ``cifar_mobilenet``.
    """
    def ch(c: int) -> int:
        return max(8, int(round(c * width)))

    stem = ch(16)
    layers: list[nn.Module] = [
        nn.Conv2d(3, stem, 3, stride=1, padding=1, bias=False, layout=layout),
        nn.BatchNorm2d(stem),
        nn.ReLU(),
    ]
    prev = stem
    for c, stride in ((16, 1), (32, 2), (64, 2)):
        layers.append(ResBlock(prev, ch(c), stride, layout))
        prev = ch(c)
    layers += [nn.AvgPool2d(8), nn.Flatten(), nn.Linear(prev, 10)]
    return nn.Sequential(*layers)


def fall_cnn(layout: str = "NHWC") -> nn.Sequential:
    """(1, 128, 3) accelerometer window (2.56 s at 50 Hz, x/y/z in g) -> 2 (no fall / fall).

    A 1-D CNN written as 2-D with H=1: three (1,5) conv-BN-ReLU-(1,2) maxpool stages
    (128 -> 64 -> 32 -> 16 time steps), global average pool over time, linear head.
    """
    layers: list[nn.Module] = []
    prev = 3
    for c in (16, 32, 32):
        layers += [
            nn.Conv2d(prev, c, (1, 5), padding=(0, 2), bias=False, layout=layout),
            nn.BatchNorm2d(c),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
        ]
        prev = c
    layers += [nn.AvgPool2d((1, 16)), nn.Flatten(), nn.Linear(prev, 2)]
    return nn.Sequential(*layers)


MODELS = {"mnist": ("mnist_cnn", mnist_cnn), "cifar10": ("cifar_mobilenet", cifar_mobilenet),
          "cifar10_resnet": ("cifar_resnet_tiny", cifar_resnet_tiny),
          "sisfall": ("fall_cnn", fall_cnn)}

__all__ = ["MODELS", "ResBlock", "State", "cifar_mobilenet", "cifar_resnet_tiny", "fall_cnn",
           "mnist_cnn", "param_count"]


if __name__ == "__main__":
    for name, make in MODELS.values():
        print(f"{name}: {param_count(make())} params")
    assert param_count(cifar_mobilenet()) < 150_000
    assert param_count(cifar_resnet_tiny()) < 150_000
