"""Modules: Conv2d, BatchNorm2d, Linear, ReLU, MaxPool2d, AvgPool2d, Flatten, Sequential."""
from __future__ import annotations

import math

from mcugrad import ops
from mcugrad.tensor import Tensor


def _kaiming_uniform(shape, fan_in) -> Tensor:
    bound = math.sqrt(6.0 / fan_in)  # gain sqrt(2) for ReLU
    return Tensor.rand(shape, -bound, bound, requires_grad=True)


def _bias(n, fan_in) -> Tensor:
    bound = 1.0 / math.sqrt(fan_in)
    return Tensor.rand((n,), -bound, bound, requires_grad=True)


class Module:
    training: bool = True

    def __call__(self, *args, **kw):
        return self.forward(*args, **kw)

    def forward(self, x):
        raise NotImplementedError

    def children(self):
        for v in vars(self).values():
            if isinstance(v, Module):
                yield v
            elif isinstance(v, (list, tuple)):
                yield from (m for m in v if isinstance(m, Module))

    def parameters(self):
        for v in vars(self).values():
            if isinstance(v, Tensor) and v.requires_grad:
                yield v
        for m in self.children():
            yield from m.parameters()

    def train(self, mode: bool = True):
        self.training = mode
        for m in self.children():
            m.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None


class Conv2d(Module):
    """Weights OIHW for layout NCHW, OHWI for NHWC."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1,
                 bias=True, layout="NCHW"):
        k = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        cg = in_channels // groups
        shape = (out_channels, cg, *k) if layout == "NCHW" else (out_channels, *k, cg)
        fan_in = cg * k[0] * k[1]
        self.weight = _kaiming_uniform(shape, fan_in)
        self.bias = _bias(out_channels, fan_in) if bias else None
        self.stride, self.padding, self.groups, self.layout = stride, padding, groups, layout
        self.out_channels = out_channels

    def forward(self, x):
        y = ops.conv2d(x, self.weight, self.stride, self.padding, self.groups)
        if self.bias is not None:
            bshape = (1, self.out_channels, 1, 1) if self.layout == "NCHW" else (1, 1, 1, self.out_channels)
            y = y + self.bias.reshape(bshape)
        return y


class BatchNorm2d(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.weight = Tensor.ones((num_features,), requires_grad=True)
        self.bias = Tensor.zeros((num_features,), requires_grad=True)
        self.running_mean = Tensor.zeros((num_features,))
        self.running_var = Tensor.ones((num_features,))
        self.eps, self.momentum = eps, momentum

    def forward(self, x):
        return ops.batchnorm2d(x, self.weight, self.bias, self.running_mean, self.running_var,
                               self.training, self.momentum, self.eps)


class Linear(Module):
    """weight is (out_features, in_features); y = x @ W^T + b."""

    def __init__(self, in_features, out_features, bias=True):
        self.weight = _kaiming_uniform((out_features, in_features), in_features)
        self.bias = _bias(out_features, in_features) if bias else None

    def forward(self, x):
        y = ops.matmul(x, self.weight.transpose((1, 0)))
        return y if self.bias is None else y + self.bias


class ReLU(Module):
    def forward(self, x):
        return ops.relu(x)


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x):
        return ops.maxpool2d(x, self.kernel_size, self.stride, self.padding)


class AvgPool2d(MaxPool2d):
    def forward(self, x):
        return ops.avgpool2d(x, self.kernel_size, self.stride, self.padding)


class Flatten(Module):
    def __init__(self, start_dim=1):
        self.start_dim = start_dim

    def forward(self, x):
        return ops.flatten(x, self.start_dim)


class Sequential(Module):
    def __init__(self, *modules):
        self.modules = list(modules)

    def __getitem__(self, i):
        return self.modules[i]

    def __len__(self):
        return len(self.modules)

    def forward(self, x):
        for m in self.modules:
            x = m(x)
        return x


__all__ = ["Module", "Conv2d", "BatchNorm2d", "Linear", "ReLU", "MaxPool2d", "AvgPool2d",
           "Flatten", "Sequential"]
