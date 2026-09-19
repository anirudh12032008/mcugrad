"""Functional op namespace: mcugrad.ops.<name>(...)."""
from mcugrad.ops.conv import conv2d
from mcugrad.ops.elementwise import add, div, exp, log, max, mean, mul, neg, relu, sub, sum
from mcugrad.ops.loss import cross_entropy, log_softmax, softmax
from mcugrad.ops.matmul import matmul
from mcugrad.ops.norm import batchnorm2d
from mcugrad.ops.pool import avgpool2d, maxpool2d
from mcugrad.ops.shape import flatten, pad, reshape, transpose

__all__ = [
    "add", "sub", "mul", "div", "neg", "exp", "log", "relu", "sum", "mean", "max",
    "reshape", "flatten", "transpose", "pad", "matmul", "conv2d", "maxpool2d", "avgpool2d",
    "batchnorm2d", "softmax", "log_softmax", "cross_entropy",
]
