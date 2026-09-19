"""Functional op namespace: mcugrad.ops.<name>(...)."""
from mcugrad.ops.elementwise import add, sub, mul, div, neg, exp, log, relu, sum, mean, max
from mcugrad.ops.shape import reshape, flatten, transpose, pad
from mcugrad.ops.matmul import matmul
from mcugrad.ops.conv import conv2d
from mcugrad.ops.pool import maxpool2d, avgpool2d
from mcugrad.ops.norm import batchnorm2d
from mcugrad.ops.loss import softmax, log_softmax, cross_entropy

__all__ = [
    "add", "sub", "mul", "div", "neg", "exp", "log", "relu", "sum", "mean", "max",
    "reshape", "flatten", "transpose", "pad", "matmul", "conv2d", "maxpool2d", "avgpool2d",
    "batchnorm2d", "softmax", "log_softmax", "cross_entropy",
]
