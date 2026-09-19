# Milestone 1 — Tensor + reverse-mode autograd

Commit: 296e25b. Python 3.14.5, macOS (Apple clang 21 for the fp32 C kernels).

## Scope delivered
- `mcugrad.Tensor` over `array.array` with tape-based reverse-mode autograd.
- Ops: add, sub, mul, div, neg, exp, log, relu, sum, mean, max, matmul (2-D + batched),
  conv2d (NCHW and NHWC, stride, padding, groups/depthwise), maxpool2d, avgpool2d,
  batchnorm2d (train + eval), flatten, reshape, transpose, pad, softmax, log_softmax,
  cross_entropy (fused, stable).
- `nn` modules: Conv2d, BatchNorm2d, Linear, ReLU, MaxPool2d, AvgPool2d, Flatten, Sequential.
- fp32 C kernels (`mcugrad/_kernels`) for conv/matmul/pool fwd+bwd, numpy-verified; dispatch wiring lands with M2.

## Verification
Every op is gradient-checked against central finite differences in float64
(`rtol=1e-3, atol=1e-4`), including both conv layouts, groups=2, depthwise, stride 2 + pad 1,
all pool configs, batchnorm train/eval, cross_entropy, and a full Sequential CNN w.r.t. input and parameters.
Forward values are checked against numpy.

```
python3 -m pytest -q tests/test_grad_*.py
125 passed in 0.68s

python3 -m pytest -q          # whole repo at this commit
237 passed, 2 skipped in 2.15s   (skips: TFLite interpreter not installed)
```

## Notes
- avgpool2d uses count_include_pad; maxpool pads with -inf (PyTorch semantics).
- softmax/log_softmax are last-axis only; cross_entropy takes 2-D logits.
