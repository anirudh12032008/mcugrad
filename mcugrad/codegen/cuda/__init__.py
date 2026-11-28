"""CUDA backend: IR -> model.cu (docs/gpu-backend.md)."""

from .emit import emit_cuda, is_int8, plan_device
from .host import build, profile_ms, run, time_ms, with_batch

__all__ = ["build", "emit_cuda", "is_int8", "plan_device", "profile_ms", "run", "time_ms", "with_batch"]
