# References for the GPU backend

These are the official pages read on 2026-11-28 (CUDA 13.5 docs) for `docs/gpu-backend.md`. Each
entry says what was taken from the page. **Unverified** means the page did not state the fact,
so the design checks it at runtime instead of relying on it.

## CUDA (NVIDIA)

- CUDA Runtime API, Event Management:
  https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
  - `cudaEventRecord` captures the work in a stream at the moment it is called.
  - `cudaEventSynchronize` waits until that work completes.
  - `cudaEventElapsedTime` returns milliseconds at about 0.5 µs resolution. It does **not** wait:
    it returns `cudaErrorNotReady` if an event has not completed yet.
- CUDA Runtime API, Memory Management (`cudaMalloc`):
  https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html
  - Allocated memory is "suitably aligned for any kind of variable" and is not cleared.
  - **Unverified:** the page gives no alignment in bytes. `model_init` asserts 256-byte alignment.
- CUDA Programming Guide, Asynchronous execution:
  https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html
  - A kernel launch returns immediately and runs asynchronously to the host.
  - `CUDA_LAUNCH_BLOCKING=1` makes each launch synchronous.
- CUDA Programming Guide, CUDA Graphs:
  https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
  - The guide describes the stream-capture → instantiate → launch sequence. The setup happens in
    advance, which is why graphs reduce CPU launch cost.
  - Synchronous calls are not allowed during capture.
  - The guide's own examples disagree on arity; the Runtime API pages below settle it.
- CUDA Runtime API, Graph Management:
  https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html
  - `cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags=0)`,
    `cudaGraphLaunch(cudaGraphExec_t, cudaStream_t)`, `cudaGraphExecDestroy(cudaGraphExec_t)`,
    `cudaGraphDestroy(cudaGraph_t)`.
- CUDA Runtime API, Stream Management:
  https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html
  - `cudaStreamBeginCapture(cudaStream_t, enum cudaStreamCaptureMode)` and
    `cudaStreamEndCapture(cudaStream_t, cudaGraph_t *)`. Capture may not start on the legacy
    stream; outside relaxed mode it must end on the same thread.
  - `cudaStreamCaptureModeGlobal` is the mode the Programming Guide's capture example (§2.5.9.2)
    uses. **Unverified:** the full enum, which lives on the Data Types page (not read).
- CUDA Programming Guide, Compute Capabilities:
  https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
  - Limits for compute capability 7.5: up to 1024 threads per block, 64 KB of shared memory per
    SM, and up to 255 registers per thread.
  - A block may use up to 64 KB of shared memory, but anything over 48 KB needs dynamic shared
    memory and an explicit opt-in.
- CUDA GPUs (compute capability table): https://developer.nvidia.com/cuda-gpus
  - T4 is compute capability 7.5.
- Legacy GPU table: https://developer.nvidia.com/cuda/gpus/legacy
  - P100 is compute capability 6.0.
- nvcc documentation: https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html
  - Flags used: `-shared`, `-Xcompiler`, and `-arch` (defaults to `sm_75`).
  - `-fmad` defaults to true and contracts multiply-adds into FMA.
  - **Unverified:** the page does not mention `-fPIC` passed through `-Xcompiler`. The build
    fails visibly if this is wrong.
- CUDA Math API, Integer Intrinsics:
  https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html
  - Signature: `int __dp4a(int, int, int)`, a four-way signed int8 dot product with int32
    accumulate.
  - **Unverified:** the page does not state a minimum compute capability.
- Floating Point and IEEE 754 for NVIDIA GPUs: https://docs.nvidia.com/cuda/floating-point/index.html
  - FMA rounds once where a separate multiply and add round twice, so contraction changes fp32
    results.
  - The order of operations also changes results.
  - IEEE mode is the default.
- CUDA C++ Best Practices Guide: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
  - §9.1.2 "Using CUDA GPU timers".
  - §10.2.1 "Coalesced access to global memory".
- Nsight Compute CLI: https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
  - `ncu` usage, and filtering by kernel name with `-k`.
  - **Unverified:** whether counter access needs elevated permissions on Colab or Kaggle.
    NVIDIA's ERR_NVGPUCTRPERM page returned 404.
- Nsight Systems User Guide: https://docs.nvidia.com/nsight-systems/UserGuide/index.html
  - Syntax: `nsys profile [options] app`.

## Used but not confirmed from a page read for this work

These come from memory. They are exercised by `bench/gpu/run_all.sh` under nvcc and are
type-checked offline against `tests/cuda_stub/cuda_runtime.h`, which is itself written from these
assumptions. They are not cited as documented:
- `cudaMemcpyAsync` from pageable host memory, `cudaStreamCreate`/`cudaStreamDestroy`,
  `cudaStreamSynchronize`, `cudaGetLastError` and `cudaEventCreate`/`cudaEventDestroy`
  (signatures and semantics);
- `__CUDA_ARCH__` as the device-pass macro;
- nvcc's `-Werror all-warnings` spelling;
- `torch.backends.cudnn.benchmark`.

## PyTorch (baseline only, `bench/gpu/`)

- CUDA semantics (PyTorch 2.15): https://docs.pytorch.org/docs/2.15/notes/cuda.html
  - GPU operations are asynchronous.
  - Timing pattern: `torch.cuda.Event(enable_timing=True)` followed by
    `torch.cuda.synchronize()`.
  - TF32 for cuDNN convolutions defaults to on.
  - New precision settings: `torch.backends.cuda.matmul.fp32_precision` and
    `torch.backends.cudnn.conv.fp32_precision`, each `"ieee"` or `"tf32"`. They must not be mixed
    with the old `allow_tf32` flags.
  - CUDA Graphs: `torch.cuda.CUDAGraph`, `with torch.cuda.graph(g)`, a warm-up on a side stream
    first, then `g.replay()`.
- Quantization (PyTorch 2.15): https://docs.pytorch.org/docs/2.15/quantization.html
  - Quantization is moving to torchao.
  - The page does not document an int8 conv on CUDA, so no claim is made about one.

## Platforms

- Colab FAQ: https://research.google.com/colaboratory/faq.html
  - The GPU type "varies over time", and free-tier access is restricted.
  - **Unverified:** the GPU model. `run_all.sh` records `nvidia-smi` output with every result.
- Kaggle notebooks: https://www.kaggle.com/docs/notebooks
  - **Unverified:** the GPU types; the page did not render its content.
