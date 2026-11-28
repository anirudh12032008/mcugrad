# GPU backend: design (gpu-m1, approved 2026-11-28 with the recommended option for D1-D7)

Goal: compile the same mcugrad graph IR to CUDA, run it on an NVIDIA GPU, and measure it against
the existing C backend on CPU and against PyTorch on the same GPU. No cuDNN, cuBLAS, TensorRT,
CUTLASS or any other library kernels: every kernel that runs is emitted by `mcugrad/`.

API facts used below come from the pages listed in [references.md](references.md). Anything those
pages did not confirm is marked **unverified** and is checked at runtime instead of assumed.

---

## Changes since approval (found while building; also in docs/DECISIONS.md)

- `-Werror all-warnings` (D3) is enforced by a test, `tests/test_cuda_fp32.py::test_warning_free`,
  not by every benchmark build. Nothing could be compiled with nvcc on the development machine, so
  a single warning must not abort a whole Colab session. A warning shows up as a failing test.
- The fp32 channel-blocked conv is **within tolerance, not bit-identical**, to the baseline. It
  was measured at about 1e-6 on mnist_cnn on the host, because FMA contraction can differ. The int8
  variants are byte-identical.
- The CUDA backend accepts a constant first operand on elementwise ops: without `fold_const`, a
  const-only `add` runs as a kernel. Conv and fc weights must still be constants, as in the C
  backend.
- G6 options are switches of `emit_cuda(opts=...)`: `graph`, `cblock` and `dp4a`. They were chosen
  before any GPU profile existed, because no GPU was available. `results/GPU_MILESTONE_6.md` shows
  whether the profile supports them.
- Fuzz with `graph` runs with one job. A global-mode stream capture must not overlap another
  thread's `cudaMalloc`.

## 0. Decisions D1-D7 (answered: the recommended option of each)

**D1. Where verification happens.** This machine has no NVIDIA GPU (Apple M5, no `nvcc`). So every
GPU number comes from a Colab or Kaggle run you start, and its CSVs come back into `results/`.
- (a) GPU-only: kernels are tested only on Colab. Each milestone is "code done, PENDING DEVICE"
  until you run the notebook.
- (b) **Recommended.** Use one source for two targets. The baseline kernels (G2, G3) are written
  as a per-output `__device__` function plus a thin `__global__` wrapper. A small header
  (`mg_cuda_host.h`) maps the wrapper to a plain loop over the grid, so the same `.cu` text also
  compiles as host C++ with `c++ -x c++`. The 1,000-model fuzz and int8 bit-exactness then run
  here on the Mac in CI, and Colab re-runs them on real hardware. That catches GPU-only bugs:
  fp32 FMA contraction, indexing past 2^31, and launch limits.
  Cost: the G6 optimised kernels (shared-memory tiling, warp shuffles) cannot run on the host
  shim, so they are verified on the GPU only.
- (c) Same as (b), but also emulate shared memory and `__syncthreads` on the host. Rejected:
  that means writing a CUDA emulator.

**D2. PyTorch vs the "no torch anywhere, including tests" rule.** `grep` finds no torch import
anywhere in the repo today.
- (a) **Recommended.** Keep PyTorch only in `bench/gpu/torch_baseline.py`, imported only by the
  Colab benchmark script, never by `mcugrad/` or `tests/`. This is the same isolation TFLM already
  has under `firmware/tflm/`. I add one line to CLAUDE.md saying so.
- (b) No PyTorch. You then lose the requested baseline.

**D3. Emitted `.cu` vs the "generated C is C99, -pedantic clean" rule.** CUDA is C++, so the rule
cannot hold for this output.
- (a) **Recommended.** Scope the C99 rule to the MCU output. The CUDA output gets its own rule:
  `nvcc -Werror all-warnings` clean, with no `malloc` or `new` in the inference path. Every device
  allocation happens once in `model_init`. No libraries are linked beyond `cudart`.

**D4. Milestone G4 passes already exist.** `ir/passes/fuse.py` (conv/matmul + bias + relu, plus
add + relu), `ir/passes/fold_const.py` and `planner/` (liveness, greedy, best-fit, hill-climb
over one arena) are already in the repo, each with its own tests.
- (a) **Recommended.** Reuse and extend them; do not rewrite.
  - G2 runs the **fusion-off pipeline** (`PIPELINE` minus `fuse`, which `bench/fuzz_codegen.py`
    already builds), so "one kernel per op" is literally true.
  - G4 then adds GPU-specific work, each in its own file with tests:
    - `codegen/cuda/fused.py`: fused-epilogue kernels for `conv2d_fused` / `matmul_fused` /
      `add{has_relu}`.
    - device-arena planning: the existing planner runs over float32 byte sizes, and a new test
      proves reuse on the GPU (peak < sum of buffers, outputs unchanged).
    - one new folding case if the GPU pipeline needs one.
  - G4's benchmark reports fusion on vs off and planner on vs off (`no_planner` strategy).
- (b) Write new versions of the three passes. That duplicates tested code.

**D5. Names.** Tags `m1`..`m9` and `fin-m1` are taken, and so are `results/MILESTONE_1..9.md`.
- **Recommended:** tags `gpu-m1`..`gpu-m7` (same precedent as `fin-m*`) and
  `results/GPU_MILESTONE_N.md`. Logged in `docs/DECISIONS.md`.

**D6. `docs/decisions.md`.** On this macOS filesystem it **is** `docs/DECISIONS.md`, the same
inode: case-insensitive APFS. Creating it would overwrite the existing decisions log.
- **Recommended:** append a `## GPU backend kernels` section to `docs/DECISIONS.md`, with the
  plain-words explanation of each kernel. Keep normal decision entries in the existing format.
- Alternative: a separate `docs/gpu-kernels.md`.

**D7. The CPU baseline.** The C backend is **int8 only**, single-threaded, with N baked into the
emitted code.
- **Recommended:** the CPU column is the int8 C backend (`codegen.emit`, `cc -O2`). It is
  re-emitted at N = 1, 32 and 256 and run on **the Colab host CPU**, so one script produces every
  number on one machine. A second, optional run on this Mac uses `bench/gpu/bench_cpu.py`. The
  int8 GPU rows compare like-for-like against it. The fp32 GPU rows against the int8 CPU row are
  labelled **cross-precision**. There is no fp32 C backend to compare against, and I will not
  build one unless you ask.

---

## 1. What the backend consumes

The input is the same IR as the C backend (`mcugrad/ir/OPS.md`). That means after
`passes.optimize`:
- every 4-D activation is NHWC;
- BN is folded;
- conv weights are OHWI;
- matmul weights are `[K, M]`.

| path | input graph | reference it must match | rule |
|---|---|---|---|
| fp32 (G2) | optimized fp32 IR (fusion off in G2, on from G4) | `ir.interp.run` (Python fp32) | tolerance, §5 |
| int8 (G3) | int8 IR from `quant.quantize` (`quant/QUANT.md`) | `quant.sim.run_int8` | **byte-identical** |

**Layout: NHWC, unchanged.** The IR is already NHWC, and the int8 simulator and C kernels are
NHWC, so no transpose pass is needed. A GPU benefits too: a warp of consecutive threads mapped to
consecutive output channels reads consecutive weight rows. For depthwise and pool, consecutive
threads read consecutive channels of the same pixel, so loads are coalesced.
NCHW-authored inputs keep the `transpose` nodes the layout pass inserts, and those run as a
kernel (§3).

**Batch.** N is baked into every `Value.shape`. The fuzz uses N ∈ {1, 2}.
- A new helper `with_batch(graph, n)` rewrites dim 0 of every activation value. Consts and quant
  params do not depend on N. The model is then re-emitted per N, so every index is a compile-time
  constant and nothing is decided per launch.
- The device arena scales linearly with N: `plan.peak` comes from per-N buffer sizes. At N = 256,
  ResNet-8's largest fp32 activation is 32·32·16·4·256 = 16 MiB.
- The planner's `alignment` is set to 256. The `cudaMalloc` alignment is **unverified** in the
  docs, so `model_init` asserts `ptr % 256 == 0` and fails loudly otherwise.

## 2. What runs where

| step | where | notes |
|---|---|---|
| trace, passes, calibration, quantize, memory plan, emit `.cu` | CPU, Python, stdlib only | unchanged pipeline plus `mcugrad/codegen/cuda/` |
| `nvcc -O3 -arch=sm_XX -shared -Xcompiler -fPIC` | CPU | `sm_XX` from `nvidia-smi --query-gpu=compute_cap`; `-fPIC` through `-Xcompiler` is **unverified** in the nvcc docs, so the build fails visibly if wrong |
| weight upload, arena `cudaMalloc` | once, in `model_init` | a single weight buffer plus a single activation arena |
| input quantize (int8 path) | CPU | `quant.sim.quantize_input`, same as the MCU path |
| **every op of the graph** | **GPU** | no mid-graph fallback to CPU; an unsupported op is a compile-time error |
| output copy, dequantize, argmax | CPU | |

I recommend no CPU fallback for any op. A fallback would put a device-to-host copy and a sync in
the middle of the graph and quietly wreck the timings. Every op the IR can contain gets a kernel
or a compile error.

## 3. Op → kernel map

The emitted file is `model.cu`, with one `__global__` kernel per op. Each kernel is specialized
with the op's shapes as `constexpr` template arguments or literals, so the compiler can unroll
the loops. The table covers every op in `OPS.md` plus the int8 `affine`.

| IR op | fp32 kernel (G2) | int8 kernel (G3) | thread mapping (baseline) |
|---|---|---|---|
| `conv2d` groups=1 (incl. 1x1) | `conv_f32` | `conv_s8` | 1 thread per output element (n,oy,ox,o); o fastest so a warp shares the input pixel |
| `conv2d` groups=C=O (depthwise) | `dwconv_f32` | `dwconv_s8` | 1 thread per output (n,oy,ox,c), c fastest |
| `conv2d` other groups | `conv_f32` (group-aware) | `conv_s8` | as above |
| `matmul` (fully connected) | `fc_f32` | `fc_s8` | 1 thread per (n,m) |
| `conv2d_fused` / `matmul_fused` (G4) | same kernels with a fused bias+relu epilogue | int8 IR is always fused-form; `act_min` does relu | |
| `bias_add` | `bias_add_f32` | `affine_s8` | 1 thread per element |
| `relu` / `relu6` | `relu_f32` | `affine_s8` (relu) | 1 thread per element |
| `add` (+`has_relu`) | `add_f32` (with broadcast) | `add_s8` (equal shapes, TFLite left_shift=20) | 1 thread per element |
| `mul` | `mul_f32` | not in int8 IR (quantize rejects) | 1 thread per element |
| `maxpool2d` / `avgpool2d` | `pool_f32` | `maxpool_s8` / `avgpool_s8` | 1 thread per output |
| `pad` | `pad_f32` | `pad_s8` | 1 thread per output |
| `transpose` | `transpose_f32` | `transpose_s8` | 1 thread per output |
| `softmax` | `softmax_f32` | `softmax_s8` (LUT) | 1 thread per row (rows ≤ 10 wide here) |
| `reshape` / `flatten` | alias, no kernel | alias | same buffer, like `codegen/emit.py` |
| `batchnorm` (unfolded) | `batchnorm_f32` | rejected (quantize rejects) | 1 thread per element |

The baseline uses no shared memory: every kernel is the obvious direct loop, so it is easy to
check and easy to defend. Whether to tile is decided in G6 from the profile, not assumed now.

**int8 arithmetic.** It is a direct translation of `mg_int8.h`:
- int32 accumulate;
- SRDHM through a 64-bit product;
- RDBPOT;
- clamp.

GPU integer arithmetic is exact, so accumulation order cannot change the result. `fold_bias`
already proves that partial sums stay inside int32. So byte-identity with `sim.run_int8` is the
expected result, not a hope. `__dp4a` exists, with the signed form
`int __dp4a(int, int, int)`: a four-way int8 dot product with int32 accumulate. But its minimum
compute capability is **unverified** in the docs. So it is not in the baseline. It is a G6
candidate behind a runtime capability check, with the scalar kernel as fallback.

## 4. Host interface

The generated `model.cu` exports a plain `extern "C"` ABI, loaded with `ctypes` the way
`codegen/hosttest.py` already loads `model.c`:

```c
int  model_init(void);                                  /* cudaMalloc arena + weights, upload */
int  model_run(const void *h_in, void *h_out);          /* H2D, all kernels, D2H, sync */
int  model_run_device(void);                            /* kernels only, input already resident */
int  model_time(int warmup, int iters, float *ms_out);  /* events, §6 */
void model_free(void);
```

Nothing is linked beyond `cudart`. Python never imports a CUDA binding. Every CUDA call's return
code is checked, and the first error is returned as an int.

## 5. Correctness

**fp32 tolerance.** The reference `ir.interp` accumulates convolution sums in a Python float
(double) and stores fp32. Its matmul accumulates in fp32. The GPU accumulates in fp32, and with
nvcc's default `-fmad=true` it contracts multiply-adds into FMA. The CUDA floating-point
whitepaper says this changes results, and that the order of operations does too. So per output
tensor `y` with reference `r`:

    |y_i - r_i| <= 1e-4 * |r_i| + 1e-4 * max_j |r_j|

The second term scales with the size of the tensor's values, so a cancelling sum (a large Σ|xw|
with a small result) does not false-fail. I keep `-fmad=true`, because it is what a user gets.
The fuzz also runs one `-fmad=false` pass and reports both error distributions. **This tolerance
is fixed before any GPU run. If the fuzz fails it, I report the failures and do not loosen the
bound.**

**Fuzz.** Reuse `bench/fuzz_codegen.generate(seed)` unchanged. It already produces:
- random kernels, strides, pads and groups (depthwise and grouped);
- residual blocks;
- pads, transposes, reshapes and softmax;
- fusion on and off;
- N ∈ {1, 2}.

A new `bench/gpu/fuzz_cuda.py` runs seeds 0..999 through the fp32 path (G2) and the int8 path
(G3). It writes one CSV row per seed to `results/gpu_fuzz.csv` and records the GPU name, compute
capability, driver and nvcc version in every row. The CSV also has a column for whether that row
came from the host shim (D1b) or real hardware.

## 6. Benchmark method (G5)

**Matrix.** For each model (mnist_cnn, cifar_mobilenet, cifar_resnet_tiny, using the trained
`results/weights/*.mcg`) × N ∈ {1, 32, 256}, these rows:
1. mcugrad CUDA fp32
2. mcugrad CUDA int8
3. PyTorch fp32 eager on the same GPU (D2a)
4. mcugrad C int8 on the Colab CPU (D7)

**GPU timing.**
- Inputs are already on the device for the "device" number.
- Warm-up iterations are discarded (default 20).
- Then R = 30 repeats. Each repeat records a start event, launches the model k times (k chosen so
  a repeat lasts ≥ 1 ms), records an end event, calls `cudaEventSynchronize(end)`, and reads
  `cudaEventElapsedTime`. That function does not wait (it returns `cudaErrorNotReady` if the event
  has not completed), and the docs give its resolution as about 0.5 µs.
- Reported: median and IQR of per-inference time. Throughput = N / median.
- A separate "end-to-end" number includes the H2D and D2H copies and the final sync.

**PyTorch.**
- Time with `torch.cuda.Event(enable_timing=True)`, then `torch.cuda.synchronize()`, as the
  PyTorch CUDA notes prescribe.
- Pin IEEE fp32: the docs say cuDNN TF32 defaults to on, and TF32 only applies on Ampere or
  newer. A T4 does not do TF32, but the setting is pinned and recorded anyway.
- Load the same trained weights. Check that the PyTorch output matches ours under the §5
  tolerance before timing, so both sides compute the same function.
- I make no claim about PyTorch int8 on CUDA. Its quantization docs now point to torchao and do
  not document a CUDA int8 conv, so the int8 row has no PyTorch counterpart unless you want me to
  look into torchao.

**CPU timing.** `time.perf_counter_ns` around the ctypes call. Same warm-up, repeats and median.

**Prediction, labelled as a prediction, not a result.** These models are tiny: 0.29 M, 1.8 M and
12.5 M MACs per image.
- At N = 1, launch overhead for roughly 10–20 kernels should dominate. The GPU may not beat the
  CPU C backend at all.
- PyTorch should win at N = 32 and 256, because cuDNN's tuned conv kernels beat direct loops.

All of these are reported whichever way they come out.

## 7. Profiling (G6)

- Primary: `nsys profile` for the timeline, and `ncu` for per-kernel counters if the platform
  grants counter access. Whether `ncu` needs elevated permissions on Colab or Kaggle is
  **unverified**.
- Fallback that always works: a `-DMG_PROFILE` build that records an event between every kernel,
  giving per-kernel times in a CSV.

At most three optimisations, each with before and after numbers on the same GPU, chosen from the
profile. Likely candidates, none promised:
- a CUDA Graph for the whole model, which removes per-launch CPU cost at small N;
- a shared-memory tiled conv and GEMM for the 1x1 and FC layers;
- `__dp4a` for int8.

## 8. Running it: one script

Everything that needs a GPU runs from `bench/gpu/run_all.sh`. Exact steps for Colab (Kaggle is
the same, with "Accelerator: GPU T4"):

1. Push the branch: `git push -u origin gpu-backend`. That is your call; I don't push.
2. Colab → Runtime → Change runtime type → GPU. Then run:
   `!git clone -b gpu-backend https://github.com/anirudh12032008/mcugrad && cd mcugrad && bash bench/gpu/run_all.sh`.
3. The script:
   - prints `nvidia-smi` and `nvcc --version`;
   - runs `make kernels`, the GPU fuzz and the bit-exact checks, then the benchmarks;
   - writes `results/gpu_*.csv` and `results/gpu_env.txt`;
   - zips them into `gpu_results.zip`.
4. Download the zip and unzip it into the repo. Then `make gpu-report` regenerates
   `results/GPU_MILESTONE_N.md` from the CSVs. No number is ever typed by hand.

Until a run comes back, every GPU cell reads `PENDING DEVICE`.

## 9. Files

```
mcugrad/codegen/cuda/emit.py      IR -> model.cu (fp32 and int8), kernel selection, arena plan
mcugrad/codegen/cuda/kernels.cuh  hand-written kernel templates pasted into model.cu
mcugrad/codegen/cuda/host.py      nvcc build + ctypes load (mirrors codegen/hosttest.py)
mcugrad/codegen/cuda/mg_cuda_host.h   host-C++ shim (D1b)
tests/test_cuda_*.py              host-shim tests run here; GPU tests skip without nvcc
bench/gpu/{fuzz_cuda,bench_gpu,bench_cpu,torch_baseline}.py, run_all.sh
```

## 10. Milestones

| tag | done means | verified where |
|---|---|---|
| gpu-m1 | this doc approved | — |
| gpu-m2 | fp32 kernels; 1,000-seed fuzz within §5 tolerance | Mac (shim) + Colab |
| gpu-m3 | int8 kernels; 1,000-seed fuzz plus the 3 trained models byte-identical to `sim.run_int8` | Mac (shim) + Colab |
| gpu-m4 | fused epilogues and device arena planning on the existing passes, tests, fusion/planner ablation | Mac + Colab |
| gpu-m5 | benchmark matrix §6 | Colab |
| gpu-m6 | profile + ≤ 3 optimisations with before/after | Colab |
| gpu-m7 | `docs/DEFENSE.md`, 40 questions, no answers | — |
