# Correctness code review (Python core, fp32 C kernels, emitted C, firmware)

Scope: `mcugrad/{tensor,nn,optim,io}.py`, `ops/`, `ir/**`, `planner/`, `quant/`, `codegen/*.py`,
`_kernels/`, `bench/train.py`, `firmware/common`, `firmware/rp2040`, `firmware/esp32s3/main`, and (read-only)
`codegen/kernels/mg_int8.{c,h}`. Counts: High 0, Medium 2 (1 fixed), Low 9.

## Dynamic evidence (all clean)
- `kernels.c` built `-std=c99 -Wall -Wextra -pedantic -ffp-contract=off -fsanitize=undefined
  -fno-sanitize-recover`; 97 fp32 kernel/grad/interp tests pass against it.
- `mg_int8.c` built with `-fsanitize=undefined,integer` (signed overflow, shifts; unsigned wrap excluded
  because the code wraps on purpose); 109 int8 kernel and large-shift tests pass.
- Generated `mnist_cnn`, `cifar_mobilenet` (also with `-DMG_SRDHM_SPLIT16`), `cifar_mobilenet_nofuse` plus
  `firmware/common/{host_main,bench_main}.c` under `-fsanitize=undefined,address`: no reports
  (accuracy 0.9820 / 0.8325 / 0.8300).
- `arm-none-eabi-gcc -mcpu=cortex-m0plus -Os -std=c99 -Wall -Wextra -pedantic -fstack-usage` on cifar_mobilenet
  model.c: no warnings, largest frame 208 B (`mg_dwconv2d_nhwc_s8`), `model_run` 192 B: fits RP2040's 4 KB
  core-0 stack. xtensa toolchain not installed here: ESP32-S3 not compiled.
- Third-party imports: only `numpy` in `mcugrad/data/` and `bench/`; core is stdlib + `_kernels`. No violation.
- Determinism: planner sorts with a name tie-break, `hill_climb` takes `seed`, no iteration over bare sets
  reaches an output, `json.dumps` order is insertion order, C literals use `repr(float)`. No hazard found.

## Findings

### Medium
1. **FIXED** `mcugrad/tensor.py` `Tensor.backward` (was l.139-157): non-leaf `.grad` survived between passes, so a
   second `backward()` on the same graph re-propagated the stale sum. `y=(x*x).sum()` twice gave
   `x.grad=[8,16]` instead of `[4,8]` (silent 2x error, no exception). Fix: reset `.grad` of every non-leaf in the
   traversed graph at the start of each pass (leaf grads still accumulate, torch semantics). Test:
   `tests/test_backward_twice.py`. All callers of `backward` (bench/train.py, gradcheck, tests) call it once per
   fresh graph, so the diff changes no existing result (`test_train_bitexact` green).
2. `mcugrad/_kernels/__init__.py` `_buf` (l.~57): only the typecode is checked, never `len(arr)` against the
   `int` dims passed beside it. A wrong shape from any caller becomes an out-of-bounds C read/write with no
   Python error. Today's callers derive dims from the same shapes, so it is latent. Minimal fix: per-op length
   asserts in `conv.py`/`pool.py`/`matmul.py` before the call. Not changed (no failing case to pin a test to).

### Low
3. `ops/elementwise.py` `max` (l.~182): a window/axis of all `-inf` leaves `arg=-1`, and backward does
   `dx[-1] += g` (gradient lands on the last element, silently). NaN inputs are skipped (`v > y[i]` false), so
   `max([nan,1])==1`. Edge-case only.
4. `ops/conv.py`/`pool.py`: no check that `OH, OW >= 1` or that padding < kernel. Oversized padding yields
   `-inf` maxpool outputs (verified: `maxpool2d(x(1,1,2,2),2,1,pad=2)` -> 5x5 of `-inf`); oversized kernels
   give an unrelated "data has 0 elements" ValueError.
5. `ops/shape.py` `reshape`: two `-1` dims are not rejected (error text shows `(-6, -6)`); `-1` with a zero
   dim divides by zero.
6. `ops/loss.py` `cross_entropy`: labels go through `int()`, so `1.7` silently becomes class 1.
7. `nn.py` `Module.parameters`: a tensor reachable twice (tied weights) is yielded twice and SGD steps it twice;
   `children()` ignores dict-held submodules. No model here ties weights.
8. `ir/nodes.py` `Graph.to_json`: tensor bytes are native-endian (the comment says so) and `json.dumps` will emit
   `NaN` from a NaN meta value. `io.py` (.mcg) is correctly little-endian.
9. `codegen/hosttest.py` `compile_and_load`: `ctypes.CDLL` keys on path, so compiling two different models into the
   same `workdir` inside one process reloads the first library. Every current caller uses a fresh dir or one
   model per process (`bench_codegen`, `fuzz_codegen` use `mkdtemp`), so no wrong number can arise today.
10. `firmware/common/bench_main.c` `bench_stack_paint/untouched`: access `char` storage through `uint32_t *`
    (strict aliasing; alignment of `host_main.c`'s `s_fake_stack` is not guaranteed). UBSan alignment check was
    clean; the RP2040 symbols are 8-aligned. Fix if it ever bites: `_Alignas`/`__attribute__((aligned(4)))`.
11. `firmware/rp2040/main.c`: `stdio_init_all()`/`sleep_ms` run after the stack is painted, so the reported
    `stack_high_water_bytes` includes SDK init frames, not just `model_run` (an over-estimate, never under).
    ESP32 uses FreeRTOS' own high-water mark, which has the same scope.

### Reviewed, no defect (so nobody re-audits)
- Requant math: Python `srdhm`/`rdbpot` vs `mg_srdhm`/`mg_rq_apply`. The generic `(a*b + 2^30) >> 31` equals gemmlowp's
  truncating form with sign nudge for negative products (derived; also tested bit-exact). `acc << ls` is done in
  `uint32_t` and mirrored by `_wrap32`. `check_shift` bounds -31..31 so `1u << rs` and `mask` stay defined.
  `fold_bias` rejects layers whose partial sums could leave int32.
- `mg_int8.h` assumes an arithmetic right shift of negative `int32_t` (implementation-defined, documented in the
  header; true for gcc/clang/arm/xtensa) and relies on the `uint32_t -> int32_t` conversion wrapping. Both are
  fine on every target in scope; UBSan agrees. Read-only, no action.
- `kernels.c`: `tap_range` bounds, `memset` sizes (`size_t` casts), `long` index math, malloc failure paths
  (`-1` returned, freed). `-ffp-contract=off` plus explicit `fmaf` is consistent with the Python reference.
- Planner: `check_plan` heap sweep, closed-interval overlap (an op's input and output never share bytes),
  alignment, `place` gap search. Emit liveness extends alias roots (`reshape`/`flatten`) across all aliases.
- Quantization: scale `_f32` rounding, zero-point clamp, bias scale `xs*ws`, pad value on the input grid, avgpool
  pad split, `quantize_multiplier` `2^31` rounding carry.
- BN fold, conv/matmul+bias+relu fusion, layout pass (spot-checked), DCE, const folding.
