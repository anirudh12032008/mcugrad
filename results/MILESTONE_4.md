# Milestone 4 — Static memory planner

Python 3.14.5, macOS.

## Scope delivered
- `mcugrad.planner.liveness`: IR-independent `Buffer(name, size, first_use, last_use)` +
  `Plan(offsets, peak, alignment)`; `intervals_from_uses` turns producer/consumer op indices
  into buffer lifetimes; `check_plan` validates a plan (alignment, in-bounds, no lifetime-overlapping
  buffers assigned overlapping address ranges).
- Algorithms, all placing into a single fixed arena:
  - `greedy_by_size` (`mcugrad/planner/greedy.py`) — the TFLite Micro `GreedyMemoryPlanner`
    strategy: sort buffers largest-first (ties broken by first-use then name), place each in
    the lowest-offset gap that fits among already-placed buffers with overlapping lifetime
    (first fit).
  - `best_fit_by_lifetime` (`mcugrad/planner/heuristic.py`) — same size-desc order, but picks
    the least-waste gap instead of the first that fits.
  - `hill_climb` (`mcugrad/planner/heuristic.py`) — starts from the greedy order, does random
    pairwise swaps of *processing order* (2000 iters, seeded), keeps a swap iff peak doesn't
    get worse, stops early once it hits the lower bound.
  - `lower_bound` (`mcugrad/planner/heuristic.py`) — max over op indices `t` of the sum of
    (alignment-rounded) sizes of buffers live at `t`; a valid lower bound because those buffers
    must all be resident simultaneously.
- `mcugrad.planner.memmap`: `render_ascii` (rows = buffers, columns = op index, `#` = live) and
  `render_svg` (x = op index, y = address, one rect per buffer) diagrams of a `Plan`.
- `mcugrad.planner.compare(buffers)` runs every registered strategy plus the lower bound and
  returns `{strategy: peak_bytes}`.

## Verification

```
python3 -m pytest -q tests/test_planner.py
......................................                                   [100%]
38 passed in 0.29s
```

Covers: every strategy validated (`check_plan`) and checked `peak >= lower_bound` and
alignment on 8 seeds of 40 random buffers each; hill_climb never worse than greedy on those
same seeds; a hand-built CNN activation chain with a known-optimal peak (largest adjacent pair
of activations) where the lower bound, hill_climb, and greedy are all checked against it;
alignment round-up; overlap/misalignment detection in `check_plan`; `intervals_from_uses`
(including the "consumed before produced" error path); unknown-strategy error; and that
`render_ascii`/`render_svg` produce well-formed, bounded-width output including on an empty
buffer list.

## Bench: two target networks

`bench/bench_planner.py` hand-derives buffer lifetimes from the two target networks' layer
shapes (NHWC int8 activations, batch 1; each op consumes one input buffer and produces one
output buffer; `flatten`/reshape-to-fc is a pure alias and adds no buffer). This is a
stand-in for a real IR: once `mcugrad/ir/trace.py` + codegen build `Buffer`s from a traced
graph, this hand-built list is replaced by that IR-driven planner input.

- **mnist_cnn**: `28x28x1` input -> conv `28x28x8` -> pool `14x14x8` -> conv `14x14x16` ->
  pool `7x7x16` -> flatten (alias) -> fc `10`. 6 buffers.
- **cifar_mobilenet**: `32x32x3` input -> conv `32x32x16` -> six `[depthwise, pointwise]`
  blocks (channels `16->32` stride2 `16x16`, `32->32`, `32->64` stride2 `8x8`, `64->64`,
  `64->128` stride2 `4x4`, `128->128`) -> avgpool `1x1x128` -> fc `10`. 16 buffers.

```
== mnist_cnn (6 buffers) ==
strategy      peak bytes   % over LB
best_fit            7840        0.0%
greedy              7840        0.0%
hill_climb          7840        0.0%
lower_bound          7840        0.0%

== cifar_mobilenet (16 buffers) ==
strategy      peak bytes   % over LB
best_fit           20480        0.0%
greedy             20480        0.0%
hill_climb          20480        0.0%
lower_bound         20480        0.0%
```

Both networks are a single linear op chain (each buffer overlaps only its immediate neighbor),
so the theoretical lower bound is just the largest adjacent-pair sum, and every strategy
(including plain size-desc greedy) reaches it — there's no fragmentation to avoid when at most
two buffers are ever live at once. The gap between greedy/best-fit/hill-climb should widen once
the IR has real branchy graphs (e.g. residual/skip connections) with more concurrently-live
buffers; `bench/bench_planner.py` and `tests/test_planner.py::test_cnn_chain_known_optimum`
already exercise a case (the 7-buffer chain in the test suite) that behaves the same way, and
`test_random_plans_valid`/`test_hill_climb_never_worse_than_greedy` cover 8 seeds of 40 buffers
with randomized, overlapping lifetimes where greedy is not automatically optimal.

Raw numbers: [`results/planner.csv`](planner.csv) (schema: [`schema.md`](schema.md#plannercsv)).

## Diagrams

Memory maps for `hill_climb` and `greedy` on both networks (x = op index, y = address):

- [`results/figures/memmap_mnist_cnn_hill_climb.svg`](figures/memmap_mnist_cnn_hill_climb.svg)
- [`results/figures/memmap_mnist_cnn_greedy.svg`](figures/memmap_mnist_cnn_greedy.svg)
- [`results/figures/memmap_cifar_mobilenet_hill_climb.svg`](figures/memmap_cifar_mobilenet_hill_climb.svg)
- [`results/figures/memmap_cifar_mobilenet_greedy.svg`](figures/memmap_cifar_mobilenet_greedy.svg)

ASCII map, `mnist_cnn` / `hill_climb` (identical to `greedy` here — see above):

```
peak=7840 align=16 ops=0..6
                 0123456
buf1     0-6272 |.##....|
buf3     0-3136 |...##..|
buf5     0-10   |.....##|
buf4  3136-3920 |....##.|
buf0  6272-7056 |##.....|
buf2  6272-7840 |..##...|
```

## Notes
- `check_plan` was an O(n^2) pairwise overlap scan when M4 was tagged. It is now a sweep over
  lifetimes that checks each buffer only against buffers still live
  (O(n log n + n * max_live), `mcugrad/planner/liveness.py`),
  checked against the brute-force pairwise oracle on random valid and broken plans
  (`tests/test_planner.py::test_check_plan_matches_pairwise_oracle`).
- `lower_bound` assumes byte-alignment padding of each buffer independently, which is what the
  strategies also do, so it's a tight bound for this planner (not a bound on some hypothetical
  unaligned packer).

## Addendum — planner input is now the real IR, and `no_planner` is a strategy

The hand-derived buffer lists above were, as the header says, a stand-in. `bench/bench_planner.py`
now builds its input the way codegen does: load the trained checkpoint, `trace -> passes.optimize
-> codegen.build_buffers` (int8 activation bytes; graph input/output live outside the arena).
`results/planner.csv` was regenerated from that, plus a new `no_planner` strategy
(`mcugrad.planner.heuristic.no_planner`: one dedicated 16-byte-aligned slot per tensor, nothing
reused) that the schema already reserved and the ablations needed.

```
python3 bench/bench_planner.py            # seconds -- no dataset pass

== mnist_cnn (6 buffers) ==            == cifar_mobilenet (14 buffers) ==
strategy      peak bytes   % over LB   strategy      peak bytes   % over LB
best_fit            7840        0.0%   best_fit           20480        0.0%
greedy              7840        0.0%   greedy             20480        0.0%
hill_climb          7840        0.0%   hill_climb         20480        0.0%
no_planner         13328       70.0%   no_planner         66688      225.6%
lower_bound          7840        0.0%  lower_bound         20480        0.0%
```

The three real strategies land on exactly the hand-derived 7840 / 20480 — the stand-in was
right, and M6 had already cross-checked the same peaks from the emitted arena. What the real IR
changes is the buffer *count*: `mnist_cnn` still has 6 (the two NCHW/NHWC `transpose`s take the
place of the input/output buffers the hand list counted) and `cifar_mobilenet` has 14, not 16,
because the graph input and the `fc` output are caller-owned. The memory-map figures under
`results/figures/` were regenerated and now carry real value names (`relu`, `maxpool2d_1`, ...)
instead of `buf0..buf5`. `no_planner` is what `results/ABLATIONS.md` quotes for the planner-off
column.
---

## Residual model, added later

M4 predicted that "the gap between greedy/best-fit/hill-climb should widen once the IR has real
branchy graphs (e.g. residual/skip connections)". `mcugrad.models.cifar_resnet_tiny` (added
after M6: stem conv + three residual blocks, 78,042 params, NHWC, batch 1) is that graph, and
the prediction did **not** hold. Its buffers are not hand-derived: `bench/bench_planner.py`
traces the model, runs the pass pipeline, and takes the arena buffers straight from
`mcugrad.codegen.emit.build_buffers` (int8, so 1 byte/element).

```
== cifar_resnet_tiny (13 buffers) ==
strategy      peak bytes   % over LB
no_planner        114752      133.5%
best_fit           49152        0.0%
greedy             49152        0.0%
hill_climb         49152        0.0%
lower_bound        49152        0.0%
```

Each residual block does keep three buffers concurrently live (the skip, the block's first conv
output, and the block's second conv output) instead of the two a straight chain keeps — but at
the peak (op 3, the first block's add) the three live buffers are 16384 + 16384 + 16384 B, and
every activation in the net is a power-of-two multiple of the 16-byte alignment. They tile the
arena exactly, so all three strategies still land on the liveness lower bound. Fragmentation,
not concurrency, is what separates the strategies, and none of the three target networks has
any. What the residual model does buy is the `no_planner` contrast: one dedicated buffer per
tensor costs 114,752 B, so planning saves **2.33x** here versus 1.60x on `mnist_cnn` and 3.41x
on `cifar_mobilenet`.

`tests/test_planner.py::test_strategies_can_differ` pins two hand-built lifetime sets that do
separate the strategies, so the claim that they are distinct algorithms stays tested:

| set | greedy | best_fit | hill_climb | lower bound |
|---|---|---|---|---|
| 9-buffer adversarial | 2096 | 2272 | 1488 | 1488 |
| 3-block skip-connection shape, non-power-of-two sizes | 1520 | 1520 | 1184 | 1184 |

Diagrams: [`memmap_cifar_resnet_tiny_hill_climb.svg`](figures/memmap_cifar_resnet_tiny_hill_climb.svg),
[`memmap_cifar_resnet_tiny_greedy.svg`](figures/memmap_cifar_resnet_tiny_greedy.svg) (identical,
as the table above implies). Raw numbers: [`results/planner.csv`](planner.csv), which now also
carries the `no_planner` row for every model (schema: [`schema.md`](schema.md#plannercsv)).

The model is random-init ("randinit") everywhere it appears — there is no CIFAR-10 training run
for it, and no accuracy is reported. What it is used for is compiler coverage:
`tests/test_codegen.py::test_traced_residual_model_c_matches_sim` takes it through
trace -> passes -> calibrate -> quantize -> emit -> `cc -std=c99 -Wall -Wextra -pedantic -Werror`
and checks the generated C against `mcugrad.quant.sim` byte for byte on 50 random inputs. Its
three residual `add` nodes are the first `mg_add_s8` calls in generated C that come from a real
traced model rather than a hand-built test graph.
