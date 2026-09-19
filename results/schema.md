# results/ CSV schemas

Every CSV is written by a script under `bench/`, never hand-edited. Header row is exact
(column order matters: `bench/make_tables.py` and `bench/make_figures.py` read by name but
the schema is the contract). Missing measurements are the literal string `PENDING DEVICE`,
never a guessed number. Sizes are bytes (integers); times are the unit named in the column.

## train_curves.csv
One row per (run, epoch). Mirrors `results/logs/<run>.jsonl`.

| column | type | meaning |
|---|---|---|
| run | str | run id, same as the jsonl basename |
| dataset | str | `mnist` / `cifar10` |
| model | str | model id (e.g. `lenet5`, `cnn_small`) |
| seed | int | `mcugrad.seed(n)` value |
| epoch | int | 1-based |
| train_loss | float | mean loss over the epoch |
| train_acc | float | fraction in [0,1] |
| val_acc | float | fraction in [0,1] |
| wall_s | float | cumulative wall-clock seconds at end of epoch |

## quant.csv
One row per (model, dataset, scheme, layer). Model-level accuracies are repeated on every
row; `layer` = `all` gives the full-model row, other rows quantize only that layer to
attribute accuracy drop.

| column | type | meaning |
|---|---|---|
| model | str | |
| dataset | str | |
| scheme | `per_channel` / `per_tensor` | weight quantization granularity |
| calib_n | int | number of calibration images |
| fp32_acc | float | fp32 test accuracy, fraction |
| int8_acc | float | bit-exact int8 simulator test accuracy, fraction (full model) |
| layer | str | `all` or the layer name |
| per_layer_acc_drop | float | fp32_acc minus accuracy with only `layer` quantized (fraction); equals fp32_acc-int8_acc for `layer=all` |

## planner.csv
One row per (model, strategy).

| column | type | meaning |
|---|---|---|
| model | str | |
| strategy | str | `greedy` / `best_fit` / `hill_climb` / `no_planner` (one buffer per tensor) |
| peak_bytes | int | arena peak from `mcugrad.planner.plan` |
| lower_bound_bytes | int | `heuristic.lower_bound`, same for all strategies of a model |

## device.csv
One row per measured configuration. `n` inferences per measurement; medians reported.

| column | type | meaning |
|---|---|---|
| board | str | `rp2040` / `esp32s3` |
| runtime | `mcugrad` / `tflm` | |
| model | str | |
| quant | str | `int8` / `fp32` |
| fusion | `on` / `off` | conv+bn+relu fusion pass |
| planner | `on` / `off` | memory planner (off = one buffer per tensor) |
| n | int | inferences timed |
| acc | float | on-device accuracy over the timed set, fraction |
| cycles_median | int | median cycle count (DWT / ccount) |
| us_median | float | median microseconds per inference |
| arena_bytes | int | tensor arena size |
| static_ram_bytes | int | .data + .bss from the map file |
| flash_bytes | int | .text + .rodata from the map file |
| stack_bytes | int | high-water mark (stack painting) |
| clock_hz | int | core clock during measurement |

## host_bitexact.csv
One row per model: generated C (host build) vs `mcugrad.quant.sim` logits.

| column | type | meaning |
|---|---|---|
| model | str | |
| n_images | int | images compared |
| mismatches | int | images whose argmax or int8 logits differ (must be 0) |

## ir.csv
One row per (model, pass stage), written by `bench/bench_ir.py`. `stage` = `traced` (raw
trace) then the cumulative pipeline `fold_const`, `fold_bn`, `fuse`, `layout`, `dce`
(`dce` = fully optimized). Reference is eager fp32 with the pure-Python kernels
(`USE_C` off) so the `traced` row can be byte-identical. `cifar_mobilenet_randinit` uses
random-init weights and random inputs (no CIFAR-10 checkpoint yet); its `argmax_agree`
is still meaningful, its accuracy is not reported.

| column | type | meaning |
|---|---|---|
| model | str | `mnist_cnn` (from `results/weights/mnist-sgd-s0.mcg`) / `cifar_mobilenet_randinit` |
| stage | str | `traced` / `fold_const` / `fold_bn` / `fuse` / `layout` / `dce` |
| n_nodes | int | nodes in the graph after this stage |
| n_consts | int | consts in the graph after this stage (dce drops the pre-fold originals) |
| bitexact_mismatches | int | output elements whose f32 value differs from eager (0 = bit-identical) |
| max_rel_err | float | max over elements of \|interp - eager\| / \|eager\| |
| argmax_agree | int | images whose interp argmax equals the eager argmax |
| n_images | int | images compared |
