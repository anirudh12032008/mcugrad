# results/ CSV schemas

Every CSV is written by a script under `bench/`, never hand-edited. `results/ABLATIONS.md`
is likewise generated, by `bench/bench_ablations.py`. Header row is exact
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
attribute accuracy drop. `bench/bench_quant.py --model <m>` replaces the rows of `<m>` and
carries every other model's rows through verbatim. The number of test images is *not* a
column (it differs per model: the pure-Python fp32 interpreter is ~60 ms/image for
`mnist_cnn` and ~1 s/image for `cifar_mobilenet`); it is stated per model in
`results/MILESTONE_5.md`.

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
One row per (model, strategy). Buffers come from the real IR of the trained checkpoints
(`trace -> passes.optimize -> codegen.build_buffers`), sized as int8 activation bytes;
graph input/output live outside the arena. `hill_climb` is the strategy codegen emits.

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
| runtime | `mcugrad` / `tflm` / `tflm_ref` | `tflm` links the vendor-optimized int8 kernels (CMSIS-NN on RP2040, ESP-NN on ESP32-S3); `tflm_ref` is the same `.tflite` and interpreter built with `-DTFLM_KERNELS=reference` (TFLM's portable reference kernels). `onnx2c` is the same int8 graph exported as ONNX QDQ (`bench/export_onnx.py`) and compiled to C by onnx2c (`firmware/onnx2c/`, `results/notes/onnx2c_baseline.md`). Each runtime's evidence files live in its own subdirectory: `results/sizes/<runtime>/`, `results/logs/device/<runtime>/` (none for `mcugrad`) |
| model | str | |
| quant | str | `int8` / `fp32` / `int8_qdq` (onnx2c: int8 weights, biases and activations with mcugrad's scales and zero points, float32 arithmetic between Quantize/DequantizeLinear) |
| fusion | `on` / `off` | conv+bn+relu fusion pass. `off` rows come from `firmware/generated/<model>_nofuse/`; their evidence files keep that directory name (`results/sizes/<board>_<model>_nofuse.size`, `results/logs/device/<board>_<model>_nofuse.log`), while the `model` column stays the bare model id -- `bench/collect_static.size_stem()` is the mapping |
| planner | `on` / `off` | memory planner (off = one buffer per tensor) |
| n | int | inferences timed |
| acc | float | on-device accuracy over the timed set, fraction |
| cycles_median | int | median over `BENCH_RUNS` (default 5) passes of the test set of each pass's per-image median cycle count (DWT / ccount); per-pass values are in the UART key `cycles_run_medians` |
| us_median | float | same reduction in microseconds per inference (`us_run_medians`) |
| arena_bytes | int | tensor arena size (onnx2c: sum of its static tensor unions, `MODEL_ARENA_BYTES` in `firmware/onnx2c/models/<model>/model.h`, already inside `static_ram_bytes`) |
| static_ram_bytes | int | live RAM the link fixes: `.data + .bss` plus the small RAM sections beside them (RP2040: `.ram_vector_table`; ESP32-S3: `.dram0.data + .dram0.bss + .noinit`). Equals what the board prints from its linker symbols. Not counted: heap, stack reservations, ESP32 IRAM code |
| flash_bytes | int | image in flash: `.text + .rodata` plus the flash copy of `.data` and the boot/metadata sections (RP2040: `.boot2`, `.binary_info`; ESP32-S3: `.iram0.*`, `.flash.*`, `.rtc.*` text). Equals `idf.py size` "Total image size" on ESP32-S3. Section sets: `bench/collect_static.py`, `results/sizes/README.md` |
| stack_bytes | int | high-water mark (stack painting) |
| clock_hz | int | core clock during measurement |

## host_bitexact.csv
One row per model: generated C (host build) vs `mcugrad.quant.sim` logits.

| column | type | meaning |
|---|---|---|
| model | str | `mnist_cnn` and `cifar_mobilenet` (trained checkpoints), plus `cifar_mobilenet_randinit` (random weights, kernel coverage only). A `<model>_nofuse` row is the same checkpoint, calibration set and test images emitted with `ir.passes.fuse` removed (`bench/bench_codegen.py --fusion off`) |
| n_images | int | images compared |
| mismatches | int | images whose argmax or int8 logits differ (must be 0) |

## codegen.csv
One row per emitted model, written by `bench/bench_codegen.py` (which also writes
`host_bitexact.csv`). A run rewrites only the rows of the models it built and carries the rest
through verbatim. This is what the compiler measured about the C it just wrote into
`firmware/generated/<model>/`, and it is where `bench/bench_ablations.py` reads the fusion
on/off accuracies from.

| column | type | meaning |
|---|---|---|
| model | str | emitted model name = the `firmware/generated/` subdirectory (`<model>_nofuse` for a fusion-off build) |
| fusion | `on` / `off` | whether `ir.passes.fuse` ran |
| n | int | test images verified against the int8 simulator |
| testset_n | int | images baked into `testset.c` (flash); `<= n` |
| mismatches | int | images whose C logits differ from the simulator (must be 0) |
| int8_acc | float | argmax accuracy of the emitted C over the `n` verified images, fraction |
| arena | int | `MODEL_ARENA_BYTES` (planner peak, `hill_climb`) |
| lower_bound | int | `planner.lower_bound` over the same buffers |
| model_c_bytes | int | size of the emitted `model.c` source |
| weight_bytes | int | bytes of all int8/int32 consts the graph carries (weights + biases) |
| n_ops | int | nodes emitted as C ops (`reshape`/`flatten` alias, so they are excluded) |

## falldetect.csv
Written by `bench/eval_falls.py`: the emitted `fall_cnn` C model replayed over whole SisFall
trials with the firmware's policy (firmware/falldetect). Rewritten in full on every run. Long
format: one row per (split, policy, metric).

| column | type | meaning |
|---|---|---|
| split | `val` / `test` | subject-disjoint SisFall split (`mcugrad.data.sisfall.SPLITS`) |
| policy | str | `dataset` = split sizes (`subjects`, `trials`, `fall_trials`, `windows`, `fall_windows`; also for `train`); `window` = one inference per pre-cut window; `k<K>` = alarm after K consecutive fall windows; `_selected` marks the K chosen on val |
| metric | str | window: `n`, `accuracy`, `sensitivity`, `specificity`. k<K>: `fall_trials`, `sensitivity` (fall trials with an alarm within 4 s after the impact), `pre_impact_alarms`, `adl_trials`, `adl_trials_with_false_alarm`, `specificity` (1 - that share), `adl_hours`, `false_alarms_per_hour`; for the selected K also `young_<m>` / `elderly_<m>` over SA / SE subjects only (omitted where a group has no falls or no activities) |
| value | number | the metric; fractions in [0, 1] |

## falldetect_device.csv
Written by `bench/parse_falldetect_log.py` from `results/logs/device/falldetect_<board>.log`
(serial log with `FD_STATS` lines) and `results/logs/device/falldetect_<board>_bench.csv`
(multimeter readings and counts, procedure in `results/notes/falldetect_device.md`). Rewritten in
full on every run; a metric without a source value reads `PENDING DEVICE`.

| column | type | meaning |
|---|---|---|
| board | str | `esp32`, `esp32s3` |
| metric | str | `cpu_mhz`, `infer_us_min/mean/max`, `infer_n`, `stack_free_min`, `heap_free_min`, `current_idle_ma`, `current_alarm_ma`, `battery_mah`, `falls_attempted`, `falls_detected`, `wear_minutes`, `false_alarms`, `alert_delay_s`, `battery_life_h` (derived) |
| value | number or `PENDING DEVICE` | |
| unit | str | |
| source | str | the input file the value came from, or `derived` |
| what | str | one-line description |

## falldetect_seeds.csv
Written by `bench/eval_falls.py --seeds RUN...`: the event-level and window-level metrics of
`falldetect.csv` for several training runs, each quantized, compiled and evaluated the same way,
with K chosen per run on val.

| column | type | meaning |
|---|---|---|
| run | str | training run (`results/weights/<run>.mcg`, `results/logs/<run>.jsonl`) |
| k | int | K chosen on val for this run |
| split | `val` / `test` | |
| metric | str | the `k<K>` metrics of `falldetect.csv`, plus `window_<m>` for its window metrics |
| value | number | |

## falldetect_activity.csv
Written by `bench/eval_falls.py`, selected K only: one row per (split, SisFall activity code).

| column | type | meaning |
|---|---|---|
| split | `val` / `test` | |
| code | str | `D01`..`D19` (activities of daily living) or `F01`..`F15` (falls) |
| kind | `adl` / `fall` | |
| trials | int | recordings of that code in the split |
| rate | float | fall: share detected; adl: share with at least one false alarm |

## ir.csv
One row per (model, pass stage), written by `bench/bench_ir.py`. `stage` = `traced` (raw
trace) then the cumulative pipeline `fold_const`, `fold_bn`, `fuse`, `layout`, `dce`
(`dce` = fully optimized). Reference is eager fp32 with the pure-Python kernels
(`USE_C` off) so the `traced` row can be byte-identical. `cifar_mobilenet_randinit` uses
random-init weights and random inputs; its `argmax_agree` is still meaningful, its
accuracy is not reported. `cifar_mobilenet` is the trained checkpoint on real CIFAR-10
test images.

| column | type | meaning |
|---|---|---|
| model | str | `mnist_cnn` (`results/weights/mnist-sgd-s0.mcg`) / `cifar_mobilenet` (`results/weights/cifar10-sgd-s0.mcg`) / `cifar_mobilenet_randinit` |
| stage | str | `traced` / `fold_const` / `fold_bn` / `fuse` / `layout` / `dce` |
| n_nodes | int | nodes in the graph after this stage |
| n_consts | int | consts in the graph after this stage (dce drops the pre-fold originals) |
| bitexact_mismatches | int | output elements whose f32 value differs from eager (0 = bit-identical) |
| max_rel_err | float | max over elements of \|interp - eager\| / \|eager\| |
| argmax_agree | int | images whose interp argmax equals the eager argmax |
| n_images | int | images compared |

## scale_rounding.csv

Written by `bench/bench_scale_rounding.py`. One row per (checkpoint, fusion): the same graph and
calibration ranges quantized with float64 scales (legacy) and with float32-rounded scales (shipped,
TFLM-identical), both run through the bit-exact simulator (C kernels).

| column | meaning |
|---|---|
| label | checkpoint stem (`results/weights/<label>.mcg`) or `<arch>-randinit-s<seed>`; `-nofuse` suffix when fusion is off |
| model, trained, seed, fusion | architecture, 1 if trained weights, seed, `on`/`off` |
| n_images | test images evaluated (full test set for trained, first 1000 for randinit) |
| n_mults, mults_diff | requantization (multiplier, shift) pairs in the graph, and how many differ |
| max_rel_mult_diff | largest relative difference between a differing pair's real multipliers |
| weights_diff, bias_diff, zp_diff | differing int8 weights, int32 biases, zero points (expected 0) |
| images_logit_diff, logits_diff, max_abs_logit_diff | images with any differing int8 logit; differing logits; largest |diff| in LSB |
| argmax_flips | images whose predicted class differs |
| acc_f64, acc_f32 | accuracy of each variant |
| act_n, acts_total, acts_diff | on the first act_n images: every int8 activation (all node outputs) and how many differ |
| first_div_elems | summed over those images: differing elements at the first node where the runs diverge |

## fuzz_codegen.csv
One row per fuzz seed, written by `bench/fuzz_codegen.py` (`make fuzz`), which rewrites the whole
file. Each seed is a random small CNN (random weights and data: tests the compiler, never
accuracy) taken through trace -> passes -> calibrate -> quantize -> emit -> `cc -Werror`; method in
`results/notes/fuzz_codegen.md`.

| column | type | meaning |
|---|---|---|
| seed | int | generator seed (`fuzz_codegen.generate(seed)` rebuilds the model exactly) |
| layout | `NCHW` / `NHWC` | layout the model was authored in |
| batch | int | N of the graph input |
| fuse | 0 / 1 | whether `ir.passes.fuse` ran |
| per_channel | 0 / 1 | weight quantization granularity |
| input_shape | str | e.g. `1x3x8x8`, in the authored layout |
| n_nodes | int | nodes in the int8 graph |
| op_mix | str | `op:count;...` over the int8 graph |
| features | str | `feature:count;...`: generator choices (kernel sizes, stride, padding, groups, BN, residual, pad value, ...) and the C conv kernel each conv selects (`kernel:mg_...`) |
| stage | str | `ok`, `mismatch`, or the stage that raised (`trace`, `optimize`, `calibrate`, `ir_semantics`, `quantize`, `emit`, `compile`, `run`) |
| error | str | exception text when `stage` is neither `ok` nor `mismatch` |
| compile_ok | 0 / 1 | model.c built with `-std=c99 -Wall -Wextra -pedantic -Werror` |
| n_inputs | int | int8 inputs run (uniform random bytes + the quantized calibration inputs) |
| n_mismatched_inputs | int | inputs whose C output differs from `quant.sim.run_int8` in any byte (must be 0) |
| n_mismatched_logits | int | output bytes that differ, summed over inputs (must be 0) |
| n_logits | int | output bytes compared, summed over inputs |
| ir_vs_eager_rel_err | float | max |optimized fp32 IR - eager model| / max |eager| on one calibration input (fails the case above 1e-3) |
| fp32_max_err_lsb | float | report-only: max |dequant(C) - fp32 IR| over the calibration inputs, in output LSBs |
| fp32_argmax_agree | `a/b` | report-only: rows whose argmax agrees between the C and the fp32 IR (2-D outputs) |
| wall_s | float | seconds for the whole case on this host |

## emulated.csv
One row per (isa, runtime, model), written by `bench/run_emulated.py` (`make emu`), which merges rows by that key.
**QEMU results: correctness and retired-instruction counts, never device latency, never in `device.csv`.**
Full column semantics and the machine/CPU choices: `results/notes/emulation.md`.

| column | meaning |
|---|---|
| isa | `armv6m` or `xtensa-lx7` |
| emulator, machine, cpu | QEMU binary, `-M` machine (plus memory overrides), CPU model |
| runtime, kernels | `mcugrad` / `tflm`; `kernels` is `mcugrad` or `tflm-reference` |
| model, fusion | dir under `firmware/generated/`; `fused` / `nofuse` |
| n, correct, acc | test images, argmax-correct count, accuracy |
| argmax_agree_vs_host, logits_identical_vs_host | `x/n` images whose argmax / whole int8 logit vector equals the host build's |
| instr_median, instr_mean, instr_min, instr_max | per-image instruction counts (one pass, `BENCH_RUNS=1`) |
| instr_unit | `insn` (exact retired instructions) or `insn=25xCCOUNT@icount0` (Xtensa) |
| stack_bytes | stack high-water mark of the emulated run |
| qemu_version, toolchain | exact versions |
| log | raw log under `results/logs/emu/` |

## sizes/linkmap.csv
Written by `bench/collect_linkmap.py` from the GNU ld maps of the firmware links; human-readable form in
`results/sizes/LINKMAP.md`. One row per (target, runtime, model, group). The group sums of a link equal its
committed `results/sizes/**.size` total to the byte (the script refuses to write otherwise).

| column | meaning |
|---|---|
| target | `rp2040` or `esp32s3` |
| runtime | `mcugrad`, `tflm`, `tflm_ref`, `onnx2c` |
| model | model directory name (`_nofuse` suffix = fusion off) |
| group | `model` (constants), `runtime` (code that executes the model), `platform` (SDK, libc, harness), `testset` |
| flash_bytes, ram_bytes | bytes charged to the group in flash / static RAM |
| source | `linkmap` |

## energy.csv
One row per (board, runtime, model): energy per inference measured on the bench, written only by
`bench/energy.py` from a raw instrument export under `results/logs/energy/` (procedure and wiring:
`docs/ENERGY_PROCEDURE.md`). No row exists until a board has been measured: cells that could not be
measured are absent, never guessed. `bench/energy.py` replaces the row with the same
`board, runtime, model` and keeps the others.

Energy per inference = integral of v*i (trapezoid rule) over one marker-high window; a window runs
from the first sample with the firmware's marker GPIO high to the first low sample after it (RP2040
GP15, ESP32-S3 GPIO4; high only around the timed inferences, `BENCH_RUNS` passes over `n` images).
`v` is the instrument's voltage column when the export has one, else `supply_v`. No idle
subtraction: the figure is total board+SoC energy during the inference.

| column | type | meaning |
|---|---|---|
| board | str | `rp2040` / `esp32s3` |
| runtime | str | as in `device.csv` |
| model | str | |
| n | int | images per pass (`--expect-n`; the window count is checked against `n * runs`) |
| runs | int | timed passes (`--expect-runs`, `BENCH_RUNS`) |
| energy_uj_median | float | median over all `n * runs` windows, microjoules |
| energy_uj_min, energy_uj_max | float | extremes over the same windows, microjoules |
| power_mw_mean | float | total window energy / total window time, milliwatts |
| supply_v | float | mean of the measured voltage over the windows, or `--supply-v` (default 3.3) if the export has no voltage column |
| instrument | `ppk2` / `joulescope` | |
| sample_rate_hz | int | `(rows - 1) / (t_last - t_first)` of the raw file |
| commit | str | firmware commit that was measured (`--commit`, default `git rev-parse --short HEAD`) |
| date | str | `YYYY-MM-DD` of the ingest (`--date`) |
| log | str | raw export, relative to the repo root |

Checks (`bench/energy.py` exits non-zero and writes nothing): no marker edges; capture ends with the
marker high; any window with fewer than 2 marker-high samples; window count != `n * runs`; writing
without `--expect-n/--expect-runs`. Warning only (stderr and `<raw>.summary.json`, key `warnings`):
median window width differs from `--us-median` (the same session's serial `us_median`) by more than
1%. `<raw>.summary.json` (same stem as the raw file) also records the parse format, window-width
min/median/max in microseconds and the sample rate. Raw formats: `generic` (`t_s,i_a[,v_v],marker`)
is ours; the `ppk2` and `joulescope` parsers are written from the apps' documented column names
but unverified against a real export.
