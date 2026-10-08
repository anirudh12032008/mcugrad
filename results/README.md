# results/

Committed measurements. Nothing here is hand-edited; every file is produced by a script in
`bench/` (see the table below and the `Makefile`). Schemas: [`schema.md`](schema.md). A cell reading
`PENDING DEVICE` means the harness exists but the board run has not happened yet; no board has been
attached, so every latency / accuracy / stack / clock cell of `device.csv` is `PENDING DEVICE`
([`docs/DEVICE_RUNBOOK.md`](../docs/DEVICE_RUNBOOK.md) fills them).

## CSVs

| file | producer | what |
|---|---|---|
| `train_curves.csv` | `bench/train.py` | per-epoch curves of every run in `logs/` |
| `quant.csv` | `bench/bench_quant.py` (`make m5-quant`) | fp32 vs int8 accuracy, per-layer sensitivity |
| `planner.csv` | `bench/bench_planner.py` | arena size per planner strategy vs lower bound |
| `ir.csv` | `bench/bench_ir.py` | per-pass node counts and equivalence vs eager fp32 |
| `host_bitexact.csv` | `bench/bench_codegen.py` | generated C vs `quant.sim`, byte for byte |
| `codegen.csv` | `bench/bench_codegen.py` (`make m6-codegen`) | int8 accuracy, arena, model.c size per emitted model (incl. `_nofuse`) |
| `device.csv` | `bench/collect_static.py` | one row per board x runtime x model; static cells from linked ELFs, rest `PENDING DEVICE` |
| `emulated.csv` | `bench/run_emulated.py` (`make emu`) | QEMU correctness + instruction counts (not latency) |
| `scale_rounding.csv` | `bench/bench_scale_rounding.py` | float64- vs float32-scale quantization diff |
| `fuzz_codegen.csv` | `bench/fuzz_codegen.py` (`make fuzz`) | one row per random-CNN compiler fuzz case |
| `sizes/linkmap.csv` | `bench/collect_linkmap.py` | flash attribution (model/runtime/platform/testset) from linker maps |
| `falldetect.csv`, `falldetect_activity.csv`, `falldetect.md` | `bench/eval_falls.py` | fall detector (`fall_cnn`, SisFall): event-level detection and false alarms of the emitted C, per split and activity |
| `falldetect_device.csv` | `bench/parse_falldetect_log.py` | fall detector on the device (inference time, memory headroom, current, mattress falls, false alarms); `PENDING DEVICE` until measured |

## Everything else

- `MILESTONE_N.md`: what was measured at milestone N and how to reproduce it (`MILESTONE_9.md` covers the post-M8 work: training campaign, emulation, link-map attribution, fuzzing, scale rounding). Doc prose numbers are checked against `paper/tables/numbers.tex` by `make check-docs`.
- `ABLATIONS.md`: fusion / planner ablation notes (`make ablations`).
- `logs/<run>.jsonl`: per-epoch training logs (header line + one JSON object per epoch); `logs/host/`, `logs/emu/` host and QEMU benchmark logs; `logs/device/<board>_<model>.log` captured UART logs (none yet).
- `sizes/`: verbatim `size -A` / `idf.py size` output per board/model/runtime, `LINKMAP.md`, `linkmap.csv`; see `sizes/README.md`.
- `notes/`: `emulation.md`, `fuzz_codegen.md`, `tflm_mismatch.md`, `onnx2c_baseline.md`, `esp32s3_build.md`.
- `weights/`: trained `.mcg` checkpoints; `figures/`: PNG+PDF from `bench/make_figures.py`.

Paper tables and macros are regenerated from these files by `bench/make_tables.py` into `paper/tables/`
(`make -C paper tables pdf`).
