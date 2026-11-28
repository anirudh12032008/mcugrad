# bench/

Scripts that produce `results/*.csv`, `results/figures/*` and `paper/tables/*.tex`.
Schemas for every CSV: `results/schema.md`. Never hand-edit outputs.

| script | make target | writes |
|---|---|---|
| `train.py` | `m2-mnist` | `results/logs/<run>.jsonl`, `results/train_curves.csv`, `results/weights/*.mcg` |
| `bench_ir.py` | | `results/ir.csv` |
| `bench_planner.py` | | `results/planner.csv`, memory-map figures |
| `bench_quant.py` | `m5-quant`, `m5-quant-cifar` | `results/quant.csv` |
| `bench_codegen.py` | `m6-codegen` | `results/codegen.csv`, `results/host_bitexact.csv`, `firmware/generated/*` (incl. `_nofuse`) |
| `bench_ablations.py` | `ablations` | `results/ABLATIONS.md` |
| `bench_ops.py` | | Python vs C training-kernel timing (stdout) |
| `profile_train.py` | | fp32 training step: C-kernel vs Python time split, cProfile top-N, parameter sha256 to check bit-identical training (stdout) |
| `profile_ops.py` | | per-op host profile of a generated `model.c` (stdout) |
| `bench_scale_rounding.py` | | `results/scale_rounding.csv` |
| `check_doc_numbers.py` | `check-docs`, `lint` | fails if a `<!-- macro:NAME -->VALUE` annotation in `docs/*.md` or `README.md` differs from `paper/tables/numbers.tex` |
| `fuzz_codegen.py` | `fuzz` | `results/fuzz_codegen.csv`, `results/notes/fuzz_codegen.md` |
| `gpu/fuzz_cuda.py` | `gpu-fuzz` | `results/gpu_fuzz_<target>*.csv` (CUDA backend vs interp / int8 sim) |
| `gpu/bench_gpu.py`, `gpu/torch_baseline.py`, `gpu/bench_cpu.py` | `gpu-colab`, `gpu-cpu` | `results/gpu_bench_*.csv` |
| `gpu/profile_gpu.py` | `gpu-colab` | `results/gpu_profile.csv`, `results/gpu_opts.csv` |
| `gpu/report.py` | `gpu-report` | `results/GPU_MILESTONE_{2..6}.md` |
| `gpu/run_all.sh` | `gpu-colab` | all of the above on a CUDA GPU, zipped to `gpu_results.zip` |
| `check_generated_c.sh` | | compile-only proof of every `firmware/generated/*/model.c` (host and ARM) |
| `collect_static.py` | `m7-firmware`, `m8-tflm` | `results/device.csv`: static cells from `results/sizes/`, timing cells from captured logs in `results/logs/device/` |
| `collect_linkmap.py` | | `results/sizes/linkmap.csv`, `results/sizes/LINKMAP.md` |
| `export_tflite.py` (+ `tflite_export/`), `compare_tflm_host.py` | `m8-tflm` | `firmware/tflm/models/*`; per-image TFLM vs mcugrad host check |
| `export_onnx.py`, `compare_onnx2c_host.py` | | `firmware/onnx2c/models/*`; onnx2c host check |
| `run_emulated.py` | `emu` | `results/emulated.csv`, `results/logs/emu/` |
| `make_tables.py` (stdlib only) | `make -C paper tables` | `paper/tables/*.tex` including the `numbers.tex` macros |
| `make_figures.py` (matplotlib) | | `results/figures/*.{png,pdf}` |
| `tex2md.py` | | renders `paper/main.tex` to Markdown (stdlib only) |

Missing CSV: `make_tables.py` writes a single `PENDING` row; `make_figures.py` skips the
figure and prints a note. Non-numeric cells (`PENDING DEVICE`) pass through tables verbatim
and are drawn as empty bars. Both take optional `[results_dir] [out_dir]` arguments for testing
against scratch data. matplotlib is allowed here only (core `mcugrad/` stays stdlib-only).
