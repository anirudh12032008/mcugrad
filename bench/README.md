# bench/

Scripts that produce `results/*.csv`, `results/figures/*` and `paper/tables/*.tex`.
Schemas for every CSV: `results/schema.md`. Never hand-edit outputs.

| script | reads | writes |
|---|---|---|
| `make_tables.py` (stdlib only) | `results/{device,quant,planner,host_bitexact}.csv` | `paper/tables/{device_latency,device_memory,quant_accuracy,planner_peaks,ablations,host_bitexact}.tex` |
| `make_figures.py` (matplotlib) | `results/{device,quant,planner,train_curves}.csv` | `results/figures/{latency,memory,quant_layers,planner,train_curves}.{png,pdf}` |

Missing CSV: `make_tables.py` writes a single `PENDING` row; `make_figures.py` skips the
figure and prints a note. Non-numeric cells (`PENDING DEVICE`) pass through tables verbatim
and are drawn as empty bars.

Both take optional `[results_dir] [out_dir]` arguments for testing against scratch data.
matplotlib is allowed here only (core `mcugrad/` stays stdlib-only).
