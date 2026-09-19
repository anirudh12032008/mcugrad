# results/

Committed measurements. Nothing here is hand-edited; every file is produced by a script in
`bench/` (`make results`). Schemas: [`schema.md`](schema.md).

- `MILESTONE_N.md` — what was measured at milestone N and how to reproduce it.
- `*.csv` — see `schema.md`. A cell reading `PENDING DEVICE` means the harness exists but
  the board run has not happened yet.
- `logs/<run>.jsonl` — per-epoch training logs (one JSON object per line).
- `figures/` — PNG+PDF from `bench/make_figures.py`.
- `ABLATIONS.md` — fusion / planner / quantization-scheme ablation notes.

Paper tables are regenerated from these CSVs by `bench/make_tables.py` into `paper/tables/`.
