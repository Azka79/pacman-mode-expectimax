# P4b diagnostic run (value-aware N1 horizon) — N=10, NOT gate-grade

Produced by a quick diagnostic run on 2026-11-15:

```
conda run -n condaEnv python -m experiments.runner \
  --agents E6 --layouts smallClassic --episodes 10 --base-seed 1000 --ghost random
conda run -n condaEnv python -m experiments.runner \
  --agents E6 --layouts mediumClassic --episodes 10 --base-seed 1000 --ghost random
```

Purpose: sanity-check the value-aware interaction horizon
(`K*exp(-(d-2r)/tau) < HORIZON_EPSILON`) and the removal of the `height <= 8`
depth cap before re-running the P4 gate at N=100.

Layout: `raw/` holds the per-episode CSVs, `summary/` the aggregate CSVs.

Observed (smallClassic, seeds 1000..1009):

| metric | value |
|---|---|
| win | 80.0% (8/10) |
| mean DT | 9.22 ms |
| p95 / p99 / max DT | 14.66 / 23.68 / 34.98 ms |
| 40 ms violations | 0 / 971 moves |
| nodes/move | 8068 (node-budget bound) |
| budget stops | 94.9% |
| completed depth | d=4..9 (mean ≈ 4.9) vs 2.91 before the fix |

Observed (mediumClassic, seeds 1000..1009): win 100% (10/10), mean DT 9.7 ms,
1 violation (42.19 ms, seed 1001) — the node budget is now spent on every move,
so a single deep iteration can overshoot the 22 ms internal deadline.

## Data-loss note

`experiments/runner.py` writes to fixed paths, so these N=10 runs overwrote
`results/raw/E6_SyncTopology_Bounded_Expectimax_{smallClassic,mediumClassic}.csv`
and their `results/summary/` counterparts, which held the **N=100 P4 gate** data.

- The per-episode N=100 rows are unrecoverable (no git, no backup).
- The aggregates survive in `results/LEDGER.md` (§ `P4 Gate`) and
  `results/logs/p4_gate_report_2026-11-15.txt`.
- `results/summary/E6_SyncTopology_Bounded_Expectimax_{smallClassic,mediumClassic}.csv`
  were restored from those aggregates (`git_hash=reconstructed-from-LEDGER`;
  columns that were only ever recorded in the lost per-episode CSV are empty).
- `results/raw/` for those two cells is now absent on purpose: only gate-grade
  (N=100) data should live there.

Before running any further diagnostic, note that the runner has no
output-directory flag — copy `results/raw` and `results/summary` first, or run
with a throwaway `--episodes` value and restore afterwards.
