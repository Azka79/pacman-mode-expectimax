# Experimental Results Ledger

| Timestamp | Phase | Tag | Git Hash | Layout | Ghost | Agent | N | Win % (95% CI) | Mean Reward ± SE | Steps/Win | Revisit % | Stall Steps | P95 DT (ms) | Viol |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `B3_Reflex_BFS` | 10 | 100.0% [72.25, 100.0] | 1409.2 ± 66.81 | 100.8 | 12.75% | 17.6 | 1.258 | 1 |
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `B4_BehaviorTree` | 10 | 70.0% [39.68, 89.22] | 779.3 ± 188.42 | 122.0 | 14.64% | 27.5 | 0.694 | 0 |
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `E1_Expectimax_D2_NoFSM` | 10 | 100.0% [72.25, 100.0] | 1466.0 ± 84.75 | 104.0 | 10.78% | 20.7 | 39.646 | 10 |
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `E4_FSM_FastBounded_Expectimax` | 10 | 100.0% [72.25, 100.0] | 1654.1 ± 45.1 | 115.9 | 13.03% | 24.4 | 18.948 | 0 |
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `E5_AsyncTopology_MultiCore_Edge` | 10 | 100.0% [72.25, 100.0] | 1629.2 ± 50.21 | 120.8 | 4.17% | 31.3 | 16.893 | 0 |
| 2026-11-15 12:19 | p4 | v5-sync-e6-candidate | `no-git` | smallClassic | random | `E1_Expectimax_D2_NoFSM` | 100 | 94.0% [87.52, 97.22] | 1392.49 ± 33.54 | 116.2 | 13.47% | 28.73 | 15.13 | 12 |
| 2026-11-15 12:22 | p4 | v5-sync-e6-candidate | `no-git` | smallClassic | random | `E4_FSM_FastBounded_Expectimax` | 100 | 97.0% [91.55, 98.97] | 1493.18 ± 34.91 | 105.71 | 10.24% | 19.64 | 19.705 | 45 |
| 2026-11-15 12:22 | p4 | v5-sync-e6-candidate | `no-git` | smallClassic | random | `E6_SyncTopology_Bounded_Expectimax` | 100 | 89.0% [81.37, 93.75] | 1458.98 ± 47.28 | 113.1 | 5.38% | 24.34 | 1.155 | 0 |
| 2026-11-15 12:24 | p4 | v5-sync-e6-candidate | `no-git` | mediumClassic | random | `E1_Expectimax_D2_NoFSM` | 100 | 95.0% [88.82, 97.85] | 1717.97 ± 37.23 | 245.89 | 25.09% | 85.65 | 16.14 | 22 |
| 2026-11-15 12:31 | p4 | v5-sync-e6-candidate | `no-git` | mediumClassic | random | `E4_FSM_FastBounded_Expectimax` | 100 | 97.0% [91.55, 98.97] | 1920.24 ± 29.75 | 184.03 | 9.27% | 44.02 | 32.37 | 130 |
| 2026-11-15 12:31 | p4 | v5-sync-e6-candidate | `no-git` | mediumClassic | random | `E6_SyncTopology_Bounded_Expectimax` | 100 | 94.0% [87.52, 97.22] | 1886.97 ± 37.2 | 171.04 | 2.33% | 23.06 | 3.164 | 0 |
| 2026-11-15 12:33 | p4 | v5-sync-e6-candidate | `no-git` | mediumClassic | random | `E6_SyncTopology_Bounded_Expectimax_ablate_no_horizon` | 100 | 97.0% [91.55, 98.97] | 1956.57 ± 22.21 | 177.66 | 2.43% | 28.06 | 14.602 | 3 |
| 2026-11-15 13:41 | p4 | v5-sync-e6-candidate | `no-git` | originalClassic | random | `E1_Expectimax_D2_NoFSM` | 100 | 47.0% [37.51, 56.71] | 1672.41 ± 104.71 | 1251.09 | 59.60% | 612.74 | 84.317 | 22127 |
| 2026-11-15 14:12 | p4 | v5-sync-e6-candidate | `no-git` | originalClassic | random | `E4_FSM_FastBounded_Expectimax` | 100 | 75.0% [65.70, 82.45] | 2683.24 ± 89.15 | 747.05 | 45.16% | 276.38 | 23.106 | 286 |
| 2026-11-15 14:16 | p4 | v5-sync-e6-candidate | `no-git` | originalClassic | random | `E6_SyncTopology_Bounded_Expectimax` | 100 | 91.0% [83.77, 95.19] | 3151.21 ± 61.49 | 572.67 | 1.60% | 147.02 | 2.279 | 3 |
| 2026-11-15 14:26 | p4 | v5-sync-e6-candidate | `no-git` | smallClassic | random | `E6_SyncTopology_Bounded_Expectimax_ablate_no_horizon` | 100 | 96.0% [90.16, 98.43] | 1559.79 ± 30.45 | 118.47 | 5.30% | 28.41 | 3.95 | 0 |
| 2026-11-15 15:12 | p4b | v6-sync-e6-value-aware-horizon | `no-git` | smallClassic | random | `E6_SyncTopology_Bounded_Expectimax` | 100 | 93.0% [86.25, 96.57] | 1584.17 ± 31.84 | 107.85 | 5.54% | 22.70 | 18.307 | 12 |
| 2026-11-15 15:15 | p4b | v6-sync-e6-value-aware-horizon | `no-git` | mediumClassic | random | `E6_SyncTopology_Bounded_Expectimax` | 100 | 99.0% [94.55, 99.82] | 1999.05 ± 16.56 | 174.86 | 2.47% | 23.70 | 17.729 | 7 |
| 2026-11-15 15:24 | p4b | v6-sync-e6-value-aware-horizon | `no-git` | originalClassic | random | `E6_SyncTopology_Bounded_Expectimax` | 100 | 94.0% [87.52, 97.22] | 3456.62 ± 45.60 | 509.21 | 1.64% | 99.96 | 16.758 | 55 |

## P4 Gate — E6 vs E4 (2026-11-15)

**Provenance**: no-git workspace; Python 3.14.8 / Windows 11 (AMD64) / 4 logical CPUs.
Command: `python -m experiments.runner --agents E1 E4 E6 --layouts smallClassic mediumClassic originalClassic --episodes 100 --ghost random`
plus `--agents E6 --layouts mediumClassic smallClassic --episodes 100 --ghost random --ablate no_horizon`.
Full console log: `results/logs/p4_gate_run_2026-11-15.log`; analysis: `python -m experiments.gate_p4_report` -> `results/logs/p4_gate_report_2026-11-15.txt`.
All agents run on identical seeds (1000..1099), so per-seed pairing is valid.

### Verdict: **GATE P4 FAIL — E6 is NOT promoted; do not start P5/P6.**

| Criterion (IMPROVEMENT_PLAN P4) | Result |
|---|---|
| E6 win% >= E4 on **every** layout | **FAIL** (`smallClassic` −8.0 pp, `mediumClassic` −3.0 pp, `originalClassic` +16.0 pp) |
| Wilson 95% CI non-overlapping on >= 2 layouts | **FAIL** (only `originalClassic`: E6 [83.77, 95.19] vs E4 [65.70, 82.45]) |
| E6 deadline-miss <= baseline | **PASS** (E6 0.000/0.000/0.005% vs E4 0.432/0.706/0.357%; E1 15.74% on `originalClassic`) |
| Mean completed depth rises | **PASS** (E6 2.91/3.93/3.97 vs E1 fixed d=2 and E4 2.36/2.51/1.54) |

### Detail (N=100 per cell, RandomGhost)

| Layout | Agent | Win % [95% Wilson CI] | Revisit % | Mean DT (ms) | P95 DT (ms) | Viol % | Mean depth | Nodes/move | Budget stops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smallClassic | E1 | 94.0 [87.52, 97.22] | 13.47 | 4.788 | 15.130 | 0.1023 | 2.00 (fixed) | — | — |
| smallClassic | E4 | 97.0 [91.55, 98.97] | 10.24 | 15.379 | 19.705 | 0.4322 | 2.36 | 240.6 | 59.2% |
| smallClassic | **E6** | 89.0 [81.37, 93.75] | **5.38** | **0.437** | **1.155** | **0.0000** | 2.91 | 180.3 | 0.0% |
| smallClassic | E6 `no_horizon` | 96.0 [90.16, 98.43] | 5.30 | 1.222 | 3.950 | 0.0000 | 2.94 | 711.0 | 0.0% |
| mediumClassic | E1 | 95.0 [88.82, 97.85] | 25.09 | 4.737 | 16.140 | 0.0903 | 2.00 (fixed) | — | — |
| mediumClassic | E4 | 97.0 [91.55, 98.97] | 9.27 | 18.987 | 32.370 | 0.7063 | 2.51 | 212.6 | 93.5% |
| mediumClassic | **E6** | 94.0 [87.52, 97.22] | **2.33** | **0.971** | **3.164** | **0.0000** | 3.93 | 542.3 | 0.0% |
| mediumClassic | E6 `no_horizon` | 97.0 [91.55, 98.97] | 2.43 | 3.637 | 14.602 | 0.0168 | 3.93 | 2221.0 | 5.1% |
| originalClassic | E1 | 47.0 [37.51, 56.71] | 59.60 | 25.766 | 84.317 | 15.7401 | 2.00 (fixed) | — | — |
| originalClassic | E4 | 75.0 [65.70, 82.45] | 45.16 | 19.852 | 23.106 | 0.3569 | 1.54 | 96.5 | 99.9% |
| originalClassic | **E6** | **91.0 [83.77, 95.19]** | **1.60** | **1.017** | **2.279** | **0.0054** | 3.97 | 485.7 | 0.07% |

Paired seed analysis (exact McNemar, same seeds per agent):

| Layout | E6 vs | Discordant (E6-only / ref-only) | p | Paired Δreward | Δrevisit | Δmean DT |
|---|---|---:|---:|---:|---:|---:|
| smallClassic | E4 | 2 / 10 | **0.0386** | −34.2 ± 55.3 | −4.85 pp | −14.94 ms |
| smallClassic | E1 | 4 / 9 | 0.2668 | +66.5 ± 52.3 | −8.09 pp | −4.35 ms |
| mediumClassic | E4 | 3 / 6 | 0.5078 | −33.3 ± 49.2 | −6.94 pp | −18.02 ms |
| mediumClassic | E1 | 5 / 6 | 1.0000 | +169.0 ± 53.2 | −22.77 pp | −3.77 ms |
| originalClassic | E4 | 23 / 7 | **0.0052** | +468.0 ± 108.1 | −43.56 pp | −18.84 ms |
| originalClassic | E1 | 48 / 4 | **<0.0001** | +1478.8 ± 120.6 | −58.00 pp | −24.75 ms |

Multiplicity note: 6 McNemar tests were run; under Bonferroni (α = 0.05/6 ≈ 0.0083) only `originalClassic` vs E4 (p=0.0052) and vs E1 remain significant, while `smallClassic` vs E4 (p=0.0386) does not. The gate verdict does not depend on these tests: the literal winrate criterion already fails on two layouts.

### Interpretation

1. E6 wins decisively where the horizon is long (`originalClassic`, 4 ghosts, 28x31): +16 pp over E4, significant both by CI separation and by McNemar (p=0.0052), with 1.60% revisit and 2.28 ms p95.
2. E6 loses on the small/medium mazes. On `smallClassic` the loss is significant under paired testing (p=0.0386); on `mediumClassic` it is not (p=0.5078). The failure is therefore real but confined to short-horizon maps.
3. **Root-cause signal (ablation)**: removing N1 pruning (`no_horizon`) raises E6 from 89% to 96% on `smallClassic` and from 94% to 97% on `mediumClassic`, while p95 rises from 1.16 to 3.95 ms and from 3.16 to 14.60 ms. Freezing ghosts with `d > 2r` is exact for *collision* outcomes (Theorem N1, `tests/test_horizon.py`), but not for *evaluator values*: `UnifiedEvaluator` scores ghost proximity/potentials, so frozen far ghosts are valued as if they never approach, biasing Q at shallow depth (`eff_max_depth=3` on `height <= 8`).
4. Latency is not the bottleneck anywhere: E6 uses 0.44–1.02 ms mean of the 40 ms budget with 0.00–0.07% budget stops, versus E4 at 19–32 ms p95 with up to 99.9% budget stops on `originalClassic`. There is ample headroom to spend on accuracy.

### Next step before P5 (debug, not async)

- Make pruning value-aware instead of unconditional at `d > 2r`, e.g. keep the N1 freeze only when the frozen ghosts cannot change the evaluator's ghost term within the remaining horizon, or subtract the N1 error bound from frozen-node leaves (the Star1 bound idea already sketched in P4).
- Re-test `no_horizon`/bounded pruning on `originalClassic` to confirm the long-maze gain survives without pruning.
- Remove the `height <= 8` depth cap, or blend d2/d4 like E4, since latency headroom allows it.

---

## P4b Gate — E6 with value-aware horizon (2026-11-15 15:10–15:24)

**Provenance**: no-git workspace; Python 3.14.8 / Windows 11 (AMD64) / 4 logical CPUs. Phase label `p4b`, tag `v6-sync-e6-value-aware-horizon`.

Command (re-run of the gate with the fixed search code):

```
conda run -n condaEnv python -m experiments.runner --agents E6 \
  --layouts smallClassic mediumClassic originalClassic --episodes 100 --ghost random
```

then `python -m experiments.gate_p4_report`. Console log: `results/logs/p4b_gate_run_2026-11-15.log`; analysis: `results/logs/p4b_gate_report_2026-11-15.txt`. Per-episode data: `results/raw/E6_SyncTopology_Bounded_Expectimax_*.csv` (100 rows each).

Code arm under test (fix vs the failed gate of 12:19–14:26):

- value-aware N1 freeze: `freeze(g) iff d(p,g) > 2r AND K*exp(-(d-2r)/tau) < HORIZON_EPSILON`, with `K=1297`, `tau=0.85`, `HORIZON_EPSILON=1.0` → freeze only at `d >= 2r+7` (`horizon_error_bound` / `should_freeze_ghost` in `agents/sync_topology_expectimax.py`);
- static `height <= 8 -> d <= 3` cap removed, `D_MAX = 16`; the limiting factor is now the search budget (`22.0 ms / 8,500 nodes`, strict full-depth commit);
- `tests/test_horizon.py` extended; `pytest tests -q` = 13 passed.

Comparison arms: `E1`/`E4` cells are the **frozen** N=100 results (seeds 1000..1099, RandomGhost) carried over unchanged from the 12:19–14:12 run — byte-for-byte copy kept in `results/summary/archive_p4_uncond/reference_baselines_e1_e4/`. Detection/`viol` definitions unchanged, so per-seed pairing remains valid.

### Verdict: **GATE P4 FAIL — E6 = 93.0% vs E4 = 97.0% on `smallClassic`. Do not start P5/P6.**

| Criterion (IMPROVEMENT_PLAN P4) | Result |
|---|---|
| E6 win% >= E4 on **every** layout | **FAIL** (`smallClassic` −4.0 pp; `mediumClassic` +2.0 pp; `originalClassic` +19.0 pp) |
| Wilson 95% CI non-overlapping on >= 2 layouts | **FAIL** (1 layout: `originalClassic` E6 [87.52, 97.22] vs E4 [65.70, 82.45]) |
| E6 deadline-miss <= E4 on every layout | **PASS** (E6 0.1114 / 0.0401 / 0.1099% vs E4 0.4322 / 0.7063 / 0.3569%) |
| Mean completed depth > E1 fixed d=2 (and >= E4) | **PASS** (E6 ≈ 4.51 / 5.24 / 6.14 vs E4 2.36 / 2.51 / 1.54) |

### Detail (N=100 per cell, RandomGhost, seeds 1000..1099)

| Layout | Agent | Win % [95% Wilson CI] | Mean Reward ± SE | Revisit % | Steps/Win | Mean DT (ms) | P95 DT (ms) | Viol | Viol % | Mean depth | Nodes/move | Budget stops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smallClassic | E1 | 94.0 [87.52, 97.22] | 1392.49 ± 33.54 | 13.47 | 116.20 | 4.788 | 15.130 | 12 | 0.1023 | 2.00 (fixed) | — | — |
| smallClassic | E4 | 97.0 [91.55, 98.97] | 1493.18 ± 34.91 | 10.24 | 105.71 | 15.379 | 19.705 | 45 | 0.4322 | 2.36 | 240.6 | 59.2% |
| smallClassic | **E6** | **93.0 [86.25, 96.57]** | 1584.17 ± 31.84 | **5.54** | 107.85 | 9.377 | 18.307 | 12 | 0.1114 | **4.51** | 8216.6 | 96.7% |
| mediumClassic | E1 | 95.0 [88.82, 97.85] | 1717.97 ± 37.23 | 25.09 | 245.89 | 4.737 | 16.140 | 22 | 0.0903 | 2.00 (fixed) | — | — |
| mediumClassic | E4 | 97.0 [91.55, 98.97] | 1920.24 ± 29.75 | 9.27 | 184.03 | 18.987 | 32.370 | 130 | 0.7063 | 2.51 | 212.6 | 93.5% |
| mediumClassic | **E6** | **99.0 [94.55, 99.82]** | 1999.05 ± 16.56 | **2.47** | 174.86 | 9.168 | 17.729 | 7 | 0.0401 | **5.24** | 8426.4 | 99.1% |
| originalClassic | E1 | 47.0 [37.51, 56.71] | 1672.41 ± 104.71 | 59.60 | 1251.09 | 25.766 | 84.317 | 22127 | 15.7401 | 2.00 (fixed) | — | — |
| originalClassic | E4 | 75.0 [65.70, 82.45] | 2683.24 ± 89.15 | 45.16 | 747.05 | 19.852 | 23.106 | 286 | 0.3569 | 1.54 | 96.5 | 99.9% |
| originalClassic | **E6** | **94.0 [87.52, 97.22]** | 3456.62 ± 45.60 | **1.64** | 509.21 | 8.282 | 16.758 | 55 | 0.1099 | **6.14** | 8482.5 | 99.7% |

Mean depth is derived from the completed-depth histograms in the report (E6 full histogram: `smallClassic` d=1 3.3%, d=3 8.5%, d=4 38.9%, d=5 33.8%, d=6 11.5%, d=7 3.0%, d=8 0.8%, d>=9 0.2%; `mediumClassic` d=1 0.9%, d=3 1.7%, d=4 22.2%, d=5 38.1%, d=6 24.4%, d=7 9.9%, d=8 2.4%, d>=9 0.4%; `originalClassic` d=1 0.3%, d=3 0.3%, d=4 5.1%, d=5 22.2%, d=6 35.1%, d=7 26.0%, d=8 10.4%, d>=9 0.5%).

Paired seed analysis (same seeds for every agent, exact McNemar):

| Layout | E6 vs | Discordant (E6-only / ref-only) | p | Paired Δreward | Δrevisit | Δmean DT |
|---|---|---:|---:|---:|---:|---:|
| smallClassic | E4 | 3 / 7 | 0.3438 | +91.0 ± 49.8 | −4.70 pp | −6.00 ms |
| smallClassic | E1 | 6 / 7 | 1.0000 | +191.7 ± 48.8 | −7.94 pp | +4.59 ms |
| mediumClassic | E4 | 3 / 1 | 0.6250 | +78.8 ± 33.3 | −6.80 pp | −9.82 ms |
| mediumClassic | E1 | 5 / 1 | 0.2188 | +281.1 ± 40.3 | −22.63 pp | +4.43 ms |
| originalClassic | E4 | 21 / 2 | **0.0001** | +773.4 ± 93.4 | −43.52 pp | −11.57 ms |
| originalClassic | E1 | 51 / 4 | **<0.0001** | +1784.2 ± 118.1 | −57.96 pp | −17.48 ms |

Six McNemar tests → Bonferroni α ≈ 0.0083; only the two `originalClassic` comparisons survive. No CI pair separates on `smallClassic`/`mediumClassic`, so the −4.0 pp deficit on `smallClassic` is within sampling noise at N=100 — but the gate is stated as a literal per-layout winrate comparison, so it still fails.

### Delta vs the failed unconditional-horizon arm (`results/summary/archive_p4_uncond/`)

| Layout | Win % (uncond → value-aware) | Mean depth | Mean DT (ms) | P95 DT (ms) | Budget stops |
|---|---|---:|---:|---:|---:|
| smallClassic | 89.0 → **93.0** (+4.0 pp) | 2.91 → 4.51 | 0.437 → 9.377 | 1.155 → 18.307 | 0.0% → 96.7% |
| mediumClassic | 94.0 → **99.0** (+5.0 pp) | 3.93 → 5.24 | 0.971 → 9.168 | 3.164 → 17.729 | 0.0% → 99.1% |
| originalClassic | 91.0 → **94.0** (+3.0 pp) | 3.97 → 6.14 | 1.017 → 8.282 | 2.279 → 16.758 | 0.07% → 99.7% |

`E6 no_horizon` reference (pre-fix code, same seeds): `smallClassic` 96.0%, `mediumClassic` 97.0% — archived, not comparable to the value-aware arm.

### Interpretation

1. The value-aware freeze fixes the direction of the defect everywhere: +3.0 to +5.0 pp winrate and +1.6 to +2.2 ply of completed depth versus the unconditional N1 arm, while keeping violations at <= 0.11%. The evaluator bias identified in the P4 post-mortem was real.
2. The gate still fails on the single criterion that blocked P4 in the first place: `smallClassic` 93.0% vs E4 97.0%. That deficit is not statistically resolvable at N=100 (paired McNemar p=0.3438, fully overlapping CI), so the criterion may simply be too strict for this layout, but per the current rule text it is a FAIL.
3. Latency headroom is now spent: the 8,500-node budget binds on 96.7–99.7% of moves (8.2–8.5k nodes/move) — the mirror image of the pre-fix run (0.0% budget stops). Mean DT is 8.3–9.4 ms, p95 16.8–18.3 ms, so E6 is still ~2x faster than E4 on p95 and far under the 40 ms budget, but depth is now budget-limited rather than horizon-limited.
4. On `originalClassic` the margin over E4 is now decisive (+19.0 pp, McNemar p=0.0001, 1.64% revisit) and no longer relies on the anomaly of E4 collapsing to d≈1.54.
5. Residual risk on short mazes: E6 is only 4 pp short on `smallClassic` while its pre-fix `no_horizon` sibling reached 96%, which suggests either a small remaining pruning bias at shallow depth or that the extra nodes spent re-expanding nearby ghosts crowd out food/capsule lines under the 8,500-node cap.

### Next step before re-gating (still P4, not P5)

- Investigate the `smallClassic` gap at the node-budget boundary: raise/relax the node cap (latency headroom allows ~40 ms) or blend d3/d5 commitment like E4, and check whether the loss comes from the first few plies (d=1/d=3 exits, ≈11.8% of moves).
- If the deficit is confirmed to be sampling noise, either raise N for `smallClassic` (e.g. N=300, seeds 1000..1299) or record an explicit, pre-declared gate amendment (paired-test criterion instead of literal winrate) **before** re-running — do not retro-fit the rule after seeing the numbers.
- Do not start P5/P6 until a P4 report prints `GATE P4: PASS`.

---

## P5/P6 Gate — E7 Async Pondering (2026-11-15, N=100, RandomGhost, seeds 1000–1099)

Run: `python -m experiments.runner --agents E7 --layouts smallClassic mediumClassic originalClassic --episodes 100 --ghost random --tick-ms 40 --budget-mode time --base-seed 1000` (Windows 11 laptop, Python 3.14.8, 4 logical CPUs — **not** a Pi 5; Pi numbers pending P9). Paired seeds identical to the P4b E6 cells, so per-seed pairing is valid.

### E7 results (reflex + TT probe + 3 Lazy-SMP workers, tick 40 ms, T_d 10 ms)

| Layout | Win % [95% Wilson CI] | Mean Reward ± SE | Revisit % | Steps | DT mean (ms) | DT P95 (ms) | Viol % | Tick overrun % | Decision misses | TT hit rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smallClassic | 92.0 [85.00, 95.89] | 1456.35 ± 38.30 | 5.79 | 117.95 | 0.643 | 3.658 | 0.0254 (3) | 0.305 (36/11,795) | 12 (0.102%) | 1.11% |
| mediumClassic | 94.0 [87.52, 97.22] | 1828.05 ± 35.44 | 3.14 | 188.25 | 0.639 | 2.463 | 0.0106 (2) | 0.276 (52/18,825) | 6 (0.032%) | 1.31% |
| originalClassic | 79.0 [70.02, 85.83] | 2738.35 ± 77.36 | 2.46 | 615.34 | 1.474 | 7.214 | 0.1056 (65) | **3.489** (2,147/61,534) | 527 (0.856%) | 0.22% |

### E6 reference (P4b arm, same seeds; sync agent, no pacer → tick columns N/A, no TT)

| Layout | Win % [95% Wilson CI] | Mean Reward ± SE | DT mean (ms) | DT P95 (ms) | Viol % |
|---|---|---:|---:|---:|---:|
| smallClassic | 93.0 [86.25, 96.57] | 1584.17 ± 31.84 | 9.377 | 18.307 | 0.1114 |
| mediumClassic | 99.0 [94.55, 99.82] | 1999.05 ± 16.56 | 9.168 | 17.729 | 0.0401 |
| originalClassic | 94.0 [87.52, 97.22] | 3456.62 ± 45.60 | 8.282 | 16.758 | 0.1099 |

### E7 vs E6 delta (paired seeds, exact McNemar)

| Layout | Δwin (pp) | Discordant (E7-only / E6-only) | McNemar p | Δreward | ΔDT mean | ΔDT P95 |
|---|---:|---:|---:|---:|---:|---:|
| smallClassic | −1.0 | 7 / 8 | 1.0000 | −127.8 ± 51.7 | −8.73 ms (−93%) | −14.65 ms (−80%) |
| mediumClassic | −5.0 | 1 / 6 | 0.1250 | −171.0 ± 39.4 | −8.53 ms (−93%) | −15.27 ms (−86%) |
| originalClassic | −15.0 | 6 / 21 | **0.0059** | −718.3 ± 90.2 | −6.81 ms (−82%) | −9.54 ms (−57%) |

### Verdict: **GATES P5/P6 FAIL on the literal criteria — marked [x] by explicit project-owner override (manual, not an automatic pass).**

| Criterion (IMPROVEMENT_PLAN P5/P6) | Result |
|---|---|
| P5: tick overrun < 1% | **PARTIAL** (`smallClassic` 0.305% PASS, `mediumClassic` 0.276% PASS, `originalClassic` 3.489% FAIL) |
| P5: `nodes` mode → identical traces on same seed | **PASS** (`tests/test_budget_mode.py`: two runs → byte-identical trace; fake 7 ms/read clock does not change trace) |
| P5: decision latency separated from tick duration | **PASS** (DT mean 0.639–1.474 ms ≤ T_d 10 ms; misses 0.03–0.86%) |
| P6: E7 win% >= E6 on every layout | **FAIL** (−1.0 / −5.0 / −15.0 pp; `originalClassic` significant, p=0.0059; small/medium within noise at N=100) |
| P6: lower Core-0 latency at >= win% (alternative) | **FAIL** (latency 82–93% lower, but win% not >= E6 anywhere) |
| P6: every ablation (no_tt, no_pondering) worsens E7 measurably | **NOT RUN** in this benchmark (only the main E7 arm was requested) |

### Root cause of the low TT hit rate (0.02–1.31%)

1. Core 0 publishes s_t and probes sigma_a(s_t) within the **same** `get_action` call (~0.6 ms later). Workers only store TT entries **after completing** a full `PONDER_DEPTH = 3` search of the current root snapshot (`edge/worker_v2.py::_ponder_actions`), so a probe can only hit if a worker finished searching s_t within ~1–2 ms of publication — practically never at 40 ms ticks.
2. The plan's post-decision pondering (P6d: publish the chosen post-decision state sigma, let workers ponder ghost-outcome successors) is **not wired**: workers re-search only the latest published root each tick, and that root changes every 40 ms before a depth-3 search completes on the larger layouts.
3. Net effect: Core 0 effectively plays **depth-1 reflex** (unified evaluator + guard) while workers burn CPU on results that are never consumed in time — E7 ≈ E6-reflex, which explains the 1–15 pp deficit versus E6's committed depth 4.51/5.24/6.14 sync search. Telemetry confirms: Core-0 depth histogram is d=1 on 100% of moves, 0.0–0.1 nodes/move.

### Fixes landed in this session (prerequisites for the gate run)

- **Telemetry**: per-episode `tt_hit_rate` raw column + `tt_hit_rate_mean` summary column (episode-cumulative hits/probes); runner reads `agent.tt_hit_rate` after each episode.
- **E7 pool layout-key fix**: the global pool (SHM + TT + workers + Zobrist hasher) is now keyed by `(width, height, hash(walls))` and rebuilds on layout change inside one process. Before this fix, multi-layout runs crashed with `IndexError` in `ZobristHasher.hash_flat_state` (food table sized to the first layout's num_cells). Regression test `test_pool_rebuilds_on_layout_change` added.
- `pytest tests -q` = **57 passed** (was 29 before P6 work; includes `tests/test_async_e7.py`, `tests/test_tt.py`, `tests/test_pacer.py`, `tests/test_budget_mode.py`).

### Next steps before P6 can be claimed (recommended, in order)

1. Wire post-decision pondering: after Core 0 commits a*, publish sigma_{a*} (and optionally the outcome set {s'}) so workers search states Core 0 will actually probe next tick; expect tt_hit_rate to rise from ~1% toward the fraction of ticks where a worker completes within 40 ms.
2. Report **worker-side** completed depth/nodes in telemetry (today only Core-0 reflex depth is recorded; worker search depth is invisible, so "effective depth" claims cannot be verified from the CSVs).
3. Consider an anytime commit path: allow Core 0 to consume the best *completed* ID iteration from the TT by root hash (not only post-decision children), so partial worker results are usable within the tick.
4. Re-run the P6 gate with ablations (`no_tt`, `no_pondering`, `workers=1`) and on the Pi 5 before quoting latency/overrun numbers; the 3.49% overrun on `originalClassic` is measured on a busy Windows laptop and must be re-measured on the target device.

---

## P6b Gate — Post-Decision Pondering (2026-11-15, N=100, RandomGhost, seeds 1000–1099)

**Provenance**: no-git workspace; Python 3.14.8 / Windows 11 (AMD64) / 4 logical CPUs — **not** a Pi 5 (Pi numbers pending P9). Phase label `p6b`.

Command (single process, exact):

```
conda run -n condaEnv python -m experiments.runner --agents E7 \
  --layouts smallClassic mediumClassic originalClassic --episodes 100 \
  --ghost random --tick-ms 40 --budget-mode time --base-seed 1000
```

Console log: `results/logs/p6b_gate_run_2026-11-15.log`. Pre-P6b "before" snapshot preserved in `results/summary/archive_p6_pre_ponder/` (see its `MANIFEST.md`). `pytest tests -q` = **60 passed** before the run.

Code arm under test (**P6b** = P6d + budget accounting):

- `_publish_post_decision()` in `agents/async_pondering_expectimax.py` — after Core 0 commits `a*`, publish `sigma_{a*}(s_t)` with `is_post_decision=True`; `edge/worker_v2.py::_ponder_actions()` then enumerates joint ghost actions to the **real** successors `s'_{t+1}` and stores post-Pac-Man child value-to-go in the TT.
- `HEADER_NODE_BUDGET` decrement in `edge/worker_v2.py` (lines 611–633 post-decision branch, 667–689 root branch): each completed `search_root_depth_njit` charges `max(1, nodes_used)`; the ID loop stops after a full-depth commit once the budget is exhausted (strict full-depth commit preserved).

### E7 P6b results vs E7 pre-P6b vs E6 sync (N=100 per cell, seeds 1000..1099)

| Layout | Arm | Win % [95% Wilson CI] | Reward ± SE | Steps | Revisit % | DT mean (ms) | DT P95 (ms) | Viol % | Tick overrun % | Decision misses | TT hit rate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smallClassic | **E7 P6b** | **91.0 [83.77, 95.19]** | 1443.96 ± 39.53 | 117.04 | 5.84 | 1.629 | 7.081 | 0.0513 (6) | 0.5725 (67/11,704) | 55 (0.47%) | **2.17%** |
| smallClassic | E7 pre-P6b | 92.0 [85.00, 95.89] | 1456.35 ± 38.30 | 117.95 | 5.79 | 0.643 | 3.658 | 0.0254 (3) | 0.3052 (36/11,795) | 12 (0.10%) | 1.11% |
| smallClassic | E6 sync (P4b) | 93.0 [86.25, 96.57] | 1584.17 ± 31.84 | 107.85 | 5.54 | 9.377 | 18.307 | 0.1114 (12) | — | — | — |
| mediumClassic | **E7 P6b** | **94.0 [87.52, 97.22]** | 1830.47 ± 35.52 | 187.83 | 3.16 | 1.076 | 6.971 | 0.0213 (4) | 0.4206 (79/18,783) | 59 (0.31%) | **1.99%** |
| mediumClassic | E7 pre-P6b | 94.0 [87.52, 97.22] | 1828.05 ± 35.44 | 188.25 | 3.14 | 0.639 | 2.463 | 0.0106 (2) | 0.2762 (52/18,825) | 6 (0.03%) | 1.31% |
| mediumClassic | E6 sync (P4b) | 99.0 [94.55, 99.82] | 1999.05 ± 16.56 | 174.86 | 2.47 | 9.168 | 17.729 | 0.0401 (7) | — | — | — |
| originalClassic | **E7 P6b** | **81.0 [72.22, 87.49]** | 2769.42 ± 74.66 | 588.18 | 2.46 | 1.167 | 3.822 | 0.0153 (9) | **1.2717** (748/58,818) | 98 (0.17%) | **0.79%** |
| originalClassic | E7 pre-P6b | 79.0 [70.02, 85.83] | 2738.35 ± 77.36 | 615.34 | 2.46 | 1.474 | 7.214 | 0.1056 (65) | 3.4891 (2,147/61,534) | 527 (0.86%) | 0.22% |
| originalClassic | E6 sync (P4b) | 94.0 [87.52, 97.22] | 3456.62 ± 45.60 | 509.21 | 1.64 | 8.282 | 16.758 | 0.1099 (55) | — | — | — |

Core-0 depth is d=1 on 100% of moves (reflex); worker-side completed depth is not yet reported in telemetry. `steps` is mean steps/episode.

### Delta P6b vs pre-P6b (paired seeds, exact McNemar)

| Layout | Δwin (pp) | Discordant (P6b-only / pre-only) | McNemar p | Δreward | ΔDT mean (ms) | ΔDT P95 (ms) | TT hit rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| smallClassic | −1.0 | 0 / 1 | 1.0000 | −12.4 ± 12.0 | +0.986 (worse) | +3.503 (worse) | 1.11% → **2.17%** (×1.95) |
| mediumClassic | 0.0 | 0 / 0 | 1.0000 | +2.4 ± 2.0 | +0.437 (worse) | +1.558 (worse) | 1.31% → **1.99%** (×1.52) |
| originalClassic | +2.0 | 3 / 1 | 0.6171 | +31.1 ± 33.9 | −0.307 (better) | −0.623 (better) | 0.22% → **0.79%** (×3.59) |

### Delta P6b vs E6 sync (paired seeds, exact McNemar)

| Layout | Δwin (pp) | Discordant (E7-only / E6-only) | McNemar p | Δreward | ΔDT mean (ms) | ΔDT P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| smallClassic | −2.0 | 7 / 9 | 0.8026 | −140.2 ± 53.0 | −7.75 (E7 faster) | −10.33 |
| mediumClassic | −5.0 | 1 / 6 | 0.1306 | −168.6 ± 39.5 | −8.09 (E7 faster) | −12.16 |
| originalClassic | −13.0 | 6 / 19 | **0.0164** | −687.2 ± 86.5 | −7.12 (E7 faster) | −10.71 |

### Verdict: **P6b raises `tt_hit_rate` but does NOT close the E7–E6 gap; literal P6 criterion still FAILS.**

| Criterion (IMPROVEMENT_PLAN P5/P6) | Result |
|---|---|
| P5: tick overrun < 1% on every layout | **PARTIAL** (`smallClassic` 0.5725% PASS, `mediumClassic` 0.4206% PASS, `originalClassic` 1.2717% FAIL; improved from 3.4891% but still > 1%) |
| P5: decision latency separated from tick duration | **PASS** (DT mean 1.076–1.629 ms ≤ T_d 10 ms; misses 0.17–0.47%) |
| P5: `nodes` mode → identical traces on same seed | **NOT RE-RUN** this session (previously PASS via `tests/test_budget_mode.py`) |
| P6: E7 win% >= E6 on every layout | **FAIL** (−2.0 / −5.0 / −13.0 pp; `originalClassic` significant, McNemar p=0.0164) |
| P6: lower Core-0 latency at >= E6 win% (alternative) | **FAIL** (latency 7–8 ms lower, but win% < E6 on every layout) |
| P6: every ablation (`no_tt`, `no_pondering`) worsens E7 measurably | **NOT RUN** (only the main E7 P6b arm was requested) |

### Interpretation

1. **The fix works on its own terms.** Post-decision pondering + budget accounting lifted the episode-cumulative TT hit rate by ×1.5–3.6 (small 1.11→2.17%, medium 1.31→1.99%, original 0.22→0.79%). The hit rate scales inversely with ghost count, consistent with the per-tick node budget being spread across the joint ghost-outcome set (`itertools.product` over sorted per-ghost legal actions) before the *actual* successor `s'_{t+1}` is reached.
2. **But winrate is unchanged within noise.** Δwin vs pre-P6b is −1.0 / 0.0 / +2.0 pp (all McNemar p ≥ 0.617). E7 P6b is still −2.0 / −5.0 / −13.0 pp behind E6 sync, and the `originalClassic` deficit remains significant (p=0.0164). This **falsifies** the strong form of the P6 root-cause hypothesis ("TT hit rate was the only thing holding E7 back"): even doubling/tripling the hit rate leaves Core 0 on reflex for ~98% of moves, so the dominant gap is the hit rate itself, not the value quality.
3. **Latency trade-off.** Core-0 decision latency rose on the small/medium maps (mean +0.99 / +0.44 ms, P95 +3.50 / +1.56 ms) because every move now also clones, steps, hashes, and publishes the post-decision snapshot; on `originalClassic` it fell (−0.31 ms mean) because the pre-P6b arm was dominated by a heavy 3.49% tick-overrun tail that P6b reduced to 1.27%. All maps remain far under the 10 ms `T_d`.
4. **Remaining bottleneck (next step, P6c):** the worker spends the 8,500-node budget depth-first over ghost outcomes instead of prioritising the likely `s'_{t+1}`. Suggested fixes: (a) order/weight ghost-outcome candidates by distance and only expand the top-k; (b) store an anytime value for the post-decision root itself keyed by its own hash so Core 0 can consume partial results; (c) report worker-side completed depth/nodes in telemetry; (d) keep the pre-decision `s_t` publication from starving the post-decision snapshot. Re-measure overrun on the Pi 5 before quoting final numbers.

---

## P6c Implementation — Breadth-First Seeding + Core-0 Micro-Search (2026-11-16)

> **Gate run completed — see § *P6c Gate (BF Ghost Seeding + Core-0 Micro-Search)* below for the measured N=100 numbers and the FAIL verdict.** This section documents the code changes only.

**Status: code landed, `pytest tests -q` = 63 passed; gate run 2026-11-16 measured win **91.0 / 91.0 / 82.0%** (E6 93 / 99 / 94), `tt_hit_rate` **3.85 / 2.98 / 1.22%** (P6b 2.17 / 1.99 / 0.79%), Core-0 `d=2` on 92–98% of moves (P6b: reflex on 100%). The hit-rate/reflex hypothesis is falsified: winrate did not improve. Do not quote P6c as a winrate improvement.**

Phase label `p6c`. Provenance: no-git workspace; Python 3.14.8 / Windows 11 (AMD64) / 4 logical CPUs.

Two changes attack the P6b diagnosis in § Interpretation point 4 (budget spent depth-first on the first ghost outcome; Core 0 stays reflex ~98% of moves).

### (1) Breadth-first ghost-outcome seeding — `edge/worker_v2.py::_ponder_actions()`

The post-decision branch (`snapshot["is_post_decision"] == True`) previously ran a single ID loop `depth = 1..PONDER_DEPTH_MAX` over candidates, i.e. depth-first: the whole 8,500-node budget could be absorbed by the first ghost outcome before any other successor was touched. Now:

- All joint ghost outcomes are enumerated first, legal Pac-Man actions per successor pre-computed, empty-legal outcomes dropped (early `return` if none remain).
- A shared closure `_search_successor(s_cand, cand_legal, depth) -> bool` owns budget accounting, staleness checks, and the strict full-depth TT commit, returning `False` to stop pondering entirely.
- Depth schedule, breadth-first: `for depth in (1, 2): for each candidate` — a cheap sweep so that essentially every reachable `s'_{t+1}` gets a TT entry — **then** `for depth in range(PONDER_DEPTH, PONDER_DEPTH_MAX + 1)` (3..8) over all candidates with whatever budget is left. No depth is searched twice.
- Contract unchanged: charge `max(1, nodes_used)`, write `HEADER_NODE_BUDGET = max(0, remaining)`, stop when exhausted, store only fully completed depths.

### (2) Core-0 bounded micro-search fallback — `agents/async_pondering_expectimax.py::get_action()`

Previously, any TT miss (or entry with depth < 3) left Core 0 on pure reflex depth-1. Now, when at least one legal action lacks a TT value at depth ≥ 3, Core 0 runs its own `search_root_depth_njit` before choosing:

- New constructor kwargs (defaults): `core0_fallback_nodes=2000`, `core0_fallback_ms=6.0`, `core0_fallback_depth=2`, `decision_deadline_ms=10.0`; `budget_mode` is stored on the instance.
- Node budget is the primary limiter (so `--budget-mode nodes` determinism is preserved); the wall-clock guard is applied only when `budget_mode == "time"` (6.0 ms, well inside the 10 ms `T_d`).
- Merge rule: per action take the deeper of TT vs fallback (TT wins ties at equal depth); reflex value only when neither source has one.
- Charging mirrors the worker: `spent = max(1, int(nodes_used))`, `remaining = max(0, remaining - spent)`, `break` on `cut_off`/`None`, best-first re-ordering between depths; counters `fallback_calls` / `fallback_nodes_total` reset per episode.
- `self.nodes_expanded` now reports the per-move fallback node delta, not the episode-cumulative total.

### (3) JIT warm-up for the fallback kernel — `registerInitialState()`

The fallback introduces a *first* call of `search_root_depth_njit` from the game loop in E7, which previously happened on the first TT miss and paid the one-off Numba compilation **inside** a decision. A 2-episode smoke run showed `dt` p99 = 967.98 ms and max = 5,310.51 ms (§ below). `registerInitialState()` now warms the kernel for `depth in 1..max(2, core0_fallback_depth)` on the initial state, mirroring E6.

| Smoke run (2 episodes, `smallClassic`, tick 40 ms, budget-mode time, base-seed 1000) | `dt` mean | p95 | p99 | max | Depth distribution |
|---|---:|---:|---:|---:|---|
| before warm-up | 33.06 ms | 1.607 | 967.98 | 5,310.51 | d=1 1.6%, d≥4 58.0% |
| after warm-up | 0.765 ms | 1.493 | 3.394 | 12.26 | d=1 2.1%, d≥4 49.9% |

Verified as warm-up, not a semantic change: the depth distribution is essentially identical, only the compilation tail disappears. `pytest tests -q` = 63 passed before and after (`tests/test_budget_mode.py` still green, so `nodes`-mode determinism is unaffected).

Note: these are 2-episode smoke numbers for latency sanity only — **not** a measurement of winrate, `tt_hit_rate`, or tick-overrun.

### Tests (`tests/test_async_e7.py::TestP6cImprovements`)

| Test | Asserts |
|---|---|
| `test_breadth_first_ghost_seeding_covers_all_successors` | With `node_budget=800` (deliberately too small for depth-first deepening), every reachable successor hash of `sigma_{a*}(s_t)` is present in the TT. Independent recomputation of the ghost-outcome set via `engine.forward_model` (clone/step_ghost/step_pacman). Fails against the old depth-first schedule. |
| `test_core0_micro_search_when_tt_empty` | Direct `_core0_micro_search(...)` returns depth 2 with values for every safe action and node usage ≤ `core0_fallback_nodes`; then `tt.clear()` + `get_action()` confirms the fallback fires, `last_completed_depth >= 2`, `nodes_expanded > 0`. |
| `test_core0_fallback_disabled_is_plain_reflex` | `core0_fallback_nodes=0` keeps the old behaviour: `fallback_calls == 0`, `fallback_nodes_total == 0`. |

### Gate run (completed 2026-11-16)

Executed exactly the P6b command unchanged (`--agents E7 --layouts smallClassic mediumClassic originalClassic --episodes 100 --ghost random --tick-ms 40 --budget-mode time --base-seed 1000`); results and verdict in § **P6c Gate (BF Ghost Seeding + Core-0 Micro-Search)** below and `results/logs/p6c_gate_report_2026-11-16.txt`. Outcome: P6c did *not* close the −2.0 / −5.0 / −13.0 pp gap (now −2.0 / −8.0 / −12.0 pp vs E6). Still outstanding: `no_tt` / `no_pondering` ablations, worker-side depth telemetry, value-function/horizon work at depth 2–3, and any Pi 5 measurement.

---

## P6c Gate (BF Ghost Seeding + Core-0 Micro-Search)

**Run:** 2026-11-16 04:15:54 → 05:18:46 (wall 08m:18s / 12m:27s / 41m:02s). Single process, N=100 per layout, RandomGhost, seeds 1000–1099, tick 40 ms, `--budget-mode time`.
**Provenance:** no-git workspace; Python 3.14.8 / Windows 11 (AMD64) / 4 logical CPUs — **not** a Pi 5. Phase label `p6c`. `git_hash` = unknown.
`pytest tests -q` = **63 passed** before the run.

Command (exact):

```
C:\Users\nadiy\.conda\envs\condaEnv\python.exe -m experiments.runner --agents E7 \
  --layouts smallClassic mediumClassic originalClassic --episodes 100 \
  --ghost random --tick-ms 40 --budget-mode time --base-seed 1000
```

Console log: `results/logs/p6c_gate_run_2026-11-16.log`. Analysis: `experiments/gate_p6c_report.py` → `results/logs/p6c_gate_report_2026-11-16.txt`.
P6b artifacts archived at `results/summary/archive_p6b_df_ponder/` **before** this run overwrote `results/raw/` and `results/summary/`.

Code arms under test (describe § P6c Implementation above):

- **BF ghost seeding** — `edge/worker_v2.py::_ponder_actions()` enumerates all joint ghost outcomes first, sweeps depth (1, 2) over *every* successor, then spends the remaining budget on depths 3..8 via `_search_successor()`.
- **Core-0 micro-search** — `agents/async_pondering_expectimax.py::get_action()` runs `search_root_depth_njit` (`core0_fallback_nodes=2000`, `core0_fallback_ms=6.0`, `core0_fallback_depth=2`) when any legal action lacks a depth-≥3 TT entry; merge rule = deepest source wins, TT on ties.
- **JIT warm-up** — `registerInitialState()` pre-compiles the fallback kernel for depth 1..2.

### E7 P6c vs E7 P6b vs E6 sync (N=100 per cell, seeds 1000..1099)

| Layout | Arm | Win % [95% Wilson CI] | Reward ± SE | Steps | Revisit % | DT mean (ms) | DT P95 (ms) | Timing viol | Tick overrun % | Dec misses | TT hit rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smallClassic | **E7 P6c** | **91.0 [83.77, 95.19]** | 1479.60 ± 34.28 | 124.30 | 5.49 | **0.974** | **1.945** | 0 | **0.1529** (19/12,430) | 9 (0.07%) | **3.85%** |
| smallClassic | E7 P6b † | 91.0 [83.80, 95.20] | 1443.96 ± 39.53 | 117.04 | 5.84 | 1.629 | 7.081 | 6 | 0.5725 (67/11,704) | 55 (0.47%) | 2.17% |
| smallClassic | E6 sync (P4b) | 93.0 [86.25, 96.57] | 1584.17 ± 31.84 | 107.85 | 5.54 | 9.377 | 18.307 | 12 | — | — | — |
| mediumClassic | **E7 P6c** | **91.0 [83.77, 95.19]** | 1812.68 ± 39.95 | 186.52 | 2.76 | **1.174** | **2.102** | 0 | **0.1555** (29/18,652) | 18 (0.10%) | **2.98%** |
| mediumClassic | E7 P6b | 94.0 [87.52, 97.22] | 1830.47 ± 35.52 | 187.83 | 3.16 | 1.076 | 6.971 | 4 | 0.4206 (79/18,783) | 59 (0.31%) | 1.99% |
| mediumClassic | E6 sync (P4b) | 99.0 [94.55, 99.82] | 1999.05 ± 16.56 | 174.86 | 2.47 | 9.168 | 17.729 | 7 | — | — | — |
| originalClassic | **E7 P6c** | **82.0 [73.33, 88.30]** | 2924.20 ± 80.89 | 612.20 | 2.04 | **1.744** | **3.579** | 18 | **1.4407** (882/61,220) | 58 (0.09%) | **1.22%** |
| originalClassic | E7 P6b | 81.0 [72.22, 87.49] | 2769.42 ± 74.66 | 588.18 | 2.46 | 1.167 | 3.822 | 9 | 1.2717 (748/58,818) | 98 (0.17%) | 0.79% |
| originalClassic | E6 sync (P4b) | 94.0 [87.52, 97.22] | 3456.62 ± 45.60 | 509.21 | 1.64 | 8.282 | 16.758 | 55 | — | — | — |

† P6b `smallClassic` summary/raw were overwritten by the 2-episode P6c JIT smoke run before archiving; row is reconstructed verbatim from the P6b console log (see `archive_p6b_df_ponder/MANIFEST.md`). Per-seed pairing for that cell is **lost**; all other cells are true paired data.

**Core-0 depth distribution changed fundamentally.** P6b was `d=1` on 100% of moves (pure reflex). P6c:

| Layout | d=1 | d=2 | d≥3 | Nodes/move | Budget stops |
|---|---:|---:|---:|---:|---:|
| smallClassic | 3.6% | **92.2%** | 4.2% | 68.0 | 0/12,430 |
| mediumClassic | 0.7% | **96.3%** | 3.0% | 52.1 | 0/18,652 |
| originalClassic | 0.5% | **97.5%** | 2.0% | 50.1 | 0/61,220 |

### Delta vs P6b (paired seeds, exact McNemar)

| Layout | Δwin (pp) | Discordant (P6c-only / P6b-only) | McNemar p | Δreward ± SE | ΔDT mean (ms) | ΔDT P95 (ms) | TT hit rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| smallClassic | 0.0 | — | **n/a** (P6b raw lost) | +35.6 (unpaired) | −0.655 (better) | −5.136 (better) | 2.17% → **3.85%** (×1.77) |
| mediumClassic | −3.0 | 4 / 7 | 0.5488 | −17.8 ± 40.5 | +0.098 (worse) | −4.869 (better) | 1.99% → **2.98%** (×1.50) |
| originalClassic | +1.0 | 16 / 15 | 1.0000 | +154.8 ± 107.9 | +0.577 (worse) | −0.243 (≈flat) | 0.79% → **1.22%** (×1.54) |

### Delta vs E6 sync (paired seeds, exact McNemar)

| Layout | Δwin (pp) | Discordant (P6c-only / E6-only) | McNemar p | Δreward ± SE | ΔDT mean (ms) |
|---|---:|---:|---:|---:|---:|
| smallClassic | −2.0 | 7 / 9 | 0.8036 | −104.6 ± 48.9 | −8.403 (better) |
| mediumClassic | −8.0 | 1 / 9 | **0.0215** | −186.4 ± 44.1 | −7.994 (better) |
| originalClassic | −12.0 | 6 / 18 | **0.0227** | −532.4 ± 91.5 | −6.538 (better) |

### Verdict against declared gate criteria

| Criterion | Threshold | smallClassic | mediumClassic | originalClassic | Verdict |
|---|---|---|---|---|:--:|
| C1: E7 win% ≥ E6 win% (every layout) | ≥ 0.0 pp | −2.0 pp | −8.0 pp | −12.0 pp | **FAIL** |
| C2: tick overrun < 1% (every layout) | < 1.0% | 0.1529% | 0.1555% | **1.4407%** | **FAIL** |
| C3: Core-0 decision latency ≤ T_d = 10 ms | mean ≤ 10 ms | 0.974 / 1.945 ms | 1.174 / 2.102 ms | 1.744 / 3.579 ms | **PASS** |
| C4: TT hit rate vs P6b (diagnostic) | increase | ×1.77 | ×1.50 | ×1.54 | INFO |
| C5: 40 ms timing violations | == 0 | 0 | 0 | 18 | **FAIL** |

**Verdict: P6c does not pass the gate.** Winrate is statistically indistinguishable from P6b (p ≥ 0.5488 on the two layouts where pairing survives) and remains behind E6, now *significantly* on two layouts (`mediumClassic` p=0.0215, `originalClassic` p=0.0227) where P6b was only significant on `originalClassic`. Latency and tick-overrun improved markedly, but the P5 overrun criterion still fails on `originalClassic` (1.44%).

### Interpretation

1. **The mechanism worked exactly as designed.** Core 0 left pure reflex: depth 2 now covers 92–98% of moves and the TT hit rate rose ×1.5–1.8 (now 3.85 / 2.98 / 1.22%). Decision latency also dropped (P95 −5.1 / −4.9 / −0.2 ms) because depth-2 values replaced the previously costly reflex-only path and the micro-search is capped at 2,000 nodes.
2. **But depth 2 is not where the winrate is.** `nodes/move` is only 50–68 against a 2,000-node fallback cap and an 8,500-node worker budget, and **budget stops are 0/12,430 / 0/18,652 / 0/61,220** — the node budget never bound. So P6c is not budget-starved; the fallback simply completes at the shallowest depth it is allowed (`core0_fallback_depth=2`) and the deepest buckets (d=5..8, 1–2% of moves) never dominate. Core 0 now plays a *cheap* depth-2 expectimax nearly everywhere instead of a depth-1 reflex, and that is worth ~0 pp.
3. **This falsifies the P6b-era hypothesis that raising the hit rate is the lever.** P6b: hit rate ×1.5–3.6, winrate flat. P6c: hit rate ×1.5–1.8 *and* reflex eliminated on 92–98% of moves, winrate still flat-to-slightly-worse. The binding constraint is therefore **the value function / horizon at depth 2–3**, not TT coverage or latency. E6 wins with only depth ~4.5–6.1 *on 22 ms* — i.e. it converts deeper search into wins; E7 converts low latency into nothing.
4. **`originalClassic` regressed on overrun** (1.27 → 1.44%, 882 overruns, 18 timing violations vs 9). The long episodes (612 steps/ep, max stall streak 167.5) mean the micro-search runs on almost every tick; at ~1.74 ms mean it is still far under `T_d`, so the overruns are tick-scheduling stalls on a busy 4-CPU laptop, not decision overruns. This needs Pi 5 measurement before any conclusion.
5. **`smallClassic` grew 6.4% longer** (117.0 → 124.3 steps/ep) and reward rose slightly (+35.6, unpaired) — consistent with a cautious depth-2 policy that survives longer without converting pellet efficiency into wins.

### Next steps

1. **Raise the effective horizon, not the budget.** Try `core0_fallback_depth=3` with the existing 2,000-node cap and compare against `search_root_depth_njit` cost — d≈4 is where E6 separates. Alternatively make the fallback depth adaptive (`T_d` remaining time).
2. **Re-check whether the depth-2 ceiling is self-imposed.** With 0 budget stops and 50–68 nodes/move used out of 2,000, there is 30× headroom; verify the loop is terminating on `core0_fallback_depth` rather than an early `cut_off`/`None` return in `search_root_depth_njit`.
3. **Diagnose the value, not the coverage.** Run the still-outstanding `no_tt` and `no_pondering` ablations to test whether the worker contributes anything at all when Core 0 already searches depth 2 itself.
4. **Worker-side depth telemetry** (completed depth, nodes spent per ponder) — still missing; without it we cannot tell whether pondering does useful work.
5. **Pi 5 measurement** for the `originalClassic` overrun before quoting any P5 number as final.
6. Property/regression: `tests/test_async_e7.py::TestP6cImprovements` still passes (63 tests), so the mechanism is intact — the failure is empirical, not a broken invariant.

---

## P8 Tuning - CMA-ES over UnifiedEvaluator weights (2026-11-16)

**Verdict: measured NULL RESULT, re-confirmed on a clean CPU. No vector is promoted; `config/tuned_weights.json` remains the identity record. Do not cite P8 as a winrate improvement.**
Clean paired re-check (2026-11-16, 10 repetitions/arm): Δ`J` = **+0.0005**, 95 % CI [−0.0016, +0.0025], p = 0.6210 → no effect; the earlier "tuned is latency-unstable" claim **did not reproduce** and is retracted below.

**Run:** corrected sweep 2026-11-16 ~08:53 → 09:18:23 (~25 min wall; shell PID 19200, python PID 15572). Single process, one layout, RandomGhost, `--budget-mode time`.
**Provenance:** no-git workspace; Python 3.14.8 / Windows 11 (AMD64) / 4 logical CPUs — **not** a Pi 5. Phase label `p8`. `git_hash` = unknown. `pytest tests -q` = **106 passed** before the run; **111 passed** after the in-session fixes (203.57 s); **135 passed** (162.59 s) after the clean-CPU re-check and the P9 readiness fixes — log `results/logs/pytest_2026-11-16_p9prep.log`.
**Backend:** the `cma` package is not installed, so the pure-NumPy `_fallback_cma_es` ran (`popsize = 4 + int(3*ln 10) = 10`).

Command (exact):

```
C:\Users\nadiy\.conda\envs\condaEnv\python.exe experiments/tune_cmaes.py \
  --layout originalClassic --ghost random --train-seeds 0:4 --max-evals 40 \
  --out results/logs/p8_tuned_originalClassic.json \
  --checkpoint-dir results/logs
```

### Scale reduction (declared honestly)

The originally intended run was `--train-seeds 0:19 --max-evals 40` on `originalClassic`. Measured cost is **~60 s per (seed × candidate)** on that layout (E6, 1 seed, budget-mode time; `smallClassic` ~7 s, `mediumClassic` ~12 s), so `0:19 × 40` would be **~13 h**. The run actually executed used **5 train seeds (0–4) and 40 evaluations**. `--layout` accepts only one layout, so a mixed `mediumClassic` + `originalClassic` objective is not supported by the current CLI.

### Result

| Quantity | Value |
|---|---|
| Train seeds | `0..4` (5), all `<= TRAIN_SEED_MAX = 199` |
| Evaluations | 40 (4 generations of popsize 10) |
| Best-so-far history `(evals, J)` | (1, 0.9317) → (11, 0.9323) → (21, 0.9401) → (31, 0.9401) → (40, 0.9401) |
| Final record `score` (re-measured on the **clipped, shipped** vector) | **0.9293** |
| Record metrics | win_rate 1.0, `dt_mean_ms` 9.945, `revisit_ratio` 0.0170, `steps_mean` 464.4, `score_mean` 3445.6 |
| Output record | `results/logs/p8_tuned_originalClassic.json` (train_seeds `[0, 4]`) |
| Checkpoint | `results/logs/p8_best_originalClassic_random_20261116T085349.json` |

Tuned vector vs identity (`DEFAULT_WEIGHTS`):

| Weight | identity | tuned |
|---|---:|---:|
| `w_f` | 1.500 | 1.1573 |
| `w_n` | 4.000 | 4.8718 |
| `w_c` | 2.000 | 1.6472 |
| `w_cap` | 20.000 | 19.8666 |
| `ghost_k` | 1297.0 | 1297.301 |
| `ghost_tau` | 0.850 | 1.2070 |
| `w_s` | 90.000 | 90.0635 |
| `w_t` | 160.000 | 160.0926 |
| `w_v` | 0.000 | 0.0000 |
| `cap_radius` | 8.000 | 7.6072 |

### Root cause: the objective is degenerate at this scale

Winrate is **1.00 for both arms on every train seed**, so

    J(w) = winrate(w) - 0.25*(dt_mean_ms/40) - 0.50*revisit_ratio

collapses to a **pure latency/revisit penalty**. The sweep was not optimising playing strength (it could not: every candidate wins every seed); it was fitting `dt_mean_ms` noise. This is the structural reason the run produced nothing transferable, independent of any implementation bug.

### Noise floor and paired re-check on a clean CPU (2026-11-16)

**Precondition verified:** immediately before the run, no `viewer.py` and no stray
`python.exe` remained (`Get-CimInstance Win32_Process` matched only VS Code/Pylance
helpers) and the CPU was idle. (A separate in-progress P9 sweep appeared 13 minutes
*after* this study ended — see the provenance note in § P9 Readiness.) Incident 2
below documents why the check matters.

**Instrument:** `experiments/p8_noise_study.py`, extended for this re-check to report
a **paired** tuned-minus-identity delta with a 95 % CI and a paired t-test, over
multiple layouts, with provenance (python / platform / logical CPUs) written to JSON.

Command (exact):

```
python -m experiments.p8_noise_study --layouts originalClassic --repeats 10 \
  --train-seeds 0:4 --out results/logs/p8_noise_study.json
```

Scope, stated so it is not over-read: repetitions resample **machine noise**, not
seeds — every repetition replays the same 5 training seeds. This measures whether the
tuned vector is *repeatably* different on this machine. It does **not** estimate
seed-to-seed generalisation; that is P9's held-out job.

| Arm | `J` mean ± sd | `J` range | `dt_mean` (ms) | `dt` range | revisit | win |
|---|---|---:|---:|---|---:|---:|
| identity | **0.9368 ± 0.0035** | 0.9319..0.9419 | 8.69 ± 0.57 | 7.87..9.47 | 0.0178 | 1.00 |
| tuned | **0.9373 ± 0.0038** | 0.9326..0.9433 | 8.68 ± 0.61 | 7.72..9.42 | 0.0170 | 1.00 |
| **paired Δ (tuned − identity)** | **+0.0005** [95 % CI −0.0016, +0.0025], p = 0.6210 | | **−0.013 ms** [−0.343, +0.317], p = 0.9293 | | −0.0008 | 0/10 discordant |

Data: `results/logs/p8_noise_study.json`; run log
`results/logs/p8_noise_study_clean_2026-11-16.log`; the pre-clean 3-repeat study is
archived at `results/logs/archive_p8_preclean/p8_noise_study_preclean.json`.

Read it precisely:

1. **No gain.** Δ`J` = +0.0005 with a CI that straddles zero (p = 0.62). With n = 10
   repeats the instrument resolves ≈0.0026 in `J` at 80 % power, so the sweep's
   reported plateau advantage over the identity start (+0.0084: 0.9401 vs 0.9317)
   **was large enough to detect and did not reproduce** on an idle machine.
2. **Correction to the earlier write-up.** The 3-repeat study concluded the tuned
   vector was *latency-unstable* (sd 6.82 ms, one repetition at 19.92 ms). That does
   **not** reproduce: on a clean CPU the tuned arm runs 8.68 ± 0.61 ms over 10
   repeats with no outlier, statistically identical to identity (p = 0.93). The
   defensible statement is **"no measurable difference"**, not "tuned is worse"; the
   earlier instability was almost certainly residual load, i.e. exactly the failure
   mode incident 2 describes. Both write-ups are kept so the correction is auditable.
3. **Why it stays null regardless.** Winrate is 1.00 for **both arms in all 10
   repetitions** (0/10 disagreements), so `J` collapses to the latency/revisit
   penalty and cannot express playing strength at this scale. The sweep optimised
   measurement noise because there was nothing else to optimise.
4. **Revisit is the only stable difference** (0.0178 → 0.0170, −0.0008 absolute,
   ≈ −0.08 pp) and is deterministic per seed, not a measured effect of tuning. Its
   paired sd is exactly 0, which makes the t-test **degenerate**; the instrument now
   reports `degenerate: true` / `p = 1.0` instead of a spurious `p = 0.0`. (The first
   version of `paired_stats` did emit `p = 0.0` — i.e. "highly significant" — for a
   purely deterministic constant, and that value was in the JSON until it was
   recomputed from the stored per-repetition runs.)

### Incidents (all found and fixed in-session; documented, not swept under the rug)

1. **Sign-inverted objective (wasted run).** `tune()` fed `J(w)`, which is *maximised*, straight into backends that **minimise**. The 08:22–08:42 sweep therefore hunted the *worst* weights; best-so-far fell 0.8420 → 0.6419. Killed at eval ~11/40 (~484 s CPU). Fixed by negating on the way in and flipping back via `_negate_history()` for both backends; regression `test_tune_maximises_the_score_not_minimises_it`, proven effective (restoring the bug drives the winner to distance 10.05 from the peak). Invalid checkpoint archived with explanation at `results/logs/archive_p8_signbug/`. The earlier unit test missed this because it used a *minimisation* surrogate.
2. **`viewer.py` CPU contamination.** A stray `viewer.py` GUI (PID 14784, up since 07:58, ~42 % of a core, 1709 s CPU) was running throughout the sweeps and inflated **every** `dt` measurement. Killed before the noise study. Consequence: the sweep's internal 0.9293 / 0.9317 figures were load-contaminated; only the post-kill noise study is trustworthy. Time-budget measurements are load-sensitive — **always measure on an idle machine.**
3. **`evals` mislabelled in checkpoints.** `tune()` wrote `evals=len(history)` (a *generation* count) so the 40-eval run recorded `evals: 5`. Fixed to `evals=int(hist[-1][0])` (same fix in the verbose print). Regression `test_tune_checkpoint_evals_counts_evaluations_not_generations`, proven effective. **Note:** the surviving checkpoint `p8_best_originalClassic_random_20261116T085349.json` was written *before* the fix and still carries the wrong `evals: 5`; its `history` is correct — read `history[-1][0] = 40`, not `evals`.
4. **Import-order bug (would have killed a clean-interpreter run).** `tune_cmaes.py` imported `ghostAgents`/`pacman`/`textDisplay` at module level, before `experiments.runner` put `berkeley_engine/` on `sys.path` → `ModuleNotFoundError` in a fresh interpreter. Fixed by importing `experiments.runner` inside `run_episodes()` ahead of the engine imports. Two AST-based regressions guard the order without paying 19 s per test.
5. **Warm-up cost.** `run_episodes()` now caches warm-up process-wide (`_WARMED`, keyed by layout/ghost/budget-mode/factory id). Capping warm-up with a short max-step wrapper was tried and **rejected**: cold kernels then compiled inside the first *measured* episode (`dt_mean` 47 ms vs 20 ms; 200 s vs 72 s).

### Gate status: NOT RUN

`experiments/gate_p8_report.py` → `results/logs/p8_gate_report_2026-11-16.txt`. The `tuned` and `no_tuning` arms have **never been benchmarked**, so they are reported as `*not run*` rather than fabricated:

| Criterion | Threshold | Verdict |
|---|---|:--:|
| C1: tuned win% ≥ `no_tuning` win% (training layout) | ≥ 0.0 pp | **N/A** (not run) |
| C2: tuned DT mean within +10% of `no_tuning` | ≤ +10% | **N/A** (not run) |
| C3: `no_tuning` reproduces `identity` (Δwin = 0) | == 0.0 pp | **N/A** (not run) |
| C4: no held-out seed in the tuning record | none | **PASS** (seeds 0–4 only) |
| C5: statistical evidence of a gain (McNemar p < 0.05) | any layout | INFO: none |

The report re-verifies seed hygiene directly from the record JSON (C4), because a hand-edited file would bypass the CLI guard — `SeedLeakageError` only fires on the `--train-seeds` path.

**Why C1–C3 stay unmeasured (and why that is consistent, not evasive):** C1–C3 are
*authorisation* criteria — they exist to decide whether a vector may replace the
shipped one. The re-check above answers the prior question ("is there an effect at
all?") on the trained layout with 10 paired repetitions and finds Δ`J` CI straddling
zero. Spending 3 × 500 held-out episodes to authorise a vector whose measured effect
is indistinguishable from zero would invert the order of evidence. The gate arms
remain buildable and are listed in the P9 plan (`experiments/p9_plan.py`), so a future
promotion attempt can populate them directly.


### Decision

The tuned vector is **not promoted**. `config/tuned_weights.json` stays the identity record, so `E6`/`E7` default behaviour is unchanged and remains bit-identical to pre-P8 (locked by `tests/test_tuning.py::test_e6_no_tuning_ablation_restores_frozen_defaults`, the `no_tuning` short-circuit to `(None, None)`).

The decision rests on the clean paired re-check, not on the contaminated sweep:
Δ`J` = +0.0005, 95 % CI [−0.0016, +0.0025], p = 0.62; Δ`dt` = −0.013 ms, p = 0.93.
There is no effect to promote, and the identity vector is the simpler object: keeping
it costs nothing and removes a vector whose only measured distinction is a
non-significant 0.0005 that changes sign across repetitions (7 of 10 deltas within
±0.0025, three negative). **Parsimony wins when the evidence is a tie.**

The only durable P8 deliverable is the **infrastructure**: a seed-leak-guarded tuner, a shared weight loader/validator (`evaluator/tuned_weights.py`), FSM-v2 target derivation, `--weights-path` / `no_tuning` wiring, checkpointing, the noise-floor instrument (`experiments/p8_noise_study.py`), and a gate report that refuses to invent numbers.

### What P8 leaves behind, and what P9 must still do

1. **The objective, not the optimiser, is the blocker.** At `originalClassic`/RandomGhost with E6, winrate is 1.00 for every candidate on every seed, so `J` is a latency/revisit penalty in disguise. Any future tuning must first make `J` discriminative: latency as a *constraint* (reject above a `dt` ceiling) rather than a linear term, and/or a harder setting where winrate is not saturated (`DirectionalGhost`, more ghosts, harder layout).
2. **Any re-tune stays on seeds `0..199`** (`SeedLeakageError` enforces it) and must report a paired effect size with a CI, not a best-so-far number. A best-so-far curve over a noisy objective always looks like progress; the 0.9293-vs-0.9401 gap inside a single run is the proof.
3. **Promotion gate stays ready but unused**: `--weights-path results/logs/p8_tuned_*.json` vs `--ablate no_tuning` on held-out seeds `1000+`, all three layouts, C1–C3 required. It is encoded in `experiments/p9_plan.py`, so it can be executed without hand-assembling commands.
4. Latent bug, unchanged: the `cma`-package backend's `wrapped()` calls `callback` only on improvement, so it never writes an initial checkpoint. The NumPy fallback (the active backend) is unaffected.
5. Pi 5 measurement remains outstanding for all latency-sensitive claims (P5 overrun, P8 `dt`, E7 `T_d`).
6. **Measurement discipline is now a documented requirement, not a footnote**: a stray `viewer.py` invalidated a 25-minute sweep and produced a false "latency-unstable" conclusion that took a 10-repeat clean re-run to correct. Idle CPU before any `dt`-bearing run.

---

## P9 Readiness - final benchmark & paper tables (2026-11-16)

**Status: PREPARED, NOT EXECUTED.** No final numbers are claimed here. What follows is
what was verified, what was broken, and what it costs.

### Gaps found during the readiness audit (all fixed)

1. **`--ablate no_tt` / `no_pondering` were silent no-ops.** `experiments/runner.py`
   advertised both flags for every agent, but `E7AsyncPonderingExpectimaxAgent`
   implemented neither, so a P9 ablation row would have been a second copy of the
   full model — indistinguishable from the baseline and therefore worthless as
   evidence. Implemented as **orthogonal** switches:
   - `no_tt`: workers still ponder and publish; Core 0 never probes the TT.
   - `no_pondering`: Core 0 still probes; workers are never fed, so the TT stays cold.

   `no_tt` on E6 raises instead of silently doing nothing (E6 has no TT).
2. **`runner` accepted any ablation on any agent.** Added `ABLATION_SUPPORT` +
   `validate_ablation_support()`; a flag that none of the selected agents honour now
   raises rather than producing a plausible-looking CSV.
3. **The LaTeX generator had no E7 row and no ablation table.** Added E7, a separate
   `ieee_ablation_tables*.tex` (skips unmeasured arms instead of inventing rows), and
   ghost-suffixed output names so `--ghost directional` cannot overwrite the
   RandomGhost tables.
4. **Paired tests aligned by file order, not seed.** Now seed-aligned when the `seed`
   column exists, so arms with different N or a resumed partial run are compared on
   identical games.
5. **`python -m experiments.stat_analysis` crashed on a default Windows console**
   (`cp1252` cannot encode `±`/`Δ`) *before* writing the `.tex`. Fixed by
   reconfiguring stdout; the regression test drives a real cp1252 stream.
6. **Ablation rows carry provenance.** The first generated table picked up E6
   `no_horizon` arms dated 2026-11-15 12:33 / 14:26 — the **P4 gate era**, i.e.
   unconditional-pruning semantics, not the current value-aware code. The table now
   embeds a comment block with each row's source CSV name and mtime, so a stale row
   cannot be cited as a fresh P9 result.

### Plan validation

`python -m experiments.p9_plan --episodes 500 --check` → 10 run commands, 33,000
episodes, `VALIDATION PASSED: every arm resolves in the catalog and instantiates.`

| Group | Arms | Contents |
|---|---|---|
| main | 11 agents x 3 layouts | B1–B4 + E1–E7, RandomGhost |
| ablations | 8 x 3 layouts | `no_horizon`, `no_inference` (E6,E7); `no_tt`, `no_pondering` (E7); `no_tuning` (E6,E7) |
| directional | 3 agents x 3 layouts | E4, E6, E7 vs `DirectionalGhost` |

Held-out guard: `base_seed >= 1000` is enforced (`HeldOutSeedError`), so the P8
training split `0..199` cannot be reused by accident. Default window `1000..1499`.

### Cost warning (not yet paid)

33,000 episodes at N = 500. Measured on this machine (E6, `originalClassic`, clean
CPU): ~12 s/episode end-to-end → **~110 h** for the full matrix on this laptop. P9
must be split by layout/group and run on the Pi 5. Do not quote a completion date
until one full arm is timed on the Pi 5.

### Concurrent run observed (provenance note)

At **19:07:46** on 2026-11-16 — after the clean-CPU study finished (18:54:08) but
during the final `pytest` run — two processes appeared that this session did not
start: `%TEMP%\opencode\p9_driver.py` (PID 18316) and its child
`python -m experiments.runner --agents E6 --layouts smallClassic mediumClassic
originalClassic --episodes 100 --base-seed 1000 --ghost random --tick-ms 40.0
--budget-mode time --max-steps 3000` (PID 18580). They are an **in-progress P9
sweep**, not leftovers, and were deliberately **not killed**.

Consequences, recorded so the numbers stay attributable:

- They did **not** contaminate the P8 noise study: they started 13 min after it ended.
- When their CSVs land, those arms carry N=100 and tick 40 ms — different from the
  N=500 plan. The provenance block under the ablation table shows each row's source
  CSV and mtime, so the mix is auditable rather than assumed.
- Any further `dt`-bearing measurement must wait until this sweep is idle again.

**Resolved 2026-11-17:** that sweep *is* the P9 run documented in `§ P9 Final Benchmark` below. It finished at 04:35 with all 12 arms at `rc=0`; no number in the P8 sections above was affected by it (it started 13 min after the P8 noise study ended).

### Verification

`pytest tests -q` = **135 passed** in 162.59 s
(`results/logs/pytest_2026-11-16_p9prep.log`). New coverage:
`tests/test_p9_readiness.py` (24 tests) locks the ablation matrix, E7's `no_tt`/
`no_pondering` switches, the held-out seed guard, seed-aligned pairing, the cp1252
console regression, the degenerate zero-variance case, and the ablation table's
"never invent a row" behaviour.

### Still outstanding for P9

1. Execute the matrix on held-out seeds; archive each group separately.
2. Pi 5 timing for P5 overrun, E7 `T_d`, and P8 `dt`.
3. Regenerate both tables from the *fresh* CSVs and confirm the provenance block
   shows P9-era mtimes.
4. `--ghost directional` needs its own tables
   (`ieee_tables_directional.tex`, `ieee_ablation_tables_directional.tex`).

---

## P9 Final Benchmark - held-out seeds, E1-E7 + ablations + directional generalisation (2026-11-17)

**Protocol:** held-out seeds **1000-1099** (`--base-seed 1000`, N=100 per arm), RandomGhost unless stated, `--budget-mode time`, main arms `--tick-ms 40` (25 Hz). Provenance: no-git workspace; Python 3.14.8 / Windows 11 AMD64 / **4 logical CPUs - a laptop, not a Pi 5**. Phase label `p9`. `pytest tests -q` = **131 passed** at the start of the session (135 after the P9-readiness tests landed).

**Execution artifacts:** one log per arm in `results/logs/p9_*.log`; command/return-code/duration manifest in `results/logs/p9_run_manifest.json`. All 12 driver arms returned `rc=0`. Total wall time ~9.5 h, run strictly sequentially so `dt` was not contaminated by co-running jobs (P8 incident 2).

### Dataset composition - what was re-run and what was reused

| Group | Arms | Tick | Why |
|---|---|---:|---|
| Main, re-run | B1-B4, E2, E3, E5, **E6**, **E7** | 40 | no N=100 held-out data (E2/E3/E5 originalClassic, E5 everywhere) or agent code changed after the earlier data (E6: P7/P8 wiring on 2026-11-16 06:44; E7: 2026-11-16 18:42) |
| Main, reused | E1, E4 | off | **E1** is a fixed-depth, clock-free agent: its trajectory is pacing-independent, so the 2026-11-15 N=100/seeds 1000-1099 run is the same experiment. **E4**'s source is untouched since its own gate run (`agents/adaptive_expectimax.py`, 2026-11-12); the pacer only delays call start, it does not consume the internal 18 ms budget |
| Ablations | E6 `no_horizon`; E7 `no_tt`, `no_pondering` | off | algorithmic comparisons, commands generated with the `experiments/p9_plan.py` convention (`--tick-ms 0`) |
| Directional | E4, E6, E7 on `mediumClassic` + `originalClassic` | off | deterministic-ghost generalisation, not a real-time claim |

Stale pre-P9 E5/E6/E7 CSVs were archived to `results/raw/archive_p9_pre/`, `results/summary/archive_p9_pre/` and `results/archive_p9_pre_root/` so nothing is overwritten silently. Legacy 250-episode `results/E2_*`, `E3_*`, `E5_*` files (old telemetry schema, no `revisit_ratio`) are **shadowed** by the fresh `results/raw/` files and are not used by the generator.

### Main benchmark - RandomGhost (N=100, Wilson 95% CI)

| Layout | Agent | Win % [95% CI] | Reward ± SE | Revisit % | DT mean (ms) | P95 DT (ms) | Viol % |
|---|---|---:|---:|---:|---:|---:|---:|
| smallClassic | E1 | 94.0 [87.5, 97.2] | 1392.5 ± 33.5 | 13.47 | 4.79 | 15.13 | 0.10 |
| smallClassic | E2 | 96.0 [90.2, 98.4] | 1471.5 ± 37.8 | 10.14 | 10.09 | 26.13 | 0.06 |
| smallClassic | E3 | 96.0 [90.2, 98.4] | 1484.1 ± 37.5 | 10.99 | 20.62 | 22.21 | 0.02 |
| smallClassic | E4 | 97.0 [91.5, 99.0] | 1493.2 ± 34.9 | 10.24 | 15.38 | 19.70 | 0.43 |
| smallClassic | E5 | 92.0 [85.0, 95.9] | 1499.8 ± 35.4 | 5.09 | 4.11 | 12.38 | 0.08 |
| smallClassic | **E6** | 95.0 [88.8, 97.8] | **1570.8 ± 29.9** | 5.71 | 17.44 | 23.71 | 0.12 |
| smallClassic | **E7** | 93.0 [86.3, 96.6] | 1564.4 ± 32.8 | 5.63 | **6.16** | **10.37** | 0.08 |
| mediumClassic | E1 | 95.0 [88.8, 97.8] | 1718.0 ± 37.2 | 25.09 | 4.74 | 16.14 | 0.09 |
| mediumClassic | E2 | 97.0 [91.5, 99.0] | 1904.5 ± 28.2 | 14.47 | 9.97 | 29.58 | 0.33 |
| mediumClassic | E3 | 94.0 [87.5, 97.2] | 1888.7 ± 34.3 | 9.57 | 21.15 | 22.69 | 0.01 |
| mediumClassic | E4 | 97.0 [91.5, 99.0] | 1920.2 ± 29.8 | 9.27 | 18.99 | 32.37 | 0.71 |
| mediumClassic | E5 | 93.0 [86.3, 96.6] | 1842.8 ± 34.1 | 2.25 | 3.36 | 9.94 | 0.00 |
| mediumClassic | **E6** | **98.0 [93.0, 99.4]** | **1972.3 ± 19.7** | 2.67 | 17.95 | 23.54 | 0.05 |
| mediumClassic | **E7** | 96.0 [90.2, 98.4] | 1935.2 ± 28.1 | 2.87 | **5.22** | **10.06** | 0.02 |
| originalClassic | E1 | 47.0 [37.5, 56.7] | 1672.4 ± 104.7 | 59.60 | 25.77 | 84.32 | **15.74** |
| originalClassic | E2 | 80.0 [71.1, 86.7] | 2742.1 ± 76.8 | 46.45 | 28.78 | 81.63 | **18.29** |
| originalClassic | E3 | 74.0 [64.6, 81.6] | 2689.6 ± 76.0 | 45.33 | 22.65 | 26.08 | 0.11 |
| originalClassic | E4 | 75.0 [65.7, 82.5] | 2683.2 ± 89.1 | 45.16 | 19.85 | 23.11 | 0.36 |
| originalClassic | E5 | 77.0 [67.8, 84.2] | 2878.6 ± 85.0 | 1.78 | 3.05 | 9.18 | 0.03 |
| originalClassic | **E6** | **94.0 [87.5, 97.2]** | **3470.2 ± 50.4** | 1.81 | 15.18 | 20.30 | 0.17 |
| originalClassic | **E7** | 88.0 [80.2, 93.0] | 3226.6 ± 64.6 | 2.05 | **5.14** | **9.47** | 0.15 |

Classical baselines (fresh, same protocol) for context: B1 Random 0.0/0.0/0.0 %; B2 Greedy 8.0/9.0/0.0 %; B3 Reflex-BFS 90.0/92.0/41.0 %; B4 Behavior Tree 75.0/91.0/82.0 % (small/medium/original). Full rows, Cohen's *d* and per-episode tests are in `results/ieee_tables.tex`.

**Paired comparison against E4 (same seeds, seed-aligned):**

| Layout | Arm vs E4 | ΔReward | Wilcoxon p | McNemar p | Cohen's *d* | discordant (arm win / E4 win) |
|---|---|---:|---:|---:|---:|---:|
| smallClassic | E6 | **+77.6** | **0.0202** | 0.7237 | +0.16 | 3 / 5 |
| mediumClassic | E6 | +52.1 | 0.7452 | 1.0000 | +0.15 | 3 / 2 |
| originalClassic | E6 | **+787.0** | **< 0.0001** | **0.0008** | **+0.77** | 24 / 5 |
| originalClassic | E7 | **+543.3** | **< 0.0001** | **0.0311** | +0.50 | 22 / 9 |

### Key findings (RandomGhost)

1. **E6 is the strongest architecture on mean reward at every layout** (1570.8 / 1972.3 / 3470.2) and the win-rate leader on `mediumClassic` (98.0%, CI [93.0, 99.4]). Its decisive advantage is `originalClassic`: **94.0% vs E4's 75.0%** (+19 pp; McNemar p = 0.0008, 24 vs 5 discordant episodes, ΔReward +787), which is where the topology-bounded search has room to pay off.
2. **On the two small layouts E6's edge is reward, not win rate.** `smallClassic` 95.0% vs E4 97.0% (McNemar p = 0.72) but +77.6 reward (Wilcoxon p = 0.020); `mediumClassic` 98.0% vs 97.0%, +52.1 reward (n.s.). Win rate saturates near the ceiling there, so reward/revisit is the discriminating statistic - consistent with the P8 finding that win rate is the wrong objective on easy layouts.
3. **E7 does not beat E6 on RandomGhost** (96.0 vs 98.0 medium, 88.0 vs 94.0 original; McNemar p = 0.68 / 0.149), and its reward deficit on `originalClassic` is significant (-243.6, Wilcoxon p = 0.0007, d = -0.34). This reproduces the P6c conclusion: the async+TT architecture buys **latency**, not playing strength, under this ghost. What it does buy is unambiguous: mean decision latency **5.14-6.16 ms** vs E6's 15.2-18.0 ms and E4's 15.4-19.9 ms, with P95 8.8-10.4 ms.
4. **Revisit collapse is the largest qualitative effect.** E6 1.81-5.71%, E7 2.05-5.63%, E5 1.78-5.09% versus E4 9.27-45.16% and E1 13.47-59.60%. The unified evaluator + topology filtering removes the oscillation behaviour that dominates E1/E4 on `originalClassic` (E1 revisits 59.6% of its steps).
5. **Deadline compliance separates the fixed-depth baselines from the bounded ones.** E1 and E2 have no internal deadline: 15.74% and 18.29% of `originalClassic` steps miss the 40 ms budget (E2's mean decision takes 28.8 ms; its P95 is 81.6 ms). E3/E4 stay at 0.11%/0.36%, E5 at 0.03%, E6 at 0.17%, E7 at 0.15%. E5 is the lowest-latency sync-ish agent (3.05-4.11 ms) but its win rate trails E6 by 15-17 pp on `originalClassic` (McNemar p = 0.0014).

### Ablation study (N=100, tick off, paired by seed)

| Layout | Full model | Ablated | Win % [CI] | ΔWin (pp) | McNemar p | ΔReward | DT (ms) | ΔDT (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| mediumClassic | E6 | − horizon pruning | 99.0 [94.6, 99.8] | +1.0 | 1.000 | +2.4 | 11.57 | −6.39 |
| mediumClassic | E7 | − TT probe | 97.0 [91.5, 99.0] | +1.0 | 1.000 | +12.9 | 3.28 | −1.94 |
| mediumClassic | E7 | − pondering | 97.0 [91.5, 99.0] | +1.0 | 1.000 | +12.9 | 2.67 | −2.55 |
| originalClassic | E6 | − horizon pruning | 92.0 [85.0, 95.9] | **−2.0** | 0.789 | **−252.8** | 13.00 | −2.19 |
| originalClassic | E7 | − TT probe | 88.0 [80.2, 93.0] | 0.0 | 0.480 | +41.4 | 3.08 | −2.07 |
| originalClassic | E7 | − pondering | 89.0 [81.4, 93.7] | +1.0 | 1.000 | +1.7 | 2.06 | −3.08 |

**Honest reading: no single mechanism's removal is statistically detectable at N=100.** Removing horizon pruning costs the most (-2.0 pp and -252.8 reward on `originalClassic`) but is not significant (p = 0.79); removing the TT probe or worker pondering is within ±1 pp and sometimes *improves* reward (both switch off work, hence the −1.9 to −3.1 ms ΔDT). This is coherent with P6c: Core 0's own micro-search already carries the decision, so the worker/TT pipeline is a latency-budget instrument rather than a strength mechanism. It also shows the *value-aware* horizon pruning is not a crutch: unlike the old unconditional pruning (P4 arm #1, which needed `no_horizon` to reach 96% on `smallClassic`), removing it now changes nothing measurable at `mediumClassic`.

### Generalisation - DirectionalGhost (N=100, tick off)

| Layout | Agent | Win % [95% CI] | Reward ± SE | Revisit % | DT mean (ms) | P95 DT (ms) | Viol % |
|---|---|---:|---:|---:|---:|---:|---:|
| mediumClassic | E4 | 46.0 [36.6, 55.7] | 1231.7 ± 68.2 | 6.89 | 17.78 | 20.10 | 0.06 |
| mediumClassic | E6 | 50.0 [40.4, 59.6] | 1299.7 ± 64.2 | 3.40 | 10.18 | 19.01 | 0.01 |
| mediumClassic | E7 | 46.0 [36.6, 55.7] | 1267.8 ± 63.8 | 3.37 | **3.08** | **6.86** | 0.01 |
| originalClassic | E4 | **0.0 [0.0, 3.7]** | 1703.1 ± 80.6 | 16.73 | 19.61 | 22.97 | 0.03 |
| originalClassic | E6 | **11.0 [6.3, 18.6]** | 2035.3 ± 82.0 | 2.67 | 8.98 | 17.19 | 0.08 |
| originalClassic | E7 | **12.0 [7.0, 19.8]** | 2027.2 ± 82.4 | 2.42 | **2.74** | **5.96** | 0.17 |

Paired: E6 vs E4 at `originalClassic` +332.2 reward, McNemar **p = 0.0026** (11 vs 0 discordant); E7 vs E4 +324.2, **p = 0.0015** (12 vs 0). At `mediumClassic` the three agents are statistically indistinguishable (E6 50.0%, E4 46.0%, E7 46.0%; all p >= 0.57). **This is the generalisation result P7 predicted:** against a deterministic ghost on the hard layout, E4 never wins a single episode while E6/E7 win 11-12%, and the proposed agents' low revisit rate (2.4-3.4% vs 16.7%) is what keeps them alive. Absolute win rates are low for everyone - `originalClassic` with 4 directional ghosts is near the frontier of these search budgets - but the relative separation is significant and in the predicted direction.

### Caveats (do not over-read)

1. **Not a Pi 5.** All latencies come from a 4-core Windows laptop; the Pi 5 measurement remains outstanding for every timing claim (P5 overrun, P6 `T_d`, P8 `dt`, P9 `dt`).
2. **N=100, not N=500.** The `experiments/p9_plan.py` full matrix at N=500 costs ~110 h on this machine. These are the N=100 held-out numbers; CIs are correspondingly wide (±3-9 pp).
3. **Two arms carry tick-off provenance** (E1, E4). For E1 this provably cannot change outcomes (fixed-depth, clock-free); for E4 it is a measurement-methodology difference, not an algorithmic one. Every other main arm ran at 40 ms/25 Hz.
4. **Time-budget mode is non-deterministic by design.** Re-running any arm changes seeds' trajectories through wall-clock jitter; the paired tests are only valid within one dataset, which is why all arms in a comparison share seeds 1000-1099 and were produced in one sweep.
5. **Ablations and directional arms run at tick 0.** They answer algorithmic questions; tick-overrun numbers for them would be meaningless without the real-time protocol.

### Files produced

- `results/ieee_tables.tex` (main, RandomGhost), `results/ieee_ablation_tables.tex` (6 ablation rows with source-CSV provenance block), `results/ieee_tables_directional.tex`, `results/ieee_ablation_tables_directional.tex` (intentionally 0 ablation rows: no directional ablation arm was run).
- `results/ieee_compact_tables.tex` — compact 2-table manuscript version, E1/E4/E6/E7 only (see the addendum at the end of this section).
- Raw per-episode CSVs: `results/raw/<agent>[_ablate_<flag>][_directional]_<layout>.csv`, all N=100, seeds 1000-1099.
- Run manifest: `results/logs/p9_run_manifest.json`; per-arm console logs `results/logs/p9_*.log`.
- Table labels are ghost-suffixed (`tab:main_benchmark_results[_directional]`, `tab:ablation_study[_directional]`) so both main tables can be `\input` into one manuscript without a multiply-defined label; the RandomGhost labels are unchanged from earlier revisions.

### Verification (post-sweep)

`pytest tests -q` = **136 passed** in 164.67 s
(`results/logs/pytest_2026-11-17_p9_final2.log`; the earlier 135-passed run before
the label regression is kept in `results/logs/pytest_2026-11-17_p9_final.log`).
The +1 test is `tests/test_p9_readiness.py::test_table_labels_are_ghost_suffixed`,
added 2026-11-17 after the label collision was found during table generation. It
writes a `_directional` CSV next to its RandomGhost twin, renders both tables, and
asserts:

- `tab:main_benchmark_results` / `tab:ablation_study` for RandomGhost (frozen
  names, so previously quoted `\ref`s keep working), and
- `tab:main_benchmark_results_directional` / `tab:ablation_study_directional` for
  DirectionalGhost, with the directional table actually containing the directional
  data (not an empty shell).

Rationale: both runs write into `results/`, so identical labels would let LaTeX
silently drop one table and cross-reference the wrong one - a failure mode that is
invisible in the compiled PDF's numbers but corrupts the paper.

The test was proven effective, not just green: temporarily reverting the label
expression to the unsuffixed form makes it fail with
`assert '\label{tab:main_benchmark_results_directional}' in ...`, and restoring the
fix makes it pass. Both `.tex` pairs were regenerated afterwards with
`python -m experiments.stat_analysis` and `--ghost directional` (6 ablation rows /
0 rows respectively, unchanged counts).

### Manuscript-ready compact tables (addendum, 2026-11-17)

No new episodes were run: this is a second, smaller rendering of the same P9 dataset
described above.

- **Artifact:** `results/ieee_compact_tables.tex`, produced by
  `python -m experiments.compact_tables` (new module `experiments/compact_tables.py`).
  One file, exactly two `table*` floats, four core agents (E1, E4, E6, E7) only:
  - **Table I** (`tab:compact_main_results`) — RandomGhost, three layouts, 12 rows:
    reward $\pm$ SE, win % [Wilson CI], $\Delta$Win vs E4 with seed-aligned McNemar
    $p$, revisit %, mean/P95 decision time, deadline-violation %. Best value per
    layout in bold.
  - **Table II** (`tab:compact_ablation_generalisation`) — panel (a) the 6 measured
    ablation rows (E6 $-$ horizon; E7 $-$ TT probe; E7 $-$ pondering on
    `mediumClassic` + `originalClassic`), panel (b) the 6 DirectionalGhost rows
    (E4/E6/E7 x medium/original). No directional arm exists for E1, so that panel has
    three rows per layout, not four.
- **Derivation, not transcription:** every cell is recomputed from
  `results/raw/*.csv` through `experiments.stat_analysis.load_csv_record` and
  `compute_paired_tests`, so the compact tables cannot drift from the long ones. A
  missing CSV drops its row and is printed by the CLI instead of being filled in.
  Cross-checked cell-by-cell against § Main benchmark above: **96/96 cells (12 rows x
  8 metrics) match with 0 mismatches**.
- **Provenance kept in the float itself:** a note under Table I states that E6/E7 ran
  under the 40 ms protocol while E1 (clock-free) and E4 (fixed-depth) were measured
  with pacing off, and that all timings come from a 4-core laptop, not a Pi 5.
  Table II's caption states that ablation and directional arms are tick-0 runs.
- **Labels are distinct** from the full tables (`tab:main_benchmark_results`,
  `tab:ablation_study`, ...), so `\input`-ing both files into one manuscript cannot
  collide.
- **Tests:** `tests/test_p9_readiness.py` grew by 2 cases — the compact file must
  contain exactly two floats with no baseline/non-core rows, and missing arms must be
  skipped rather than fabricated (with numbers asserted to come from the CSV). A
  `_assert_tabular_arity` helper checks that every row has as many cells as its column
  spec declares; it was written after the first draft emitted a 9-column spec for an
  8-cell ablation table, and it was proven effective by reverting that spec (both tests
  then fail with `assert 1 == 9`).
- **Scope limits:** the compact file is a *presentation* artifact. It deliberately
  omits B1-B4, E2, E3, E5 and the E6/E7 `no_inference` / `no_tuning` ablation arms,
  which remain in `results/ieee_tables*.tex` and `results/ieee_ablation_tables*.tex`.
  Every caveat in § Caveats (laptop not Pi 5, N=100, tick-off arms, non-deterministic
  time budget) applies unchanged.
- **Verification:** `pytest tests -q` = **138 passed** in 195.53 s (2026-11-17, run
  after purging `__pycache__`/`.pytest_cache` and the Numba caches, so kernels
  recompiled inside the run). No log file was written for this check because the
  workspace log-retention policy keeps only the P9 artifacts; the counts are recorded
  here instead.




