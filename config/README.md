# `config/` — Evaluator weights and runtime parameters

This directory holds the **only** persistent configuration consumed at run time:
the tunable weight vector of the single unified evaluator `E(s; w)`.

Everything else (search budgets, tick period, pruning tolerance, TT geometry)
is a documented default constant in the module that owns it, and is listed at the
bottom of this file so a reviewer can find every knob in one place.

```text
config/
├── README.md            <- this document
└── tuned_weights.json   <- evaluator/FSM weight record (loaded by E6/E7)
```

---

## 1. `tuned_weights.json`

### 1.1 What reads it

| Consumer | Function | Behaviour |
|---|---|---|
| `evaluator/tuned_weights.py` | `load_tuned_weights()` | Parses + validates the record into a `float64[10]` vector |
| `evaluator/tuned_weights.py` | `derive_mode_targets()` | Rescales the 4 FSM v2 mode targets by the tuned/default ratio |
| `agents/sync_topology_expectimax.py` (E6) | `resolve_tuned_targets()` | Uses the vector for both the search evaluator and the FSM targets |
| `agents/async_pondering_expectimax.py` (E7) | `resolve_tuned_targets()` | Same vector on Core 0 (reflex + micro-search) and in the workers |
| `experiments/runner.py` | `--weights-path` | Overrides the default path; `--ablate no_tuning` ignores it entirely |

`resolve_tuned_targets()` precedence is: explicit in-memory `base_weights`
(highest) > `--weights-path` > `config/tuned_weights.json` (default). If the file
is absent the agents fall back to `DEFAULT_WEIGHTS` and `MODE_TARGET_WEIGHTS`,
which is exactly the frozen pre-P8 behaviour.

### 1.2 Record schema

```jsonc
{
  "version": 1,                     // schema version (currently 1)
  "phase": "p8",                    // provenance label of the producing phase
  "objective": "...",               // what the tuner maximised
  "train_seeds": [0, 199],          // inclusive training seed window (never >= 1000)
  "timestamp": "2026-11-16T06:49:03",
  "weights": { "w_f": 1.5, ... },   // named form (10 keys, order irrelevant)
  "vector":  [1.5, ...],            // flat form; takes precedence over "weights"
  "metrics": {},                    // optional re-measured objective components
  "note": "..."                     // free-form human note
}
```

Rules enforced by `validate_weights()` — a corrupt record fails loudly instead of
silently degrading the agent:

* exactly **10** entries, all finite;
* every component `>= 0`, except `w_v` which may be `0.0`;
* `ghost_tau > 0` and `cap_radius > 0`;
* either `vector` or the complete named `weights` mapping must be present.

Additional top-level keys are ignored by the loader, so this record doubles as
its own documentation (see `parameter_docs` and `unit_notes` in the shipped file).

### 1.3 The ten weights (indices are fixed)

| Idx | JSON key | Python constant | Default | Meaning |
|---:|---|---|---:|---|
| 0 | `w_f` | `W_FOOD_DIST` | 1.5 | Pull toward the nearest pellet: `- w_f * D_food[pac]` |
| 1 | `w_n` | `W_FOOD_COUNT` | 4.0 | Pressure to finish the level: `- w_n * num_food` |
| 2 | `w_c` | `W_CAP_DIST` | 2.0 | Capsule pull, active only when an active ghost is within `cap_radius` |
| 3 | `w_cap` | `W_CAP_COUNT` | 20.0 | Value of capsules still on the board: `- w_cap * num_capsules` |
| 4 | `ghost_k` | `W_GHOST_K` | 1297.0 | Amplitude `K` of the smooth active-ghost potential `K * exp(-d / tau)` (≈ 400 at `d = 1`) |
| 5 | `ghost_tau` | `W_GHOST_TAU` | 0.85 | Decay length `tau` of that potential (must be `> 0`) |
| 6 | `w_s` | `W_SCARED` | 90.0 | Attraction to scared ghosts, `sum d_g < timer_eff` of `w_s / (d_g + 1)` |
| 7 | `w_t` | `W_TRAP` | 160.0 | Penalty for standing inside a dead-end pocket that a ghost can seal |
| 8 | `w_v` | `W_VORONOI` | 0.0 | Optional Voronoi safe-territory bonus (ablatable; only component allowed to be 0-by-choice) |
| 9 | `cap_radius` | `W_CAP_RADIUS` | 8.0 | Ghost threat radius that activates the capsule-distance term (must be `> 0`) |

The evaluator itself is path-independent: `E(s; w) = score + Phi(s; w)`, and the
TT stores `Phi`-based **value-to-go**, so an entry is reusable from any path that
reaches the same Zobrist state.

### 1.4 Seed policy (do not break this)

* **Training / tuning seeds:** `0 .. 199` (`TRAIN_SEED_MAX = 199`).
* **Held-out reporting seeds:** `1000 .. 1000 + N - 1` (`TEST_SEED_FLOOR = 1000`).
* `experiments/tune_cmaes.py::parse_seed_spec()` raises `SeedLeakageError`
  (a `ValueError`) for any seed `>= 1000` or `> 199`, so a tuning run physically
  cannot touch the seeds used for the paper tables.

### 1.5 Shipped record is an identity record

The committed `tuned_weights.json` is **deliberately the identity vector**
(`weights == DEFAULT_WEIGHTS`). The one real CMA-ES run performed in P8 produced a
statistically null result (ΔJ = +0.0005, 95 % CI [-0.0016, +0.0025], p = 0.62) and
was **not** promoted, so shipping identity keeps default E6/E7 behaviour
bit-for-bit identical to pre-P8 code
(`tests/test_tuning.py::test_e6_no_tuning_ablation_restores_frozen_defaults`).

Do **not** hand-edit the numbers to claim a tuned result: the gate report reads the
record and will reject/flag a vector whose `train_seeds` fall outside `0..199`.

### 1.6 Regenerating the record

```bash
# Tune on training seeds only (cost scales with seeds x evaluations x layout).
python experiments/tune_cmaes.py \
    --layout originalClassic --ghosts random --train-seeds 0:4 \
    --max-evals 40 --budget-mode nodes \
    --out config/tuned_weights.json --checkpoint-dir results/logs

# Inspect / dry-run the value without touching the shipped record:
python experiments/tune_cmaes.py --layout smallClassic --train-seeds 0:0 \
    --max-evals 2 --out results/logs/scratch_weights.json
```

`--out` defaults to `config/tuned_weights.json`; prefer a separate path until a
promotion decision is made.

---

## 2. `config.py` (repository root)

Classical reward matrix and coarse budgets shared by every agent:

| Symbol | Value | Use |
|---|---:|---|
| `TIME_BUDGET_MS` | 40.0 | Real-time decision budget = 25 Hz tick period |
| `INTERNAL_DEADLINE_S` | 0.035 | Legacy 35 ms internal cutoff (E3/E4 era) |
| `GAMMA` | 0.99 | Discount retained for legacy agents |
| `EVAL_EPISODES` | 250 | Legacy default episode count |
| `LAYOUTS` | `smallClassic, mediumClassic, originalClassic` | Default layout set |
| `REWARD_MATRIX` | pellet 10, ghost 200, win 500, lose -500, step -1 | CS188 reward table |

---

## 3. Runtime constants that live in code (single source of truth)

These are intentionally **not** duplicated in JSON: each is defined next to the
kernel or policy that uses it, so there is no second copy to drift.

| Parameter | Value | Where | Meaning |
|---|---:|---|---|
| `HORIZON_EPSILON` | 1.0 | `agents/sync_topology_expectimax.py` | Max accepted ghost-potential drift when freezing a far ghost (N1 value-aware bound) |
| `D_MAX` | 16 | `agents/sync_topology_expectimax.py` | Static ID depth ceiling; the deadline / node budget is the real limiter |
| `deadline_s` | 0.022 (22 ms) | `E6SyncTopologyExpectimaxAgent.__init__` | Per-move wall-clock budget in `budget_mode="time"` |
| `max_nodes_per_move` | 8500 | `E6SyncTopologyExpectimaxAgent.__init__` | Hard node cap; also the only limiter in `budget_mode="nodes"` |
| `DEFAULT_PERIOD_MS` | 40.0 | `edge/pacer.py` | Tick period `T` = 25 Hz (`--tick-ms 40`); `0` disables pacing |
| `DEFAULT_SPIN_TAIL_MS` | 0.5 | `edge/pacer.py` | Busy-wait tail after the coarse sleep, sub-ms tick precision |
| `DEFAULT_DECISION_DEADLINE_MS` | 10.0 | `edge/pacer.py` | Core-0 latency target `T_d` (`--decision-deadline-ms`) |
| `PONDER_DEPTH` / `PONDER_DEPTH_MAX` | 3 / 8 | `edge/worker_v2.py` | Worker breadth-first seeding depth / hard ID ceiling |
| `num_workers` | 3 | `runner.get_agent_catalog()` | Lazy-SMP worker processes for E7 |
| `core0_fallback_depth` | 5 | `E7AsyncPonderingExpectimaxAgent` | Core-0 micro-search depth when the TT misses |
| `core0_fallback_nodes` | 3500 | same | Node cap for that micro-search (honoured in both budget modes) |
| `core0_fallback_ms` | 7.0 | same | Wall-clock cap for the micro-search in `time` mode (< `T_d`) |
| `core0_fallback` node budget for publishing | 8500 | same | Budget handed to workers with each post-decision snapshot |
| TT geometry | `2^18` entries × 16 B = 4 MB | `edge/tt_shm.py` | Lock-free table; per entry `[key XOR data, data]` |
| `TT VALUE_SCALE` | 128.0 | `edge/tt_shm.py` | Fixed-point resolution (≈ 0.0078 pt) for value-to-go |
| FSM `beta` | 0.30 | `fsm/mode_fsm_v2.py` | EMA smoothing rate `w_t = (1-β)w_{t-1} + βw*(mode)` |
| FSM `min_dwell` | 3 ticks | `fsm/mode_fsm_v2.py` | Minimum mode lifetime (bypassed when `d_active <= 1.5`) |
| FSM hysteresis band | enter FLEE `<= 3`, exit `> 5` | `fsm/mode_fsm_v2.py` | Schmitt-trigger pair that kills the EAT/FLEE limit cycle |
| `GHOST_PROB_ATTACK` / `GHOST_PROB_SCARED_FLEE` | 0.8 / 0.8 | `inference/ghost_belief.py` | `DirectionalGhost.bestProb` used by the Bayesian likelihood |
| `GhostBeliefTracker.forgetting` | 0.98 | `inference/ghost_belief.py` | Prior pull toward 0.5 before each Bayes update; posterior clamped to `[0.02, 0.98]` |
| `PROB_EDGE` | 0.02 | `inference/ghost_belief.py` | Numerical floor on per-edge likelihoods |

### Budget modes

* `--budget-mode time` — wall-clock deadline; realistic edge behaviour,
  **non-deterministic** (re-runs change trajectories). Use for latency claims.
* `--budget-mode nodes` — node cap only; no wall-clock reads in the decision path,
  so two runs with the same seed produce identical traces
  (`tests/test_budget_mode.py`). Use for algorithmic ablations and CI bisects.
  E5 is rejected in this mode (its Core 0 still polls workers through a wall-clock
  window); E6/E7 accept it.
