# Topology-Bounded Asynchronous Expectimax for Real-Time Stochastic Adversarial Environments

Reference implementation and held-out benchmark of two Pac-Man agents — **E6**, a
synchronous *topology-bounded, value-aware Expectimax*, and **E7**, a lock-free
*shared-memory pondering* extension — built on the UC Berkeley CS188 engine under a
strict **40 ms (25 Hz)** real-time decision budget.

The repository also keeps the frozen E1–E5 lineage (fixed-depth, mode-FSM, adaptive
iterative-deepening, fast topology-bounded, and the original multi-core shared-memory
agent) plus classical baselines, so every claim has a paired ablation against a
reproducible reference.

> **Ghost engine:** `berkeley_engine/` is the unmodified CS188 Pac-Man environment
> (`RandomGhost`, `DirectionalGhost`, layouts, reward rules). Only the Pac-Man agent
> is developed here.

---

## Table of contents

1. [Results at a glance](#1-results-at-a-glance)
2. [Architecture](#2-architecture)
   - [2.1 System overview](#21-system-overview)
   - [2.2 E6 — synchronous topology-bounded Expectimax](#22-e6--synchronous-topology-bounded-expectimax)
   - [2.3 E7 — lock-free shared-memory pondering](#23-e7--lock-free-shared-memory-pondering)
   - [2.4 Supporting components](#24-supporting-components)
   - [2.5 Agent catalog](#25-agent-catalog)
3. [Repository layout](#3-repository-layout)
4. [Installation & environment setup](#4-installation--environment-setup)
5. [Configuration & parameters](#5-configuration--parameters)
6. [Usage guide](#6-usage-guide)
7. [Held-out benchmark results (P9)](#7-held-out-benchmark-results-p9)
8. [Reproducibility & provenance](#8-reproducibility--provenance)
9. [Known limitations](#9-known-limitations)
10. [References](#10-references)

---

## 1. Results at a glance

Held-out seeds `1000–1099` (`N = 100` per cell), RandomGhost, 4-core laptop.
Cells compare the four core architectures **E1 / E4 / E6 / E7**:

| | `smallClassic` | `mediumClassic` | `originalClassic` |
|---|---:|---:|---:|
| Best win rate | E4 · 97.0 % | **E6 · 98.0 %** | **E6 · 94.0 %** |
| Best mean reward | **E6 · 1570.8** | **E6 · 1972.3** | **E6 · 3470.2** |
| Lowest decision latency | E1 · 4.79 ms | E1 · 4.74 ms | **E7 · 5.14 ms** |

* **E6 is the strongest architecture on mean reward in every layout.** Its decisive
  win is `originalClassic`: **94.0 % vs E4's 75.0 %** (+19 pp, McNemar *p* = 0.0008,
  24 vs 5 discordant episodes, ΔReward +787).
* **E7 buys latency, not playing strength.** Mean decision latency 5.14–6.16 ms
  (P95 8.8–10.4 ms) versus E6's 15.2–18.0 ms and E4's 15.4–19.9 ms, at −1 to
  −6 pp win rate versus E6.
* **Oscillation collapses** from 9.3–45.2 % (E4) and 13.5–59.6 % (E1) to
  1.8–5.7 % for E6/E7.
* No single E6/E7 mechanism is individually significant at `N = 100` (see
  [§ 7.2](#72-component-ablation)); the TT/pondering pipeline is a latency
  instrument, and the value-aware horizon is *not* a crutch (unlike the earlier
  unconditional pruning).

Full numbers, confidence intervals and statistics: [§ 7](#7-held-out-benchmark-results-p9).

---

## 2. Architecture

### 2.1 System overview

```text
                        game loop (Core 0 / main process)
  s_t ──► publish snapshot (seqlock, Zobrist hash) ──────────────┐
   │                                                             ▼
   │                                        ┌──────────────────────────────────┐
   │                                        │ Shared memory                    │
   │                                        │  • state snapshot v2 (34 slots)  │
   │                                        │  • lock-free TT, 2^18 × 16 B     │
   │                                        └──────────────────────────────────┘
   │                                             ▲     ▲     ▲
   ├─► 2-core pocket safety filter (O(1))        │     │     │
   ├─► ModeFSM v2 → smooth weights w_t      W1 (d≤2…) W2 (d≤3…) W3 (d≤4…)
   ├─► TT probe per post-decision Zobrist hash    │     │     │
   ├─► Core-0 micro-search (depth ≤ 5)       Lazy-SMP iterative deepening
   ├─► reflex depth-1 (same evaluator)       + value-aware horizon pruning
   ├─► oscillation guard (tabu, commitment, cycle escape)
   └─► argmax Q → publish post-decision state → workers ponder ghost outcomes
```

Both agents share one forward model, one evaluator `E(s; w)` and one FSM policy
layer. The **only** difference is where the search runs.

### 2.2 E6 — synchronous topology-bounded Expectimax

`agents/sync_topology_expectimax.py`

1. **CS188-faithful flat forward model** (`engine/forward_model.py`, `@njit`).
   Turn order Pac-Man → ghost `1..n`; ghost legal actions never include `Stop` and
   never reverse unless the ghost is in a dead end; ghost speed `1.0` active /
   `0.5` scared, represented in **doubled integer coordinates** so half-cell
   positions such as `3.5` are exact; an eaten scared ghost respawns at its start
   cell with `scaredTimer = 0`; when the timer becomes 1 the position snaps to the
   nearest grid point. All constants are read from `berkeley_engine/pacman.py`.
   A differential test over ≥ 10 000 random transitions per layout keeps this at
   **0 mismatches** against the reference engine.

2. **Value-aware interaction-horizon pruning (Theorem N1 + P4 fix).**
   At remaining depth `r` plies, a ghost at maze distance `d(p, g) > 2r` cannot
   collide with Pac-Man inside the horizon, so it can be frozen (one transition,
   no chance branching). Collision-exactness alone is *not* value-exactness: the
   evaluator scores ghost proximity through `K·exp(-d/τ)`, so freezing a far ghost
   silently assumes it never approaches. E6 therefore freezes only when **both**
   hold:

   ```text
   d(p, g) > 2r                     (no collision inside the horizon)
   K · exp(-(d - 2r)/τ) < HORIZON_EPSILON   (residual potential drift negligible)
   ```

   With the default `K = 1297`, `τ = 0.85`, `HORIZON_EPSILON = 1.0`, this requires
   `d ≥ 2r + 7`. The earlier unconditional version cost 7–8 pp of win rate on the
   compact maps; the value-aware version is not measurably worse than no pruning
   at all.

3. **Strict full-depth iterative deepening** `d = 1 … D_MAX (16)` with
   previous-iteration move ordering. A partially completed depth is discarded —
   actions are only ever compared at the same completed depth. The static
   `height ≤ 8 → d ≤ 3` cap from the E4 era is gone: the deadline (`22 ms`) and the
   node budget (`8 500` nodes/move) are the only limiters.

4. **Numba kernels** on flat C-contiguous arrays; `@njit(cache=True)` everywhere
   except the self-recursive Expectimax kernel, whose on-disk artifact is not
   safely reloadable on Numba 0.68.1 / Python 3.14 / Windows (it is compiled
   in-process and absorbed by the `registerInitialState()` warm-up). JIT
   compilation is always excluded from measured latency.

5. **Unified evaluator, hysteresis FSM, oscillation guard and 2-core pocket
   filter** (next sections) are integrated, not bolted on.

### 2.3 E7 — lock-free shared-memory pondering

`agents/async_pondering_expectimax.py`, `edge/worker_v2.py`, `edge/shm_v2.py`,
`edge/tt_shm.py`

* **Snapshot v2** (`edge/shm_v2.py`, 34 header slots): full flat state, ghost
  directions, doubled coordinates, respawn starts, Zobrist hash, active weight
  vector, node budget, per-ghost `p_dir` posteriors — published under a seqlock so
  Core 0 never blocks and never reads a torn frame.
* **Lock-free transposition table** (`edge/tt_shm.py`): `2^18` entries × 16 B
  (4 MB). Each entry is `[key XOR data, data]` (Hyatt-style XOR checksum), so a
  torn read/write is detected without a lock. `data` packs value-to-go (int16
  fixed point, `VALUE_SCALE = 128`), depth, best action, exact flag and age. The
  stored value is **value-to-go** (`Phi`-based, path-score subtracted), so an entry
  reached along a different path remains valid. Replacement prefers deeper
  entries, then lower age.
* **Lazy-SMP workers** (3 processes): each runs iterative deepening from the same
  root with a different start depth/ordering and shares the TT. Results are keyed
  by exact Zobrist hash — **never** by `seq_id` or staleness decay.
* **Post-decision pondering** (P6c/P6d): after choosing `a*`, Core 0 publishes
  `σ_{a*}(s_t)` with `is_post_decision=True`. Workers enumerate the combined ghost
  outcomes breadth-first, sweep `depth ∈ {1, 2}` over **all** successors (so almost
  every `s'_{t+1}` gets an entry), then deepen the remaining budget up to
  `PONDER_DEPTH_MAX = 8`. This is what makes a TT probe on the next tick likely to
  hit instead of always missing on the state Core 0 just published.
* **Core 0 decision path**: legal actions → 2-core pocket safety filter → FSM v2
  weights → TT probe per post-decision hash → **bounded micro-search**
  (`depth ≤ 5`, `3 500` nodes, `7.0 ms`, always below the 10 ms `T_d`) → depth-1
  reflex with the same evaluator. Values are merged per action with
  *deepest-wins* (TT wins ties). `--budget-mode nodes` remains deterministic
  because every branch is capped by node counts, not wall clock.
* **`tt_hit_rate`** is logged per episode. P6c lifted it from 0.2–1.3 % to
  1.2–3.9 % and moved Core 0 out of pure reflex (depth 2 in 92–98 % of moves), but
  **win rate did not improve** — the binding constraint is value quality at depth
  2–3, not TT coverage. That negative result is documented rather than hidden.

### 2.4 Supporting components

| Component | File | What it does |
|---|---|---|
| **Layout compiler / 2-core dead-end peeling** | `engine/layout_compiler.py` | Maps non-wall cells to indices, builds the `nbr[N,4]` neighbour table, degree array, maze-distance LUT and BFS distance rows. Iteratively peels degree-1 vertices to obtain tree-shaped dead-end pockets: entrance cell, depth into the pocket, and pocket length `L`. Entering a pocket is only safe when every active ghost is farther than `2L + 1` from its mouth — an O(1) probe per action that catches traps a depth-3 search cannot see. |
| **Unified potential-field evaluator** | `evaluator/unified_eval.py` | A single `E(s; w) = score + Φ(s; w)` used by Core 0, the Numba search and the workers: `Φ = −w_f·D_food − w_n·num_food − w_c·D_capsule − w_cap·num_capsules − K·Σ exp(−d_g/τ) + w_s·Σ_scared 1/(d_g+1) − w_t·trap + w_v·Voronoi`. O(1) per leaf; smooth ghost gradient everywhere (the old step penalties had no gradient beyond distance 4, which created phantom walls and cycles). |
| **Food field** | `evaluator/food_field.py` | Multi-source BFS with the 3 nearest *labelled* foods per cell, so pellets eaten inside the tree are skipped without recomputing the field. |
| **Hysteresis FSM v2** | `fsm/mode_fsm_v2.py` | 4 tactical modes (EAT_PELLETS, FLEE_GHOST, RAID_POWER, CHASE_GHOST) with Schmitt-trigger bands (enter FLEE at `d ≤ 3`, leave only above `5`), dwell time 3 ticks, and exponentially smoothed weights `w_t = (1−β)w_{t−1} + βw*(mode)`, `β = 0.30`. **No per-action bonus exists** — the FSM may only modulate the evaluator's weight vector, so it cannot fight the search. |
| **Oscillation guard** | `agents/oscillation_guard.py` | Visit penalty/tie-break, target commitment, and a cycle detector (window of 12 positions, periods 2–4) that switches to an escape target. Activation frequency is reported as a metric. |
| **Online ghost-type inference** | `inference/ghost_belief.py` | Per-ghost Bayesian posterior over {Random, Directional}. `@njit` kernels reproduce `DirectionalGhost.getDistribution` exactly (`bestProb = 0.8`, Manhattan distance, scared flee inverted) and are validated against the *real* CS188 implementation at `1e-12`. The chance node uses `P(a) = p_dir·P(a|Directional) + (1−p_dir)/|L|`; `p_dir = 0` restores the uniform model bit-for-bit. With exponential forgetting (`0.98`) and clamping to `[0.02, 0.98]`. |
| **Real-time pacer** | `edge/pacer.py` | Fixed tick period (default 40 ms), coarse sleep + 0.5 ms spin tail, resynchronisation after stalls, and separate metrics for **Core-0 decision latency** (`T_d = 10 ms`) and **tick duration** (overrun when a tick starts late). |

### 2.5 Agent catalog

List at run time with `python -m experiments.runner --list-agents`.

| Code | Agent | Role |
|---|---|---|
| `B1` | `B1_Random` | Uniform random legal action (lower bound) |
| `B2` | `B2_Greedy` | 1-step immediate score maximiser |
| `B3` | `B3_Reflex_BFS` | Reflex rule + BFS distances |
| `B4` | `B4_BehaviorTree` | Priority behaviour tree (evade → chase scared → forage) |
| `B5` | `B5_Laya_DirectRouter` | Optional external semantic router baseline |
| `E1` | `E1_Expectimax_D2_NoFSM` | Fixed-depth `d = 2`, no FSM, no clock |
| `E2` | `E2_FSM_Expectimax_D2` | Fixed-depth `d = 2` + 4-state mode FSM |
| `E3` | `E3_FSM_Adaptive_Expectimax` | Real-time adaptive iterative deepening `d = 1..5` |
| `E4` | `E4_FSM_FastBounded_Expectimax` | O(1) slice leaf evaluation, topology-capped horizon, multi-horizon blending |
| `E5` | `E5_AsyncTopology_MultiCore_Edge` | Original lock-free multi-core pipeline (frozen baseline) |
| **`E6`** | `E6_SyncTopology_Bounded_Expectimax` | **Proposed:** Numba value-aware topology-bounded Expectimax |
| **`E7`** | `E7_AsyncPondering_Expectimax` | **Proposed:** lock-free SHM pondering + hash-gated TT + Core-0 micro-search |
| `L1` | `L1_Laya_ModeRouter_ExpectimaxD2` | Optional hybrid semantic router + depth-2 Expectimax |

---

## 3. Repository layout

```text
pacman-mode-expectimax/
├── engine/                     # P1: CS188-faithful flat world model
│   ├── layout_compiler.py      #   cell indices, neighbours, BFS LUT, 2-core pocket peeling
│   ├── forward_model.py        #   @njit step_pacman / step_ghost (doubled coordinates)
│   └── zobrist.py              #   state + post-decision hashing
├── evaluator/                  # P2/P8
│   ├── maze_distance.py        #   4D BFS all-pairs distance cache (legacy agents)
│   ├── manual_evaluator.py     #   legacy potential-based evaluator (E1–E4)
│   ├── unified_eval.py         #   single weighted evaluator E(s; w)
│   ├── food_field.py           #   multi-source BFS, 3 nearest labelled foods
│   └── tuned_weights.py        #   P8 loader/validator + FSM target derivation
├── fsm/
│   ├── mode_fsm.py             #   frozen 4-state FSM (E2–E5)
│   └── mode_fsm_v2.py          #   hysteresis + dwell time + smooth weights
├── agents/
│   ├── baselines.py            #   B1–B4
│   ├── fsm_expectimax.py       #   E1, E2
│   ├── adaptive_expectimax.py  #   E3, E4
│   ├── async_topology_expectimax.py   # E5
│   ├── sync_topology_expectimax.py    # E6
│   ├── async_pondering_expectimax.py  # E7
│   ├── oscillation_guard.py    #   tabu / commitment / cycle escape
│   └── laya_agent.py           #   optional B5, L1
├── edge/
│   ├── shm_snapshot.py         #   frozen snapshot (E5)
│   ├── shm_v2.py               #   snapshot v2 (directions, respawn, p_dir, hash)
│   ├── tt_shm.py               #   lock-free TT with XOR checksum + value-to-go
│   ├── worker_v2.py            #   Lazy-SMP pondering workers
│   ├── pacer.py                #   fixed-period real-time tick pacer
│   ├── flat_builder.py         #   background flat-state builder
│   ├── strategic_worker.py     #   E5 worker
│   └── cpu_affinity.py         #   core pinning (Linux sched_setaffinity / psutil)
├── inference/ghost_belief.py   # P7: Bayesian Random-vs-Directional posterior
├── experiments/
│   ├── runner.py               #   unified CLI benchmark + telemetry
│   ├── telemetry.py            #   per-episode CSV logger, provenance, RPi telemetry
│   ├── stat_analysis.py        #   Wilson CI, paired tests, full IEEE tables
│   ├── compact_tables.py       #   2-table manuscript summary (E1/E4/E6/E7)
│   ├── ledger.py               #   results/LEDGER.md appender
│   ├── regression_check.py     #   exit-code threshold check (CI / git bisect)
│   ├── tune_cmaes.py           #   P8 CMA-ES tuner with seed-leakage guard
│   ├── p8_noise_study.py       #   paired tuned-vs-identity noise floor
│   └── p9_plan.py              #   final matrix generator + readiness check
├── config/
│   ├── README.md               #   parameter documentation
│   └── tuned_weights.json      #   evaluator/FSM weight record (identity by default)
├── config.py                   # legacy reward matrix + coarse budgets
├── berkeley_engine/            # unmodified UC Berkeley CS188 engine + layouts
├── tests/                      # 138 unit tests
└── results/                    # raw CSVs, summaries, ledger, LaTeX tables
```

---

## 4. Installation & environment setup

### 4.1 With pip (recommended)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

python -m pip install -U pip
python -m pip install -r requirements.txt
```

Required packages: `numpy>=1.26`, `numba>=0.60`, `scipy>=1.11`, `pytest>=8.0`,
`psutil>=5.9` (optional CPU pinning). Optional extras: `cma>=3.3` (reference
CMA-ES backend — a pure-NumPy fallback ships in the tuner), `laya` (only for the
B5/L1 baselines), `tkinter` (only for `--gui`).

### 4.2 With Conda

```bash
conda env create -f environment.yml
conda activate condaEnv
```

If you prefer an existing environment:

```bash
conda create -n condaEnv python=3.12 numpy numba scipy pytest psutil -c conda-forge
conda activate condaEnv
```

### 4.3 Verify the installation

```bash
python -m pytest tests -q
```

Expected: **138 passed** (typically 3–8 min on a 4-core laptop; the first run also
compiles the Numba kernels, so JIT cache state dominates the wall time).

The suite covers the differential forward-model test (0 mismatches), horizon
bounds, the lock-free TT under concurrent writers, FSM hysteresis, oscillation
guard, pacer arithmetic and node-budget determinism, ghost-belief posteriors,
the tuning/seed-leakage guards, and the P9 table/ablation readiness checks.

### 4.4 Notes for Raspberry Pi 5 (target hardware)

* Use the 64-bit Raspberry Pi OS image and install the same `requirements.txt`;
  Numba ships aarch64 wheels.
* Set the governor to `performance`, keep active cooling, and record
  `vcgencmd measure_temp` / `get_throttled` (`experiments/telemetry.py` does this
  automatically when present).
* Run one benchmark process at a time: wall-clock latencies are sensitive to
  co-running load (a stray `viewer.py` once inflated every `dt` measurement).
* Pin workers with `edge/cpu_affinity.py` (stdlib `sched_setaffinity` on Linux);
  `isolcpus=1,2,3` is optional.

---

## 5. Configuration & parameters

All persistent configuration lives in `config/`; runtime constants live next to
the kernel that owns them (no duplicated copies). Full details:
[`config/README.md`](config/README.md).

### 5.1 `config/`

| File | Purpose |
|---|---|
| `config/tuned_weights.json` | The 10-element evaluator weight vector (`w_f, w_n, w_c, w_cap, ghost_k, ghost_tau, w_s, w_t, w_v, cap_radius`) plus provenance (`phase`, `train_seeds`, `objective`, `timestamp`). Loaded by E6/E7 through `evaluator/tuned_weights.py`; `vector` takes precedence over the named `weights`. The shipped record is an **identity** record (`weights == DEFAULT_WEIGHTS`), so default behaviour is unchanged until a tuned vector is genuinely promoted. |
| `config/README.md` | Schema, validation rules, per-weight meaning, and the seed policy (`train 0..199`, `test ≥ 1000`). |

`--weights-path PATH` overrides the file; `--ablate no_tuning` disables tuning
entirely (bit-identical to pre-P8 defaults, enforced by a unit test).

### 5.2 Key runtime parameters

| Parameter | Default | Where | Effect |
|---|---:|---|---|
| `HORIZON_EPSILON` | `1.0` | `agents/sync_topology_expectimax.py` | Maximum accepted drift of the smooth ghost potential when a far ghost is frozen. With `K=1297, τ=0.85` this means a ghost is frozen only at `d ≥ 2r+7`. `1.0` is ≈ 0.08 % of `K` and far below one pellet (10 points). |
| `D_MAX` | `16` | same | Iterative-deepening ceiling; the deadline/node budget normally binds first. |
| `deadline_s` (E6) | `22 ms` | same | Wall-clock budget per move in `time` mode (inside the 40 ms tick, leaving headroom). |
| `max_nodes_per_move` | `8 500` | same | Hard node cap. Becomes the *only* limiter in `nodes` mode; also the budget handed to E7 workers. |
| `tick_ms` (`--tick-ms`) | `40` (25 Hz) or `0` (off) | `edge/pacer.py` | Tick period `T`; equal to the 40 ms decision budget. `0` disables pacing (used for ablations and for clock-free agents). |
| `decision_deadline_ms` (`--decision-deadline-ms`) | `10.0` | `edge/pacer.py` | Core-0 latency target `T_d`; exceeding it counts a *decision miss* (distinct from a tick overrun). |
| `spin_tail_ms` | `0.5` | `edge/pacer.py` | Busy-wait tail for sub-millisecond tick boundaries. |
| E7 Core-0 fallback | depth `5` / `3 500` nodes / `7.0 ms` | `agents/async_pondering_expectimax.py` | Bounded micro-search when the TT misses or is shallower than `PONDER_DEPTH`; node cap honoured in both budget modes. |
| `PONDER_DEPTH` / `PONDER_DEPTH_MAX` | `3` / `8` | `edge/worker_v2.py` | Breadth-first seeding depth over ghost successors / worker deepening ceiling. |
| TT geometry | `2^18` × 16 B = 4 MB | `edge/tt_shm.py` | Lock-free table, XOR checksum, depth-then-age replacement. |
| FSM `beta` / `min_dwell` | `0.30` / `3` | `fsm/mode_fsm_v2.py` | EMA smoothing and dwell lock; hysteresis band enter FLEE `d ≤ 3`, leave `> 5`. |
| Ghost belief | `bestProb = 0.8`, forgetting `0.98`, clamp `[0.02, 0.98]` | `inference/ghost_belief.py` | Bayesian Random-vs-Directional posterior feeding the chance node. |

### 5.3 Budget modes

* `--budget-mode time` — wall-clock deadline; realistic edge behaviour, but
  **non-deterministic** (re-runs change trajectories). Use it for latency claims.
* `--budget-mode nodes` — node caps only, no wall-clock reads in the decision path;
  two runs with the same seed produce **identical traces**
  (`tests/test_budget_mode.py`). Use it for algorithmic ablations, CI and bug
  bisection. E5 is refused in this mode (its Core 0 still waits on workers through
  a wall-clock window); E6 and E7 accept it.

---

## 6. Usage guide

All commands assume the repository root as working directory and an activated
environment with the dependencies installed.

### 6.1 Discover agents and layouts

```bash
python -m experiments.runner --list-agents
```

Layouts: `smallClassic`, `mediumClassic`, `originalClassic`, `capsuleClassic`,
`trickyClassic`, `trappedClassic`, `minimaxClassic`, `contestClassic`.

### 6.2 Main benchmark (real-time protocol)

```bash
python -m experiments.runner \
    --agents E6 E7 \
    --layouts smallClassic mediumClassic originalClassic \
    --episodes 100 --base-seed 1000 \
    --ghost random --tick-ms 40 --budget-mode time
```

Add baselines for a full comparison:

```bash
python -m experiments.runner \
    --agents B1 B2 B3 B4 E1 E4 E6 E7 \
    --layouts smallClassic mediumClassic originalClassic \
    --episodes 100 --base-seed 1000 --tick-ms 40 --budget-mode time
```

Outputs: per-episode CSV in `results/raw/`, aggregate CSV in `results/summary/`,
live telemetry on stdout (win %, reward, revisit ratio, depth, node usage, tick
overruns, decision latency). Other useful flags: `--max-steps 3000` (stall cap),
`--gui` (Pac-Man window), `--trace-out path.json` (action/depth per step).

### 6.3 Deterministic runs (`--budget-mode nodes`)

```bash
python -m experiments.runner \
    --agents E6 --layouts originalClassic --episodes 5 \
    --base-seed 1000 --ghost random \
    --budget-mode nodes --tick-ms 0 \
    --trace-out results/logs/trace_e6_nodes.json
```

Two invocations with the same arguments must produce byte-identical traces — this
is the regression invariant used for algorithmic comparisons. Pacing is
automatically disabled in this mode.

### 6.4 Ablation studies

The runner rejects an ablation flag that none of the selected agents implement,
so a table row can never silently equal the baseline.

```bash
# Value-aware interaction-horizon pruning (E6/E7)
python -m experiments.runner --agents E6 --layouts mediumClassic originalClassic \
    --episodes 100 --base-seed 1000 --tick-ms 0 --ablate no_horizon

# E7 only: transposition-table probe, and worker pondering
python -m experiments.runner --agents E7 --layouts mediumClassic originalClassic \
    --episodes 100 --base-seed 1000 --tick-ms 0 --ablate no_tt
python -m experiments.runner --agents E7 --layouts mediumClassic originalClassic \
    --episodes 100 --base-seed 1000 --tick-ms 0 --ablate no_pondering

# Online Bayesian ghost-type inference (E6/E7)
python -m experiments.runner --agents E6 E7 --layouts mediumClassic \
    --episodes 100 --base-seed 1000 --ghost directional --tick-ms 0 --ablate no_inference

# Weight tuning (falls back to frozen defaults)
python -m experiments.runner --agents E6 --layouts smallClassic --episodes 100 \
    --ablate no_tuning

# P3-era policy ablations (E5/E6/E7): hysteresis, oscillation guard, pocket filter
python -m experiments.runner --agents E6 --layouts originalClassic --episodes 100 \
    --ablate no_hysteresis
python -m experiments.runner --agents E6 --layouts originalClassic --episodes 100 \
    --ablate no_guard
python -m experiments.runner --agents E6 --layouts originalClassic --episodes 100 \
    --ablate no_pocket
```

Ablated arms are written with an `_ablate_<flag>` suffix so they never overwrite
the full-model CSV.

### 6.5 Generalisation to `DirectionalGhost`

```bash
python -m experiments.runner \
    --agents E4 E6 E7 --layouts mediumClassic originalClassic \
    --episodes 100 --base-seed 1000 --ghost directional --tick-ms 0
```

`--ghost directional` maps to `ghostAgents.DirectionalGhost`; the same seeds allow
paired tests against E4.

### 6.6 Weight tuning (CMA-ES)

```bash
# Training seeds only (0..199). Seeds >= 1000 raise SeedLeakageError.
python experiments/tune_cmaes.py \
    --layout originalClassic --ghosts random \
    --train-seeds 0:19 --max-evals 40 \
    --budget-mode nodes \
    --out config/tuned_weights.json \
    --checkpoint-dir results/logs
```

* Default objective: `winrate − 0.25·(dt_mean_ms/40) − 0.50·revisit_ratio`.
* `--layout`, `--ghosts`, `--max-evals`, `--sigma0`, `--popsize`, `--seed`
  (optimiser RNG only), `--quiet` are available; `--checkpoint-dir` writes a
  best-so-far JSON each generation.
* A pure-NumPy CMA-ES fallback is used when the `cma` package is missing.
* **Cost warning:** roughly 7 s per candidate·seed on `smallClassic`, ~12 s on
  `mediumClassic`, ~60 s on `originalClassic`. A 20-seed × 40-evaluation run on
  `originalClassic` is ~13 hours.
* The shipped record is identity. Win rate saturates at 1.00 on easy layouts, which
  makes the objective degenerate there — the P8 result was null and was **not**
  promoted (see `config/README.md`).

Paired noise-floor study (tuned vs identity, repeated episodes):

```bash
python experiments/p8_noise_study.py \
    --weights-path results/logs/p8_tuned_originalClassic.json \
    --layout originalClassic --ghosts random --repeats 10 \
    --out results/logs/p8_noise_study.json
```

### 6.7 LaTeX tables for the paper

```bash
# Compact 2-table manuscript summary (E1/E4/E6/E7): Table I + Table II
python -m experiments.compact_tables --out results/ieee_compact_tables.tex

# Full 13-agent tables + ablation tables (RandomGhost)
python -m experiments.stat_analysis

# Same generator for the DirectionalGhost sweep (separate, ghost-suffixed labels)
python -m experiments.stat_analysis --ghost directional

# Reproducibility helper: full P9 command matrix + readiness check
python -m experiments.p9_plan --episodes 500 --check
```

`experiments/compact_tables.py` recomputes every cell from `results/raw/*.csv`
through `experiments/stat_analysis`, never transcribes numbers, skips (and reports)
missing arms instead of fabricating them, and emits row-arity-checked tables.

### 6.8 Ledger, regression gates and CI helpers

```bash
# Append current results/summary/*.csv to results/LEDGER.md
python -m experiments.ledger --append --phase p9 --tag v10-paper-final

# Exit code 0/1 against thresholds (usable with `git bisect run`)
python -m experiments.regression_check \
    --agent E6 --layout smallClassic --episodes 60 --min-win 0.60 --max-revisit 0.15
```

---

## 7. Held-out benchmark results (P9)

**Protocol.** Held-out seeds **1000–1099** (`N = 100` per cell), RandomGhost unless
stated, `--budget-mode time`, main arms at `--tick-ms 40` (25 Hz). Ablation and
directional arms ran at `--tick-ms 0`. All 12 driver arms finished with `rc = 0` in
one sequential ~9.5 h sweep. Source of truth: `results/LEDGER.md` § *P9 Final
Benchmark* and `results/ieee_compact_tables.tex` (numbers below are copied
verbatim; the tables are regenerated from the per-episode CSVs).

### 7.1 Main comparison (RandomGhost)

| Layout | Agent | Reward ± SE | Win % [95 % CI] | ΔWin (pp) | McNemar *p* | Revisit % | Mean DT (ms) | P95 DT (ms) | Viol. % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smallClassic` | E1: Expectimax (d=2, no FSM) | 1392.5 ± 33.5 | 94.0 % [87.5, 97.2] | −3.0 | 0.450 | 13.47 | **4.79** | 15.13 | 0.10 % |
| `smallClassic` | E4: Fast Topology-Bounded | 1493.2 ± 34.9 | **97.0 % [91.5, 99.0]** | Ref. | — | 10.24 | 15.38 | 19.70 | 0.43 % |
| `smallClassic` | **E6: Sync Topology-Bounded (ours)** | **1570.8 ± 29.9** | 95.0 % [88.8, 97.8] | −2.0 | 0.724 | 5.71 | 17.44 | 23.71 | 0.12 % |
| `smallClassic` | **E7: Async Pondering + TT (ours)** | 1564.4 ± 32.8 | 93.0 % [86.3, 96.6] | −4.0 | 0.343 | **5.63** | 6.16 | 10.37 | 0.08 % |
| `mediumClassic` | E1: Expectimax (d=2, no FSM) | 1718.0 ± 37.2 | 95.0 % [88.8, 97.8] | −2.0 | 0.724 | 25.09 | **4.74** | 16.14 | 0.09 % |
| `mediumClassic` | E4: Fast Topology-Bounded | 1920.2 ± 29.8 | 97.0 % [91.5, 99.0] | Ref. | — | 9.27 | 18.99 | 32.37 | 0.71 % |
| `mediumClassic` | **E6: Sync Topology-Bounded (ours)** | **1972.3 ± 19.7** | **98.0 % [93.0, 99.4]** | +1.0 | 1.000 | **2.67** | 17.95 | 23.54 | 0.05 % |
| `mediumClassic` | **E7: Async Pondering + TT (ours)** | 1935.2 ± 28.1 | 96.0 % [90.2, 98.4] | −1.0 | 1.000 | 2.87 | 5.22 | 10.06 | 0.02 % |
| `originalClassic` | E1: Expectimax (d=2, no FSM) | 1672.4 ± 104.7 | 47.0 % [37.5, 56.7] | −28.0 | <0.001*** | 59.60 | 25.77 | 84.32 | 15.74 % |
| `originalClassic` | E4: Fast Topology-Bounded | 2683.2 ± 89.1 | 75.0 % [65.7, 82.5] | Ref. | — | 45.16 | 19.85 | 23.11 | 0.36 % |
| `originalClassic` | **E6: Sync Topology-Bounded (ours)** | **3470.2 ± 50.4** | **94.0 % [87.5, 97.2]** | +19.0 | <0.001*** | **1.81** | 15.18 | 20.30 | 0.17 % |
| `originalClassic` | **E7: Async Pondering + TT (ours)** | 3226.6 ± 64.6 | 88.0 % [80.2, 93.0] | +13.0 | 0.031* | 2.05 | **5.14** | 9.47 | 0.15 % |

Significance markers: `* p < 0.05`, `** p < 0.01`, `*** p < 0.001`. ΔWin and *p*
are seed-aligned paired comparisons against E4. Bold = best value in the layout.

**Seed-aligned paired tests against E4 (from the ledger):**

| Layout | Arm | ΔReward | Wilcoxon *p* | McNemar *p* | Cohen's *d* | Discordant (arm / E4) |
|---|---|---:|---:|---:|---:|---:|
| `smallClassic` | E6 | **+77.6** | **0.0202** | 0.7237 | +0.16 | 3 / 5 |
| `mediumClassic` | E6 | +52.1 | 0.7452 | 1.0000 | +0.15 | 3 / 2 |
| `originalClassic` | E6 | **+787.0** | **< 0.0001** | **0.0008** | **+0.77** | 24 / 5 |
| `originalClassic` | E7 | **+543.3** | **< 0.0001** | **0.0311** | +0.50 | 22 / 9 |

**Key findings.**

1. E6 leads mean reward at every layout and wins on `mediumClassic` (98.0 %) and
   `originalClassic` (94.0 %). The `originalClassic` gap against E4 is +19 pp with
   McNemar *p* = 0.0008 — the layout where a bounded deeper search has room to pay
   off.
2. On the two compact layouts win rate saturates, so E6's edge shows up as reward
   (+77.6 with Wilcoxon *p* = 0.020 on `smallClassic`; +52.1 n.s. on
   `mediumClassic`) rather than as win percentage.
3. E7 does **not** beat E6 under RandomGhost (96.0 vs 98.0; 88.0 vs 94.0,
   McNemar *p* = 0.149) and loses reward on `originalClassic` (−243.6, Wilcoxon
   *p* = 0.0007). What it unambiguously buys is latency: 5.14–6.16 ms mean versus
   15.2–18.0 ms for E6 and 15.4–19.9 ms for E4.
4. Revisit ratio collapses to 1.8–5.7 % for E6/E7 (E5 1.8–5.1 %, E4 9.3–45.2 %,
   E1 13.5–59.6 %): the unified evaluator plus pocket filter remove the oscillation
   that dominates E1/E4 on `originalClassic`.
5. Deadline compliance: E1 and E2 have no internal deadline and miss the 40 ms
   budget on 15.74 % / 18.29 % of `originalClassic` moves (E2 P95 81.6 ms), while
   E3/E4/E5/E6/E7 stay at 0.03–0.36 %.

*Context baselines (same protocol):* B1 Random 0.0 / 0.0 / 0.0 %;
B2 Greedy 8.0 / 9.0 / 0.0 %; B3 Reflex-BFS 90.0 / 92.0 / 41.0 %;
B4 Behaviour Tree 75.0 / 91.0 / 82.0 % (small / medium / original).

### 7.2 Component ablation

Removing one mechanism from its full model; Δ columns are *ablated − full*, so a
negative ΔWin means the mechanism helps. `N = 100`, tick off, paired by seed.

| Layout | Full model | Removed | Win % [95 % CI] | ΔWin (pp) | McNemar *p* | ΔReward | ΔDT (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| `mediumClassic` | E6 | − horizon pruning | 99.0 % [94.6, 99.8] | +1.0 | 1.000 | +2.4 | −6.39 |
| `mediumClassic` | E7 | − TT probe | 97.0 % [91.5, 99.0] | +1.0 | 1.000 | +12.9 | −1.94 |
| `mediumClassic` | E7 | − pondering | 97.0 % [91.5, 99.0] | +1.0 | 1.000 | +12.9 | −2.55 |
| `originalClassic` | E6 | − horizon pruning | 92.0 % [85.0, 95.9] | **−2.0** | 0.789 | **−252.8** | −2.19 |
| `originalClassic` | E7 | − TT probe | 88.0 % [80.2, 93.0] | +0.0 | 0.480 | +41.4 | −2.07 |
| `originalClassic` | E7 | − pondering | 89.0 % [81.4, 93.7] | +1.0 | 1.000 | +1.7 | −3.08 |

**Honest reading.** No single mechanism's removal is statistically detectable at
`N = 100`. Removing value-aware horizon pruning costs the most (−2.0 pp, −252.8
reward on `originalClassic`, *p* = 0.79); removing the TT probe or pondering stays
within ±1 pp and sometimes *improves* reward, because both switch work off
(ΔDT −1.9 to −3.1 ms). That matches P6c: Core 0's own micro-search carries the
decision, so the worker/TT pipeline is a **latency-budget instrument**, not a
strength mechanism. It also shows the value-aware horizon is not a crutch — unlike
the earlier unconditional pruning, which needed `no_horizon` to reach 96 % on
`smallClassic`.

### 7.3 Generalisation to `DirectionalGhost`

`N = 100`, tick off; no directional arm was run for E1.

| Layout | Agent | Reward ± SE | Win % [95 % CI] | McNemar vs E4 | Revisit % | DT mean / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `mediumClassic` | E4: Fast Topology-Bounded | 1231.7 ± 68.2 | 46.0 % [36.6, 55.7] | Ref. | 6.89 | 17.78 / 20.10 |
| `mediumClassic` | **E6: Sync Topology-Bounded (ours)** | **1299.7 ± 64.2** | **50.0 % [40.4, 59.6]** | 0.658 | 3.40 | 10.18 / 19.01 |
| `mediumClassic` | **E7: Async Pondering + TT (ours)** | 1267.8 ± 63.8 | 46.0 % [36.6, 55.7] | 0.890 | 3.37 | **3.08 / 6.86** |
| `originalClassic` | E4: Fast Topology-Bounded | 1703.1 ± 80.6 | 0.0 % [0.0, 3.7] | Ref. | 16.73 | 19.61 / 22.97 |
| `originalClassic` | **E6: Sync Topology-Bounded (ours)** | **2035.3 ± 82.0** | 11.0 % [6.3, 18.6] | 0.003** | 2.67 | 8.98 / 17.19 |
| `originalClassic` | **E7: Async Pondering + TT (ours)** | 2027.2 ± 82.4 | **12.0 % [7.0, 19.8]** | 0.001** | 2.42 | **2.74 / 5.96** |

At `mediumClassic` the three agents are statistically indistinguishable (E6 50.0 %,
E4 46.0 %, E7 46.0 %; all *p* ≥ 0.57). At `originalClassic` with four directional
ghosts, **E4 never wins a single episode** while E6 wins 11 % and E7 12 %
(E6 vs E4 McNemar *p* = 0.0026, 11 vs 0 discordant; E7 vs E4 *p* = 0.0015, 12 vs 0),
and the proposed agents' revisit rate is 2.4–3.4 % versus 16.7 %. Absolute win
rates are low for every agent on that layout — it is near the frontier of these
search budgets — but the relative separation is significant and in the direction
predicted by the online ghost-type inference.

### 7.4 Limitations of these numbers (do not over-read)

1. **Not a Raspberry Pi 5.** Every latency figure is from a 4-core Windows 11
   laptop. Pi 5 timing for the P5 tick-overrun gate, E7 `T_d`, and the P8/P9 `dt`
   claims is still outstanding.
2. **`N = 100`, not `N ≥ 500`.** The full `experiments/p9_plan.py` matrix at
   `N = 500` costs ≈ 110 h on this machine, so the reported cells are `N = 100`
   held-out with CIs of roughly ±3–9 pp.
3. **Two arms carry tick-off provenance.** E1 is clock-free (fixed depth), so its
   trajectory is provably pacing-independent; E4's source is unchanged since its
   own gate run, and the pacer only delays call start. Every other main arm ran at
   40 ms / 25 Hz.
4. **Time-budget mode is non-deterministic by design.** Re-running an arm changes
   trajectories through wall-clock jitter; paired tests are valid only within one
   dataset, which is why every compared arm shares seeds 1000–1099 from one sweep.
5. **Ablation and directional arms run at tick 0.** They answer algorithmic
   questions; tick-overrun percentages would be meaningless without the real-time
   protocol.
6. **The async architecture is a latency result, not a strength result.** Stated
   plainly in § 7.1 and § 7.2: E7 does not beat E6 on RandomGhost, and no ablation
   of TT/pondering is significant at this sample size.

---

## 8. Reproducibility & provenance

* **No git dependency.** This workspace is a direct copy; results are labelled by
  phase (`p0`–`p9`), timestamp, agent configuration and seed window. `results/LEDGER.md`
  is the authoritative experiment log; `results/logs/p9_run_manifest.json` records
  every P9 command with its return code and duration.
* **Seed discipline.** Tuning may only use seeds `0..199`; all reported numbers use
  held-out seeds `≥ 1000` (`experiments/p9_plan.py` and
  `experiments/tune_cmaes.py` both enforce this and raise rather than warn).
* **Tables are derived, never transcribed.** `experiments/stat_analysis.py` and
  `experiments/compact_tables.py` recompute every cell from `results/raw/*.csv`
  (`load_csv_record` + `compute_paired_tests` with seed-aligned pairing). A missing
  CSV drops its row and is printed; nothing is fabricated. The compact table was
  cross-checked cell-by-cell against the ledger: **96/96 cells match**.
* **Telemetry column set** (`results/raw/*.csv`): layout, ghost type, seed, win,
  stalled, reward, steps, `revisit_ratio`, `unique_ratio`, `stall_steps`,
  `steps_per_pellet`, depth, nodes, `dt_ms` (+P95/max), tick counters, decision
  latency/misses, `tt_hit_rate`, budget mode, tick ms, provenance (Python/platform,
  timestamp; Raspberry Pi temperature/throttle when available).
* **Table labels are ghost-suffixed** (`tab:main_benchmark_results[_directional]`,
  `tab:ablation_study[_directional]`, plus the compact
  `tab:compact_main_results` / `tab:ablation_generalisation`) so both sweeps can be
  `\input` into one manuscript without LaTeX silently dropping a float.
* **Verification:** `pytest tests -q` = **138 passed** post-P9.

---

## 9. Known limitations

* E7's TT hit rate, although improved by breadth-first successor seeding and the
  bounded Core-0 micro-search, remains low (1.2–3.9 %); its benefit is latency, and
  the population of results does not show a strength gain.
* P8 tuning produced a **null result** on clean CPU measurements
  (ΔJ = +0.0005, 95 % CI [−0.0016, +0.0025], *p* = 0.62). The objective saturates
  (`winrate = 1.00`) on easy layouts, so any future tuning should treat latency as a
  constraint or use harder settings (`DirectionalGhost`, more ghosts).
* Ghost-type inference converges to Random on the main benchmark by construction
  (`p_dir → 0.02`), so it is value-neutral there and only pays off against
  `DirectionalGhost`.
* All timing claims await Raspberry Pi 5 measurement; the P5 tick-overrun gate
  failed on `originalClassic` on a busy laptop and must be re-measured on target
  hardware before being claimed as final.
* `results/` also contains older 250-episode legacy files with a pre-P9 telemetry
  schema; the generators only consume `results/raw/` and shadow those, but do not
  mix datasets across comparisons.

---

## 10. References

* UC Berkeley CS188 *Introduction to Artificial Intelligence* Pac-Man projects —
  game engine, layouts, `RandomGhost`, `DirectionalGhost`.
* R. Hyatt, *Lockless hashing* — XOR-checksummed transposition table entries.
* Lazy SMP / pondering literature from computer chess (shared TT, speculative
  search during the opponent's turn).
* Expectimax and *-minimax literature for stochastic adversarial games; MCTS for
  Ms. Pac-Man as the real-time comparison point.

The precise contribution framing, proofs and phase gates that produced this code
are recorded in the project's internal improvement plan and `results/LEDGER.md`.
