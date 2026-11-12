# Topology-Bounded Asynchronous Expectimax for Real-Time Stochastic Adversarial Environments

Official research repository for benchmarking **Mode-Guided Real-Time Adaptive Expectimax (`E3`, `E4`)** and **Lock-Free Asynchronous Multi-Core Expectimax (`E5`)** in the classic Berkeley Pac-Man stochastic environment under a strict **40.0 ms (25 Hz) hard real-time decision budget**.

---

## 1. Architectural Taxonomy & Agent Catalog

All evaluated agents share an $O(1)$ precomputed 4D Breadth-First Search (BFS) all-pairs maze distance lookup table (`evaluator/maze_distance.py`) and are benchmarked under paired random seeds (`seeds 1000..1249` for $N=250$ episodes).

### A. Classical, Reactive, & External AI Baselines (`B1`–`B5`, `L1`)
* **`B1` (`B1_Random`)**: Uniform random legal action baseline (lower bound).
* **`B2` (`B2_Greedy`)**: Myopic 1-step game score maximizer.
* **`B3` (`B3_Reflex_BFS`)**: 1-step reactive agent using `ManualHeuristicEvaluator` and BFS distances.
* **`B4` (`B4_BehaviorTree`)**: Hierarchical priority Behavior Tree (*Evade Active Ghost $\rightarrow$ Chase Scared Ghost $\rightarrow$ Forage Nearest Pellet*).
* **`B5` (`B5_Laya_DirectRouter`)**: Zero-shot neural action selection via open-source `laya.Router`.
* **`L1` (`L1_Laya_ModeRouter_ExpectimaxD2`)**: Hybrid semantic-search agent combining `laya.Router` 4-mode classification (with global semantic bucket caching) and depth-2 Expectimax.

### B. Progressive Expectimax Ablation & Main Contributions (`E1`–`E5`)
* **`E1` (`E1_Expectimax_D2_NoFSM`)**: Unbounded fixed-depth ($d=2$) Expectimax without tactical FSM guidance.
* **`E2` (`E2_FSM_Expectimax_D2`)**: Fixed-depth ($d=2$) Expectimax guided by the 4-state `ModeFSM` (*EAT\_PELLETS, FLEE\_GHOST, CHASE\_GHOST, RAID\_POWER*).
* **`E3` (`E3_FSM_Adaptive_Expectimax`) [Contribution 1]**: Real-time iterative-deepening Expectimax ($d=1..5$) with guaranteed depth-1 completion and bitmasked clock polling.
* **`E4` (`E4_FSM_FastBounded_Expectimax`) [Contribution 2]**: Accelerated $O(1)$ 2D NumPy slice leaf evaluation, topology-bounded horizon capping ($d \le 3$ on compact mazes, $d \le 4$ on large mazes), and Multi-Horizon Value Blending ($0.4 V_{\text{anchor}} + 0.6 V_{\text{deep}}$).
* **`E5` (`E5_AsyncTopology_MultiCore_Edge`) [Contribution 3 — Edge Architecture]**: Lock-free multi-core pipeline utilizing `multiprocessing.shared_memory` and Seqlock synchronization:
  * **Core 0 (Tactical Process)**: Executes $O(1)$ `ModeFSM`, 1-step reflex safety checks, and staleness-aware ($\lambda^{\Delta t}$) strategic Q-value fusion in $< 4\text{ ms}$.
  * **Cores 1–3 (Strategic Processes)**: Persistent background workers computing horizon-specialized ($d=2, 3, 4$) Expectimax trees on zero-copy NumPy state snapshots.

---

## 2. Repository Structure

```text
pacman-mode-expectimax/
├── agents/
│   ├── baselines.py                 # B1 (Random), B2 (Greedy), B3 (Reflex), B4 (Behavior Tree)
│   ├── fsm_expectimax.py            # E1 (No-FSM D2) & E2 (FSM-Guided D2)
│   ├── adaptive_expectimax.py       # E3 (Adaptive ID) & E4 (Fast Topology-Bounded Blended)
│   ├── async_topology_expectimax.py # E5 (Lock-Free Multi-Core SharedMemory Edge Agent)
│   └── laya_agent.py                # B5 & L1 (Open-Source Laya Semantic Router Agents)
├── edge/
│   ├── cpu_affinity.py              # OS-level CPU core pinning (Linux sched_setaffinity / psutil)
│   ├── shm_snapshot.py              # Zero-pickle SharedMemory Seqlock state & guidance buffers
│   └── strategic_worker.py          # FastMatrixExpectimaxEngine for background Cores 1-3
├── evaluator/
│   ├── maze_distance.py             # O(1) 4D NumPy BFS shortest-path distance cache
│   └── manual_evaluator.py          # Proven potential-based heuristic leaf evaluator
├── fsm/
│   └── mode_fsm.py                  # 4-State Tactical Finite State Machine & root soft guidance
├── experiments/
│   ├── runner.py                    # Unified CLI benchmark runner with live telemetry
│   ├── telemetry.py                 # Episode-level CSV logger
│   └── stat_analysis.py             # Paired statistical tests & IEEE LaTeX table exporter
├── berkeley_engine/                 # Classic UC Berkeley Pac-Man environment & layouts
├── results/                         # Generated CSV logs and LaTeX tables
├── config.py                        # Global real-time budget & experiment constants
└── requirements.txt