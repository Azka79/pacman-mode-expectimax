# Dual-Rate Real-Time Adversarial Search with On-Device and Cloud AI Decision Models on Raspberry Pi 5

Official code repository for the paper:

> **Evaluating On-Device and Cloud AI Decision Models for Dual-Rate Real-Time Adversarial Search on Raspberry Pi 5**  
> Nadiya Azka, Department of Electrical Engineering, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.

---

## Overview

Deploying artificial intelligence (AI) decision models inside embedded control loops introduces a severe timescale mismatch: local actuation demands millisecond deadlines (25 Hz / 40 ms per tick), whereas on-device CPU and cloud-hosted AI inference span hundreds to thousands of milliseconds.

This repository implements a **decoupled dual-rate architecture** benchmarked natively on a **Raspberry Pi 5** across 1,500 paired UC Berkeley CS188 Pac-Man episodes against mixed stochastic (`RandomGhost`) and pursuit-oriented (`DirectionalGhost`) opponents.

### Key Highlights
* **Hard Real-Time Isolation:** Every evaluated configuration achieves **0.00% deadline violations** ($> 40\text{ ms}$) across all 1,500 episodes with mean local decision times of **6.91--7.71 ms** ($\text{P95} \le 10.32\text{ ms}$), completely isolating actuation from router latencies of **558--2,760 ms**.
* **Fast Synchronous Core (`TB-EM`):** Numba-compiled Topology-Bounded Expectimax running under a strict **10 ms** / **4,500-node** budget with 2-core dead-end pocket filtering, value-aware horizon pruning, and online Bayesian opponent inference (**87.0--96.0%** belief accuracy).
* **Non-Blocking Asynchronous AI Routing:** Single-worker background thread (`ThreadPoolExecutor`, `max_workers=1`) querying pluggable structured decision routers (`TB-LAYA`, `TB-JEV`, `TB-GD1`) on tactical events, bridged to the fast loop via exponential moving averaging ($\beta = 0.30$), a stale-episode guard, and an emergency evasion override ($d_{\text{act,min}} \le 1.5$).
* **Failure Diagnostics & Policy Coupling:** Cloud win-rate drops on crowded four-ghost `originalClassic` stem primarily from **defensive stalling** (32--33% stalled episodes) rather than higher capture rates. Replacing discrete mode selection (`choice`) with probability-weighted blending (`probs`) significantly lowers trajectory oscillation for slow offline `TB-LAYA` (revisit ratio **7.93% to 6.42%**, $p_{\text{Holm}} = 0.0003$) and lifts its nominal win rate to **47.0%**, within one point of synchronous `TB-FSM` (**48.0%**) at **$0** API cost.

---

## Architecture

```text
+-----------------------------------------------------------------------+
| Fast Synchronous Loop (25 Hz / 40 ms tick, <10 ms local decision)     |
|                                                                       |
|  Game State s_t --> Online Bayesian Ghost Belief Tracker (p_dir)      |
|        |                                      |                       |
|        v                                      v                       |
|  EMA Weight Smoother (beta=0.30)  --->  TB-EM Search Core (Numba)     |
|  & Emergency Guard (d <= 1.5)           (<=10 ms, 4,500 nodes) ---> a*|
+-------------------^-----------------------------------+---------------+
                    | w_target (lock-protected, async)  | (s_t, p_dir)
+-------------------+-----------------------------------v---------------+
| Slow Asynchronous Loop (Non-Blocking Worker, 558-2,760 ms)            |
|                                                                       |
|  Async Decision Router  <--- text state ---  Event / Periodic Trigger |
|  (TB-LAYA / TB-JEV / TB-GD1)                 (cooldown 8, period 25)  |
+-----------------------------------------------------------------------+
```

### Evaluated Tactical Routers
All routers share the identical `TB-EM` search core, leaf evaluator $\Phi(s; \mathbf{w})$, and tactical mode weight table ($\mathcal{M} = \{\textsc{collect}, \textsc{evade}, \textsc{capsule}, \textsc{hunt}\}$):

| Router | Paradigm | Backend / Model | Execution | API Cost |
| :--- | :--- | :--- | :--- | :--- |
| **`TB-FSM`** | Zero-latency reference | Hysteresis FSM ($<0.1\text{ ms}$, 3-tick dwell) | Synchronous (every tick) | \$0.00 |
| **`TB-LAYA`** | On-device AI (offline) | Local `laya` decision model (2 CPU threads) | Asynchronous background | \$0.00 |
| **`TB-JEV`** | Cloud AI (structured API) | `typesafe/jev-1.14` via OpenRouter Decisions API | Asynchronous (8.0 s timeout) | Usage-based |
| **`TB-GD1`** | Cloud AI (structured API) | `google/gemini-decision-1` via OpenRouter Decisions API | Asynchronous (8.0 s timeout) | Usage-based |

### Policy Coupling Modes
* **Discrete (`choice`):** Sets $\mathbf{w}_{\text{target}} = \mathbf{w}^*(m^*)$ for the top selected mode.
* **Probability-Weighted Blending (`probs`):** Computes $\mathbf{w}_{\text{target}} = \sum_{m \in \mathcal{M}} \tilde{p}_m \mathbf{w}^*(m)$ after renormalizing positive probabilities whenever $\sum p_m > 10^{-9}$, falling back safely to the discrete mode vector otherwise.

---

## Benchmark Results on Raspberry Pi 5

Evaluated natively on a **Raspberry Pi 5 Model B Rev. 1.0** (quad-core ARMv8 `aarch64`, 7.9 GiB RAM, Debian GNU/Linux kernel `6.18.50+rpt-rpi-2712`, Python 3.13.5, NumPy 2.5.4, Numba 0.68.1) over $N = 100$ paired held-out seeds (`1000--1099`) per configuration under paced 25 Hz execution. Cloud requests traversed a local Wi-Fi link.

### 1. Cross-Layout Benchmark (`choice` Mode, 0.00% Deadline Violations)

| Layout | Router | Win (%) | Reward (Mean $\pm$ SD) | Revisit (%) | Local DT Mean / P95 (ms) | Calls/Ep | Router Lat. (ms) | Cost (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `smallClassic` | `TB-FSM` (Ref.) | 85.0 | $1420.9 \pm 477.1$ | 15.13 | 7.23 / 9.17 | 117.6 | 0 | 0.0000 |
| (2 ghosts) | `TB-LAYA` | 75.0 | $1290.6 \pm 565.1$ | 16.47 | 7.09 / 8.78 | 1.3 | 2745 | 0.0000 |
| | `TB-JEV` | 74.0 | $1248.9 \pm 542.2$ | 19.17 | 7.45 / 9.27 | 6.3 | 580 | 0.0126 |
| | `TB-GD1` | 80.0 | $1348.3 \pm 538.7$ | 16.35 | 7.25 / 9.17 | 5.0 | 671 | 0.0120 |
| `mediumClassic` | `TB-FSM` (Ref.) | 83.0 | $1724.1 \pm 483.7$ | 8.15 | 7.11 / 9.67 | 175.9 | 0 | 0.0000 |
| (2 ghosts) | `TB-LAYA` | 79.0 | $1643.9 \pm 504.9$ | 8.69 | 7.29 / 8.83 | 2.1 | 2691 | 0.0000 |
| | `TB-JEV` | 83.0 | $1609.0 \pm 483.9$ | 10.77 | 7.71 / 10.32 | 9.0 | 560 | 0.0181 |
| | `TB-GD1` | 79.0 | $1677.6 \pm 499.1$ | 8.65 | 7.41 / 10.01 | 7.4 | 707 | 0.0178 |
| `originalClassic` | `TB-FSM` (Ref.) | 48.0 | $2708.0 \pm 840.1$ | 6.16 | 7.01 / 9.34 | 400.9 | 0 | 0.0000 |
| (4 ghosts) | `TB-LAYA` | 42.0 | $2624.3 \pm 829.2$ | 7.93 | 7.04 / 8.90 | 5.5 | 2760 | 0.0000 |
| | `TB-JEV` | 24.0 | $2603.5 \pm 794.1$ | 7.46 | 7.67 / 10.00 | 18.5 | 571 | 0.0374 |
| | `TB-GD1` | 35.0 | $2672.1 \pm 848.5$ | 6.54 | 7.43 / 9.81 | 16.8 | 684 | 0.0408 |

### 2. Failure Diagnostics & Policy-Coupling Ablation (`originalClassic`, $N = 100$)

| Router (Coupling) | Win (%) | Lose (%) | Stalled (%) | Revisit (%) | Local DT (ms) | Belief Acc. (%) | Col. / Eva. (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TB-FSM` (Ref.) | 48.0 | 50.0 | 2.0 | 6.16 | 7.01 | 89.0 | 84.6 / 7.0 |
| `TB-LAYA` (`choice`) | 42.0 | 54.0 | 4.0 | 7.93 | 7.04 | 89.5 | 20.6 / 68.9 |
| `TB-LAYA` (`probs`) | **47.0** | 51.0 | **2.0** | **6.42** ($p_{\text{Holm}} = 0.0003$) | 6.91 | 87.5 | 22.3 / 66.7 |
| `TB-JEV` (`choice`) | 24.0 | 44.0 | 32.0 | 7.46 | 7.67 | 89.5 | 3.5 / 63.4 |
| `TB-JEV` (`probs`) | 25.0 | 53.0 | 22.0 | 7.90 | 7.50 | 87.8 | 3.7 / 61.0 |
| `TB-GD1` (`choice`) | 35.0 | 32.0 | 33.0 | 6.54 | 7.43 | 87.0 | 42.9 / 41.3 |
| `TB-GD1` (`probs`) | 31.0 | 46.0 | 23.0 | 6.50 | 7.60 | 89.0 | 47.3 / 39.1 |

---

## Repository Structure

```text
pacman-mode-expectimax/
├── agents/
│   ├── sync_topology_expectimax.py   # Numba-compiled TB-EM fast search core
│   └── timed_fsm_expectimax.py       # Paced FSM + Expectimax agent
├── evaluator/
│   └── unified_eval.py               # Shared leaf evaluator Phi(s; w) (Numba)
├── inference/
│   └── ghost_belief.py               # Online Bayesian opponent belief tracker
├── routers/
│   ├── base.py                       # Prompt builder, EMA/guard, AsyncDecisionRouter
│   └── decision_routers.py           # OpenRouterBackend (JEV/GD1) & LayaBackend
├── benchmarks/
│   └── generate_paper_assets.py      # Diagnostic extraction & 600 DPI / vector IEEE figures
├── experiments/
│   ├── runner.py                     # Experiment runner
│   └── stat_analysis.py              # Paired McNemar, Wilcoxon, Holm-Bonferroni analysis
├── tests/
│   └── test_external_baselines.py    # Automated unit/baseline verification
├── environment.yml                   # Conda environment specification
└── .gitignore                        # Excludes local results/ and secrets (.env)
```

> **Note on Experimental Outputs:** To keep the repository lightweight and focused on source code, raw `.jsonl`/`.csv` logs and generated figures under `results/` are intentionally ignored via `.gitignore`.

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Azka79/pacman-mode-expectimax.git
cd pacman-mode-expectimax
```

### 2. Create the Python Environment
Using Conda:
```bash
conda env create -f environment.yml
conda activate pacman-mode-expectimax
```
Or install the core dependencies directly in a Python 3.11+ virtual environment (tested on Python 3.13.5, NumPy 2.5.4, Numba 0.68.1):
```bash
pip install numpy numba matplotlib scipy pytest
# Optional: install laya for offline on-device TB-LAYA routing
pip install laya
```

### 3. Configure API Credentials (Cloud Routers Only)
`TB-FSM` and `TB-LAYA` run fully offline. To run `TB-JEV` (`typesafe/jev-1.14`) or `TB-GD1` (`google/gemini-decision-1`) via the OpenRouter Decisions API, create a `.env` file in the repository root (already excluded by `.gitignore`) or export the environment variable:
```bash
export OPENROUTER_API_KEY="your_openrouter_api_key_here"
```

### 4. Thread Capping on Raspberry Pi 5 (Recommended for `TB-LAYA`)
To prevent CPU thread contention with the 25 Hz fast search loop during local inference, cap BLAS/OpenMP threads to two cores:
```bash
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
```

---

## Usage

### Run Tests
```bash
pytest
```

### Inspect Experiment & Analysis CLI Options
```bash
python experiments/runner.py --help
python experiments/stat_analysis.py --help
```

### Generate Diagnostics & IEEE Publication Figures
Once episode `.jsonl` logs are available in `results/paper2/`, extract the full diagnostic summary (`.csv`, `.tex`) and generate all four 600 DPI / TrueType vector PDF figures (`fig1`--`fig4`):
```bash
python benchmarks/generate_paper_assets.py \
  --in-dir results/paper2 \
  --out-dir results/paper2/figures
```

---

## Citation

If you use this codebase or reference the Raspberry Pi 5 dual-rate architecture in your research, please cite:

```bibtex
@inproceedings{azka2026dualrate,
  author    = {Azka, Nadiya},
  title     = {Evaluating On-Device and Cloud {AI} Decision Models for Dual-Rate Real-Time Adversarial Search on {Raspberry Pi 5}},
  booktitle = {Proceedings of the IEEE Conference},
  year      = {2026},
  note      = {Preprint / Camera-ready details to be updated}
}
```

---

## Acknowledgments

* **Department of Electrical Engineering, Institut Teknologi Sepuluh Nopember (ITS)** for academic support throughout this research.
* **UC Berkeley CS188 AI Research Group** for the Pac-Man AI framework upon which these adversarial benchmarks are built.