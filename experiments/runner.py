"""Unified Experiment Runner for Pac-Man Mode-Guided Adaptive Expectimax Research.

Examples:
    # Lihat daftar semua kode agen beserta deskripsinya:
    python -m experiments.runner --list-agents

    # Jalankan 250 episode HANYA untuk E7 pada originalClassic (ringan, satu per satu):
    python -m experiments.runner --agents E7 --layouts originalClassic --episodes 250

    # Jalankan komparasi utama (E2, E6, E7) pada smallClassic selama 250 episode:
    python -m experiments.runner --agents E2 E6 E7 --layouts smallClassic --episodes 250

    # Jalankan demo GUI untuk P4 (Laya) dan E7 selama 1 episode:
    python -m experiments.runner --agents P4 E7 --layouts smallClassic --episodes 1 --gui
"""

import gc
import sys
import time
import random
import argparse
import numpy as np
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
sys.path.insert(0, str(ENGINE_DIR))

import layout as berkeley_layout
import pacman as berkeley_pacman
import ghostAgents
import textDisplay
from config import TIME_BUDGET_MS, EVAL_EPISODES
from experiments.telemetry import TelemetryLogger
from evaluator.maze_distance import get_maze_distance_cache
from evaluator.manual_evaluator import ManualHeuristicEvaluator
from agents.fsm_expectimax import FSMGuidedExpectimaxAgent
from agents.adaptive_expectimax import E6AdaptiveExpectimaxAgent, E7FastAdaptiveExpectimaxAgent


class TimedAgentWrapper:
    __slots__ = ("agent", "dt_ms_list", "violations", "search_depths", "search_nodes", "search_timeouts")

    def __init__(self, agent):
        self.agent = agent
        self.dt_ms_list = []
        self.violations = 0
        self.search_depths = []
        self.search_nodes = []
        self.search_timeouts = 0

    def registerInitialState(self, state):
        self.dt_ms_list.clear()
        self.violations = 0
        self.search_depths.clear()
        self.search_nodes.clear()
        self.search_timeouts = 0
        get_maze_distance_cache(state)
        if hasattr(self.agent, "registerInitialState"):
            self.agent.registerInitialState(state)

    def getAction(self, state):
        berkeley_pacman.GameState.explored.clear()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        t0 = time.perf_counter()
        try:
            action = self.agent.get_action(state) if hasattr(self.agent, "get_action") else self.agent.getAction(state)
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            berkeley_pacman.GameState.explored.clear()
            if gc_was_enabled:
                gc.enable()
        self.dt_ms_list.append(dt_ms)
        if hasattr(self.agent, "last_completed_depth"):
            self.search_depths.append(self.agent.last_completed_depth)
            self.search_nodes.append(self.agent.nodes_expanded)
            self.search_timeouts += int(self.agent.timed_out)
        if dt_ms > TIME_BUDGET_MS:
            self.violations += 1
        return action


def get_agent_catalog() -> dict:
    """Returns centralized registry of all agents with metadata and factory functions."""
    catalog = {
        "E1": {
            "id": "E1_NoFSM_Manual_D2",
            "role": "Baseline Expectimax (No FSM)",
            "fsm": "Disabled",
            "evaluator": "ManualHeuristicEvaluator",
            "search": "Fixed Depth (d=2)",
            "budget": "Unbounded (No internal cutoff)",
            "factory": lambda: FSMGuidedExpectimaxAgent(
                evaluator=ManualHeuristicEvaluator(), depth=2, use_fsm=False
            ),
        },
        "E2": {
            "id": "E2_FSM_Manual_D2",
            "role": "Baseline Mode-FSM + Fixed Expectimax",
            "fsm": "Enabled (4-Mode Rule FSM + Soft Guidance)",
            "evaluator": "ManualHeuristicEvaluator",
            "search": "Fixed Depth (d=2)",
            "budget": "Unbounded (No internal cutoff)",
            "factory": lambda: FSMGuidedExpectimaxAgent(
                evaluator=ManualHeuristicEvaluator(), depth=2, use_fsm=True
            ),
        },
        "E6": {
            "id": "E6_FSM_Adaptive_Manual_25ms",
            "role": "Main Contribution 1 — Mode-Guided Adaptive Expectimax",
            "fsm": "Enabled (4-Mode Rule FSM + Soft Guidance)",
            "evaluator": "ManualHeuristicEvaluator",
            "search": "Iterative Deepening (d=1..6, strict full-depth commit)",
            "budget": "25.0 ms internal deadline (40 ms hard real-time target)",
            "factory": lambda: E6AdaptiveExpectimaxAgent(
                max_depth=6, internal_deadline_s=0.025
            ),
        },
        "E7": {
            "id": "E7_FSM_FastAdaptive_Manual_24.8ms",
            "role": "Main Contribution 2 — Fast Topology-Bounded Adaptive Expectimax",
            "fsm": "Enabled (4-Mode Rule FSM + Soft Guidance)",
            "evaluator": "Fast O(1) 2D-Slice ManualHeuristic (Root-cached pellets)",
            "search": "Topology-Bounded Iterative Deepening (d<=3 compact, d<=4 large)",
            "budget": "24.8 ms internal deadline + GC Timing Guard",
            "factory": lambda: E7FastAdaptiveExpectimaxAgent(
                max_depth=6, internal_deadline_s=0.0248
            ),
        },
    }

    # Optional Learned Evaluator Agents (E3, E4, E5)
    try:
        from evaluator.train_linear import LearnedLinearEvaluator
        from agents.mode_guided_expectimax import ModeGuidedAdaptiveExpectimaxAgent
        catalog.update({
            "E3": {
                "id": "E3_NoFSM_Learned_D2",
                "role": "Ablation — Learned Linear Evaluator (No FSM)",
                "fsm": "Disabled",
                "evaluator": "LearnedLinearEvaluator (Ridge Regression f1..f8)",
                "search": "Fixed Depth (d=2)",
                "budget": "Unbounded",
                "factory": lambda: FSMGuidedExpectimaxAgent(
                    evaluator=LearnedLinearEvaluator(), depth=2, use_fsm=False
                ),
            },
            "E4": {
                "id": "E4_FSM_Learned_D2",
                "role": "Ablation — Mode-FSM + Learned Linear Evaluator",
                "fsm": "Enabled (4-Mode Rule FSM)",
                "evaluator": "LearnedLinearEvaluator (Ridge Regression f1..f8)",
                "search": "Fixed Depth (d=2)",
                "budget": "Unbounded",
                "factory": lambda: FSMGuidedExpectimaxAgent(
                    evaluator=LearnedLinearEvaluator(), depth=2, use_fsm=True
                ),
            },
            "E5": {
                "id": "E5_FSM_Adaptive_Learned",
                "role": "Ablation — Adaptive Expectimax + Learned Evaluator",
                "fsm": "Enabled (4-Mode Rule FSM)",
                "evaluator": "LearnedLinearEvaluator (Ridge Regression f1..f8)",
                "search": "Iterative Deepening (d=1..6)",
                "budget": "35.0 ms internal deadline",
                "factory": lambda: ModeGuidedAdaptiveExpectimaxAgent(
                    evaluator=LearnedLinearEvaluator(), use_fsm=True, adaptive=True, max_depth=6
                ),
            },
        })
    except Exception:
        pass

    # Optional Laya AI Router Agents (B8, P4)
    try:
        from agents.laya_agent import LayaDirectActionAgent, LayaHybridExpectimaxAgent
        catalog.update({
            "B8": {
                "id": "B8_Laya_DirectAction",
                "role": "External AI Baseline — Open-Source Laya Router Direct Move",
                "fsm": "Laya Semantic Choice + Noul Danger Check",
                "evaluator": "None (Zero-shot semantic action selection)",
                "search": "1-Step Lookahead Summary",
                "budget": "Unbounded (Neural router inference)",
                "factory": lambda: LayaDirectActionAgent(),
            },
            "P4": {
                "id": "P4_Laya_ModeRouter_ExpectimaxD2",
                "role": "Hybrid AI Baseline — Laya Semantic Mode-Router + Expectimax",
                "fsm": "Laya Router (4-Mode Semantic Classification + Global Cache)",
                "evaluator": "ManualHeuristicEvaluator",
                "search": "Fixed Depth (d=2)",
                "budget": "Cached Semantic Routing + Expectimax",
                "factory": lambda: LayaHybridExpectimaxAgent(depth=2),
            },
        })
    except Exception:
        pass

    return catalog


def print_agent_info_banner(key: str, meta: dict, layout_name: str, num_episodes: int, base_seed: int, use_gui: bool):
    """Prints a detailed specification banner before executing an agent benchmark."""
    lay = load_berkeley_layout(layout_name)
    num_ghosts = lay.getNumGhosts() if lay else "?"
    width, height = (lay.width, lay.height) if lay else ("?", "?")
    num_food = lay.food.count() if lay else "?"
    print("\n" + "=" * 78)
    print(f" RUNNING AGENT : [{key}] {meta['id']}")
    print(f" ROLE          : {meta['role']}")
    print(f" FSM MODULE    : {meta['fsm']}")
    print(f" LEAF EVALUATOR: {meta['evaluator']}")
    print(f" SEARCH ENGINE : {meta['search']}")
    print(f" TIME BUDGET   : {meta['budget']}")
    print("-" * 78)
    print(f" LAYOUT SPEC   : {layout_name} ({width}x{height} grid | {num_ghosts} Ghosts | {num_food} Pellets)")
    print(f" PROTOCOL      : {num_episodes} Paired Episodes | Seeds: {base_seed}..{base_seed + num_episodes - 1} | GUI: {use_gui}")
    print("=" * 78)


def load_berkeley_layout(layout_name: str):
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    if lay_file.exists():
        with open(lay_file, "r") as f:
            return berkeley_layout.Layout([line.strip() for line in f])
    return berkeley_layout.getLayout(layout_name)


def run_benchmark(agent_factory, agent_name: str, layout_name: str,
                  num_episodes: int = EVAL_EPISODES, base_seed: int = 1000,
                  use_gui: bool = False, zoom: float = 1.0, frame_time: float = 0.04,
                  show_progress_every: int = 25) -> dict:
    lay = load_berkeley_layout(layout_name)
    if lay is None:
        raise ValueError(f"File '{ENGINE_DIR / 'layouts' / (layout_name + '.lay')}' tidak ditemukan.")

    logger = TelemetryLogger(agent_name, layout_name)
    rules = berkeley_pacman.ClassicGameRules(timeout=30)

    all_search_depths = []
    all_search_nodes = []
    total_search_timeouts = 0
    wins_so_far = 0
    t_start_bench = time.perf_counter()

    for ep in range(num_episodes):
        gc.collect()
        seed = base_seed + ep
        random.seed(seed)
        np.random.seed(seed)

        if use_gui:
            import graphicsDisplay
            display = graphicsDisplay.PacmanGraphics(zoom=zoom, frameTime=frame_time)
        else:
            display = textDisplay.NullGraphics()

        raw_agent = agent_factory()
        pac_agent = TimedAgentWrapper(raw_agent)
        ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]

        game = rules.newGame(lay, pac_agent, ghosts, display, quiet=not use_gui, catchExceptions=False)
        game.run()

        if pac_agent.search_depths:
            all_search_depths.extend(pac_agent.search_depths)
            all_search_nodes.extend(pac_agent.search_nodes)
            total_search_timeouts += pac_agent.search_timeouts

        steps = len(pac_agent.dt_ms_list)
        score = game.state.getScore()
        win = game.state.isWin()
        wins_so_far += int(win)

        logger.log_episode(
            ep_id=ep,
            seed=seed,
            cum_reward=float(score),
            score=score,
            win=win,
            steps=steps,
            dt_ms_list=pac_agent.dt_ms_list,
            violations=pac_agent.violations,
        )

        # Cetak progress berkala saat menjalankan ratusan episode (misal setiap 25 episode)
        if show_progress_every > 0 and (ep + 1) % show_progress_every == 0 and (ep + 1) < num_episodes:
            elapsed = time.perf_counter() - t_start_bench
            print(
                f"  ... Progress [{agent_name} | {layout_name}]: {ep + 1}/{num_episodes} eps "
                f"| Running WinRate: {(wins_so_far / (ep + 1)) * 100:.1f}% | Elapsed: {elapsed:.1f}s"
            )

    csv_path = logger.export_csv()
    summary = logger.summary_dict()
    print(
        f"[{agent_name} | {layout_name}] Ep: {num_episodes} | "
        f"Reward: {summary['reward_mean']:.2f} ± {summary['reward_se']:.2f} | "
        f"Win: {summary['win_rate_pct']:.1f}% | "
        f"DT (mean/p95/max): {summary['dt_mean_ms']:.3f}/{summary['dt_p95_ms']:.3f}/{summary['dt_max_ms']:.3f} ms | "
        f"Violations: {summary['total_violations']} | Saved: {csv_path}"
    )
    if all_search_depths:
        depth_counts = {d: all_search_depths.count(d) for d in sorted(set(all_search_depths))}
        print(
            f"  -> Search diagnostics ({len(all_search_depths)} total decisions): "
            f"completed_depths={depth_counts}, "
            f"mean_nodes={np.mean(all_search_nodes):.1f}, "
            f"budget_stops={total_search_timeouts}/{len(all_search_depths)}"
        )
    return summary


def main():
    catalog = get_agent_catalog()
    parser = argparse.ArgumentParser(
        description="Unified Custom Benchmark Runner for Pac-Man Expectimax Research"
    )
    parser.add_argument(
        "--list-agents",
        action="store_true",
        help="Tampilkan daftar seluruh kode agen yang tersedia beserta deskripsinya",
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["E2", "E6", "E7"],
        choices=list(catalog.keys()),
        help="Pilih satu atau beberapa kode agen (contoh: --agents E7 atau --agents E2 E6 E7)",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=["smallClassic", "mediumClassic", "originalClassic"],
        choices=["smallClassic", "mediumClassic", "originalClassic"],
        help="Pilih satu atau beberapa layout (contoh: --layouts originalClassic)",
    )
    parser.add_argument("--episodes", type=int, default=250, help="Jumlah episode (default: 250)")
    parser.add_argument("--base-seed", type=int, default=1000, help="Base random seed (default: 1000)")
    parser.add_argument("--progress-every", type=int, default=25, help="Interval cetak progress episode")
    parser.add_argument("--gui", action="store_true", help="Tampilkan visualisasi GUI Pac-Man")
    args = parser.parse_args()

    if args.list_agents:
        print("\n=== DAFTAR AGEN YANG TERSEDIA DI REPOSITORY ===")
        for k, meta in catalog.items():
            print(f"  [{k:2s}] {meta['id']:35s} -> {meta['role']}")
        print()
        return

    if any(k in ("B8", "P4") for k in args.agents):
        from agents.laya_agent import get_laya_router
        print("Pre-loading Laya AI Router model...")
        get_laya_router()

    for layout_name in args.layouts:
        zoom = 0.85 if layout_name == "originalClassic" else 1.0
        frame_time = 0.02 if layout_name == "originalClassic" else 0.04
        for agent_key in args.agents:
            meta = catalog[agent_key]
            print_agent_info_banner(
                agent_key, meta, layout_name, args.episodes, args.base_seed, args.gui
            )
            run_benchmark(
                meta["factory"],
                meta["id"],
                layout_name,
                num_episodes=args.episodes,
                base_seed=args.base_seed,
                use_gui=args.gui,
                zoom=zoom,
                frame_time=frame_time,
                show_progress_every=args.progress_every,
            )


if __name__ == "__main__":
    main()