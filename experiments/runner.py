import sys
import time
import random
import numpy as np
from pathlib import Path

import gc

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
sys.path.insert(0, str(ENGINE_DIR))

import layout as berkeley_layout
import pacman as berkeley_pacman
import ghostAgents
import textDisplay
from config import TIME_BUDGET_MS, EVAL_EPISODES
from experiments.telemetry import TelemetryLogger
from evaluator.maze_distance import get_maze_distance_cache


class TimedAgentWrapper:
    __slots__ = ('agent', 'dt_ms_list', 'violations', 'search_depths', 'search_nodes', 'search_timeouts')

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
        get_maze_distance_cache(state)  # Pre-warm BFS cache sebelum episode dimulai
        if hasattr(self.agent, 'registerInitialState'):
            self.agent.registerInitialState(state)

    def getAction(self, state):
        berkeley_pacman.GameState.explored.clear()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        t0 = time.perf_counter()
        try:
            action = self.agent.get_action(state) if hasattr(self.agent, 'get_action') else self.agent.getAction(state)
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            berkeley_pacman.GameState.explored.clear()
            if gc_was_enabled:
                gc.enable()
        self.dt_ms_list.append(dt_ms)
        if hasattr(self.agent, 'last_completed_depth'):
            self.search_depths.append(self.agent.last_completed_depth)
            self.search_nodes.append(self.agent.nodes_expanded)
            self.search_timeouts += int(self.agent.timed_out)
        if dt_ms > TIME_BUDGET_MS:
            self.violations += 1
        return action


def load_berkeley_layout(layout_name: str):
    # Cari langsung di berkeley_engine/layouts/<layout_name>.lay
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    if lay_file.exists():
        with open(lay_file, "r") as f:
            return berkeley_layout.Layout([line.strip() for line in f])
    # Fallback ke fungsi standar Berkeley
    return berkeley_layout.getLayout(layout_name)


def run_benchmark(agent_factory, agent_name: str, layout_name: str, 
                  num_episodes: int = EVAL_EPISODES, base_seed: int = 1000) -> dict:
    lay = load_berkeley_layout(layout_name)
    if lay is None:
        raise ValueError(f"File '{ENGINE_DIR / 'layouts' / (layout_name + '.lay')}' tidak ditemukan.")

    logger = TelemetryLogger(agent_name, layout_name)
    display = textDisplay.NullGraphics()
    rules = berkeley_pacman.ClassicGameRules(timeout=30)

    all_search_depths = []
    all_search_nodes = []
    total_search_timeouts = 0

    for ep in range(num_episodes):
        seed = base_seed + ep
        random.seed(seed)
        np.random.seed(seed)

        raw_agent = agent_factory()
        pac_agent = TimedAgentWrapper(raw_agent)
        ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]

        game = rules.newGame(lay, pac_agent, ghosts, display, quiet=True, catchExceptions=False)
        game.run()

        if pac_agent.search_depths:
            all_search_depths.extend(pac_agent.search_depths)
            all_search_nodes.extend(pac_agent.search_nodes)
            total_search_timeouts += pac_agent.search_timeouts

        steps = len(pac_agent.dt_ms_list)
        score = game.state.getScore()
        win = game.state.isWin()

        logger.log_episode(
            ep_id=ep,
            seed=seed,
            cum_reward=float(score),
            score=score,
            win=win,
            steps=steps,
            dt_ms_list=pac_agent.dt_ms_list,
            violations=pac_agent.violations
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


if __name__ == "__main__":
    from agents.fsm_expectimax import FSMGuidedExpectimaxAgent
    from agents.mode_guided_expectimax import ModeGuidedAdaptiveExpectimaxAgent
    from agents.e6_adaptive_expectimax import E6AdaptiveExpectimaxAgent
    from evaluator.manual_evaluator import ManualHeuristicEvaluator
    from evaluator.train_linear import LearnedLinearEvaluator

    ablation_configs = [
        ("E1_NoFSM_Manual_D2", lambda: FSMGuidedExpectimaxAgent(
            evaluator=ManualHeuristicEvaluator(), depth=2, use_fsm=False
        )),
        ("E2_P1_WithFSM_Manual_D2", lambda: FSMGuidedExpectimaxAgent(
            evaluator=ManualHeuristicEvaluator(), depth=2, use_fsm=True
        )),
        ("E3_NoFSM_Learned_D2", lambda: FSMGuidedExpectimaxAgent(
            evaluator=LearnedLinearEvaluator(), depth=2, use_fsm=False
        )),
        ("E4_P2_WithFSM_Learned_D2", lambda: FSMGuidedExpectimaxAgent(
            evaluator=LearnedLinearEvaluator(), depth=2, use_fsm=True
        )),
        ("E5_P3_Adaptive_Learned_FSM", lambda: ModeGuidedAdaptiveExpectimaxAgent(
            evaluator=LearnedLinearEvaluator(), use_fsm=True, adaptive=True, max_depth=6
        )),
        ("E6_FSM_Adaptive_Manual", lambda: E6AdaptiveExpectimaxAgent(max_depth=6)),
    ]

    # Jalankan 25 episode per konfigurasi untuk signifikansi statistik yang lebih kuat
    NUM_EPS = 25
    for lay_name in ["smallClassic", "mediumClassic"]:
        for name, factory in ablation_configs:
            run_benchmark(factory, name, lay_name, num_episodes=NUM_EPS)

    # Cetak laporan ringkasan statistik akhir
    from experiments.stat_analysis import analyze_ablation_results
    analyze_ablation_results()