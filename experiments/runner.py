"""Unified Experiment Runner for Pac-Man Mode-Guided Adaptive Expectimax Research (Phase P0).

Examples:
    # 1. Lihat katalog lengkap seluruh agen:
    python -m experiments.runner --list-agents

    # 2. Jalankan baseline Fase P0 pada 3 layout utama (N=250, RandomGhost):
    python -m experiments.runner --agents B3 B4 E1 E4 E5 --layouts smallClassic mediumClassic originalClassic --episodes 250 --ghost random

    # 3. Uji generalisasi melawan DirectionalGhost dengan batas langkah 3000:
    python -m experiments.runner --agents E4 E5 --layouts mediumClassic --episodes 50 --ghost directional --max-steps 3000
"""

import gc
import os
import sys
import json
import time
import random
import shutil
import platform
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
sys.path.insert(0, str(ENGINE_DIR))

from agents.async_topology_expectimax import AsyncTopologyExpectimaxAgent
from agents.async_pondering_expectimax import E7AsyncPonderingExpectimaxAgent
import layout as berkeley_layout
import pacman as berkeley_pacman
import ghostAgents
import textDisplay
from config import TIME_BUDGET_MS, EVAL_EPISODES
from experiments.telemetry import TelemetryLogger, get_git_provenance, get_rpi_hardware_telemetry
from edge.pacer import TickPacer, DEFAULT_DECISION_DEADLINE_MS
from evaluator.maze_distance import get_maze_distance_cache
from evaluator.manual_evaluator import ManualHeuristicEvaluator
from agents.baselines import RandomAgent, GreedyAgent, ReflexAgent, BehaviorTreeAgent
from agents.fsm_expectimax import FSMGuidedExpectimaxAgent
from agents.adaptive_expectimax import E3AdaptiveExpectimaxAgent, E4FastBoundedExpectimaxAgent
from agents.timed_fsm_expectimax import E2TimedFSMExpectimaxAgent
from agents.sync_topology_expectimax import E6SyncTopologyExpectimaxAgent
from agents.classical_search import B6AlphaBetaAgent, B7MCTSRealTimeAgent

AVAILABLE_LAYOUTS = [
    "smallClassic",
    "mediumClassic",
    "originalClassic",
    "capsuleClassic",
    "trickyClassic",
    "trappedClassic",
    "minimaxClassic",
    "contestClassic",
]

# Agents whose decision loop is asynchronous: Core 0 waits for workers through a
# wall-clock poll window, so they cannot honour `--budget-mode nodes` until the P6
# barrier protocol (edge/shm_v2.py + edge/tt_shm.py) exists. Keep that honest instead
# of silently producing a non-deterministic "deterministic" run.
# E7 uses hash-gated TT probe + reflex fallback, so it CAN run deterministically
# in `nodes` mode (worker barrier protocol implemented in P6).
ASYNC_AGENT_CODES = ("E5",)  # E7 now supports --budget-mode nodes

BUDGET_MODES = ("time", "nodes")


def validate_budget_mode(agents, budget_mode: str) -> None:
    """Raises when the requested budget mode cannot be honoured by the selected agents."""
    if budget_mode not in BUDGET_MODES:
        raise ValueError(f"--budget-mode harus salah satu dari {BUDGET_MODES}, bukan {budget_mode!r}")
    if budget_mode == "nodes":
        offenders = [a for a in agents if a in ASYNC_AGENT_CODES]
        if offenders:
            raise ValueError(
                f"--budget-mode nodes belum didukung agen asinkron {offenders}: Core 0 masih "
                "menunggu worker lewat wall-clock poll window (lihat agents/async_topology_expectimax.py), "
                "jadi jejak tidak akan deterministik. Barrier per tick baru masuk di P6 "
                "(edge/shm_v2.py + edge/tt_shm.py). Gunakan --budget-mode time untuk agen ini, "
                "atau agen sinkron (E6) untuk uji determinisme."
            )


def pacer_enabled_for(budget_mode: str, tick_ms: float) -> bool:
    """Pacing is a wall-clock protocol: active only in `time` mode with `tick_ms > 0`."""
    return budget_mode == "time" and float(tick_ms) > 0.0


#: Which agents actually implement each ablation flag.
#:
#: P9 lesson: `--ablate` used to accept every advertised flag for every agent, so
#: `--ablate no_tt` on the async agent produced a run that *looked* like an ablation
#: but changed nothing. That silently makes a paper row meaningless, so the runner
#: now refuses a flag that none of the selected agents honour.
ABLATION_SUPPORT: dict[str, frozenset[str]] = {
    "no_hysteresis": frozenset({"E5", "E6", "E7"}),
    "no_guard": frozenset({"E5", "E6", "E7"}),
    "no_pocket": frozenset({"E5", "E6", "E7"}),
    "no_horizon": frozenset({"E6", "E7"}),
    "no_tt": frozenset({"E7"}),
    "no_pondering": frozenset({"E7"}),
    "no_inference": frozenset({"E6", "E7"}),
    "no_tuning": frozenset({"E6", "E7"}),
}


def validate_ablation_support(agents, ablate) -> None:
    """Rejects an ablation flag that no selected agent implements (silent no-op)."""
    for flag in ablate or ():
        supporters = ABLATION_SUPPORT.get(flag)
        if supporters is None:
            raise ValueError(f"--ablate {flag!r} tidak dikenal. Pilihan: {sorted(ABLATION_SUPPORT)}")
        if not any(a in supporters for a in agents):
            raise ValueError(
                f"--ablate {flag!r} tidak diimplementasikan oleh agen {list(agents)}; "
                f"flag ini hanya berlaku untuk {sorted(supporters)}. Menjalankannya akan "
                "menghasilkan baris ablasi yang tidak berbeda dari baseline (silent no-op)."
            )


class Style:
    """Shared terminal styling: colors, glyphs and layout helpers."""

    CODES = {
        "bold": "1",
        "dim": "90",
        "red": "31",
        "green": "32",
        "yellow": "33",
        "blue": "34",
        "magenta": "35",
        "cyan": "36",
    }

    def __init__(self):
        stream = sys.stdout
        encoding = (getattr(stream, "encoding", None) or "").lower()
        self.color = stream.isatty() and "NO_COLOR" not in os.environ
        self.unicode = "utf" in encoding
        self.heavy = "━" if self.unicode else "="
        self.light = "─" if self.unicode else "-"
        self.pipe = "│" if self.unicode else "|"
        self.pm = "±" if self.unicode else "+/-"
        if os.name == "nt" and self.color:
            os.system("")

    @property
    def width(self) -> int:
        columns = shutil.get_terminal_size((100, 20)).columns - 1
        return max(60, min(columns, 108))

    def paint(self, text: str, *names: str) -> str:
        if not self.color or not names:
            return text
        codes = ";".join(self.CODES[n] for n in names)
        return f"\033[{codes}m{text}\033[0m"

    def rule(self, width: int = 0, heavy: bool = True) -> str:
        char = self.heavy if heavy else self.light
        return self.paint(char * (width or self.width), "dim")

    def sep(self) -> str:
        return f" {self.paint(self.pipe, 'dim')} "

    def title(self, text: str, subtitle: str = "", width: int = 0) -> None:
        line = " " + self.paint(text, "bold", "cyan")
        if subtitle:
            line += "  " + self.paint(subtitle, "dim")
        print()
        print(self.rule(width))
        print(line)
        print(self.rule(width))

    def heading(self, text: str, width: int = 0) -> None:
        print()
        print(" " + self.paint(text, "bold"))
        print(self.rule(width, heavy=False))

    def kv(self, label: str, value: str, label_width: int = 18) -> None:
        print(f"  {self.paint(label.ljust(label_width), 'dim')}  {value}")


STYLE = Style()


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}h:{m:02d}m:{s:02d}s"
    return f"{m:02d}m:{s:02d}s"


def _cell(text: str, width: int, align: str = "<") -> str:
    return f"{text:{align}{width}}"


class ProgressBar:
    """Single-line terminal progress bar with live oscillation and timing metrics."""

    CLEAR_LINE = "\033[K"

    def __init__(self, total: int, width: int = 26, min_interval: float = 0.08):
        self.total = max(1, int(total))
        self.width = width
        self.min_interval = min_interval
        self.plain_every = max(1, self.total // 10)
        self.stream = sys.stdout
        self.interactive = self.stream.isatty()
        self.start = time.perf_counter()
        self.last_draw = 0.0

    def _bar(self, done: int) -> str:
        filled = int(self.width * done / self.total)
        if STYLE.unicode:
            full, head, empty = "━", "╸", "━"
        else:
            full, head, empty = "=", ">", "."
        if done >= self.total:
            return STYLE.paint(full * self.width, "green")
        remaining = max(0, self.width - filled - 1)
        return STYLE.paint(full * filled + head, "green") + STYLE.paint(empty * remaining, "dim")

    @staticmethod
    def _format_rate(per_episode: float) -> str:
        if per_episode >= 1.0:
            return f"{per_episode:.2f}s/ep"
        return f"{per_episode * 1000.0:.0f}ms/ep"

    def _segments(self, metrics: dict) -> list:
        return [
            ("win", f"{metrics['win_pct']:.1f}%", False),
            ("reward", f"{metrics['reward_mean']:.1f} {STYLE.pm} {metrics['reward_se']:.1f}", False),
            ("steps", f"{metrics['steps_mean']:.1f}", False),
            ("rev", f"{metrics['revisit_mean']*100:.1f}%", metrics["revisit_mean"] > 0.15),
            ("dt", f"{metrics['dt_mean']:.2f}ms", False),
            ("viol", f"{metrics['violations']}", metrics["violations"] > 0),
        ]

    def _compose(self, done: int, metrics: dict) -> str:
        elapsed = time.perf_counter() - self.start
        per_episode = elapsed / max(1, done)
        counter = f"{done:>{len(str(self.total))}d}/{self.total}"
        if done >= self.total:
            timing = f"{_format_duration(elapsed)} {self._format_rate(per_episode)}"
        else:
            eta = per_episode * (self.total - done)
            timing = f"ETA {_format_duration(eta)} {self._format_rate(per_episode)}"

        budget = shutil.get_terminal_size((120, 20)).columns - 1 - len(f"{counter} {' ' * self.width} {timing}")

        tail = []
        used = 0
        for label, value, alert in self._segments(metrics):
            piece = f" - {label}: {value}"
            if self.interactive and used + len(piece) > budget:
                break
            used += len(piece)
            shown = STYLE.paint(value, "red") if alert else value
            tail.append(f" - {STYLE.paint(label + ':', 'dim')} {shown}")

        return f"{counter} {self._bar(done)} {timing}{''.join(tail)}"

    def update(self, done: int, metrics: dict) -> None:
        now = time.perf_counter()
        finished = done >= self.total
        if self.interactive:
            if not finished and (now - self.last_draw) < self.min_interval:
                return
            self.last_draw = now
            self.stream.write("\r" + self._compose(done, metrics) + self.CLEAR_LINE)
            if finished:
                self.stream.write("\n")
            self.stream.flush()
            return
        if finished or done % self.plain_every == 0:
            self.stream.write(self._compose(done, metrics) + "\n")
            self.stream.flush()


class TimedAgentWrapper:
    """Wraps a Pac-Man agent to record decision latency, oscillation trace, and max-step cutoff."""

    __slots__ = (
        "agent",
        "max_steps",
        "pacer",
        "game",
        "stalled",
        "dt_ms_list",
        "actions",
        "violations",
        "search_depths",
        "search_nodes",
        "search_timeouts",
        "positions",
        "initial_food",
        "last_food_count",
        "current_no_food_streak",
        "max_no_food_streak",
        "stall_window_steps",
    )

    def __init__(self, agent, max_steps: int = 3000, pacer: TickPacer | None = None):
        self.agent = agent
        self.max_steps = max(1, int(max_steps))
        self.pacer = pacer
        self.game = None
        self.stalled = False
        self.dt_ms_list = []
        self.actions = []
        self.violations = 0
        self.search_depths = []
        self.search_nodes = []
        self.search_timeouts = 0
        self.positions = []
        self.initial_food = 0
        self.last_food_count = 0
        self.current_no_food_streak = 0
        self.max_no_food_streak = 0
        self.stall_window_steps = 0

    def registerInitialState(self, state):
        self.stalled = False
        self.dt_ms_list.clear()
        self.actions.clear()
        self.violations = 0
        self.search_depths.clear()
        self.search_nodes.clear()
        self.search_timeouts = 0
        self.positions.clear()
        self.initial_food = state.getNumFood()
        self.last_food_count = self.initial_food
        self.current_no_food_streak = 0
        self.max_no_food_streak = 0
        self.stall_window_steps = 0
        if self.pacer is not None:
            self.pacer.reset()

        get_maze_distance_cache(state)
        if hasattr(self.agent, "registerInitialState"):
            self.agent.registerInitialState(state)

    def getAction(self, state):
        # Record position & food progress for oscillation / stall telemetry
        pos = state.getPacmanPosition()
        self.positions.append((int(pos[0]), int(pos[1])))

        cur_food = state.getNumFood()
        if cur_food < self.last_food_count:
            self.current_no_food_streak = 0
            self.last_food_count = cur_food
        else:
            self.current_no_food_streak += 1
            if self.current_no_food_streak > self.max_no_food_streak:
                self.max_no_food_streak = self.current_no_food_streak
            if self.current_no_food_streak >= 50:
                self.stall_window_steps += 1

        # Enforce --max-steps cutoff to prevent infinite oscillation loops (D10)
        if len(self.dt_ms_list) >= self.max_steps:
            self.stalled = True
            if self.game is not None:
                self.game.gameOver = True
            return "Stop"

        # P5: block until the next real-time tick boundary, then measure the decision
        # latency separately (the wait is *not* part of Core-0 decision latency).
        if self.pacer is not None:
            self.pacer.wait_for_tick()

        berkeley_pacman.GameState.explored.clear()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        t0 = time.perf_counter()
        try:
            if hasattr(self.agent, "get_action"):
                action = self.agent.get_action(state)
            else:
                action = self.agent.getAction(state)
        finally:
            t1 = time.perf_counter()
            dt_ms = (t1 - t0) * 1000.0
            berkeley_pacman.GameState.explored.clear()
            if gc_was_enabled:
                gc.enable()
        if self.pacer is not None:
            self.pacer.record_decision(t0, t1)

        self.dt_ms_list.append(dt_ms)
        self.actions.append(action)
        if hasattr(self.agent, "last_completed_depth"):
            self.search_depths.append(self.agent.last_completed_depth)
            self.search_nodes.append(self.agent.nodes_expanded)
            self.search_timeouts += int(self.agent.timed_out)
        if dt_ms > TIME_BUDGET_MS:
            self.violations += 1
        return action

    def final(self, state):
        if hasattr(self.agent, "final"):
            self.agent.final(state)

    def tick_stats(self) -> dict:
        """P5 tick telemetry for the episode (empty when pacing is off)."""
        return self.pacer.stats() if self.pacer is not None else {"enabled": False}

    def trace(self, seed: int, win: bool, score: float) -> dict:
        """Deterministic decision trace used by the `--budget-mode nodes` gate."""
        return {
            "seed": int(seed),
            "win": bool(win),
            "score": int(score),
            "steps": len(self.actions),
            "actions": list(self.actions),
            "depths": list(self.search_depths),
            "nodes": list(self.search_nodes),
        }

    def compute_trajectory_metrics(self, final_state) -> dict:
        steps = len(self.positions)
        if steps == 0:
            return {
                "revisit_ratio": 0.0,
                "unique_ratio": 1.0,
                "stall_steps": 0,
                "steps_per_pellet": 0.0,
            }

        # Revisit ratio: fraction of steps t >= 2 where pos[t] == pos[t - 2] (A-B-A oscillation)
        if steps >= 3:
            aba_count = sum(1 for t in range(2, steps) if self.positions[t] == self.positions[t - 2])
            revisit_ratio = aba_count / float(steps - 2)
        else:
            revisit_ratio = 0.0

        unique_ratio = len(set(self.positions)) / float(steps)
        pellets_eaten = max(1, self.initial_food - final_state.getNumFood())
        steps_per_pellet = steps / float(pellets_eaten)

        return {
            "revisit_ratio": revisit_ratio,
            "unique_ratio": unique_ratio,
            "stall_steps": self.max_no_food_streak,
            "steps_per_pellet": steps_per_pellet,
        }


def get_agent_catalog(
    ablate: tuple[str, ...] = (),
    budget_mode: str = "time",
    weights_path=None,
) -> dict:
    """Returns centralized registry of all baseline and proposed agents.

    `budget_mode` is forwarded to the agents that own an iterative-deepening budget
    (P5): `"time"` (real-time deadline, edge results) or `"nodes"` (node budget only,
    deterministic traces for algorithmic ablations).

    `weights_path` (P8) is forwarded to E6/E7, which load a CMA-ES tuned weight
    vector from it (default `config/tuned_weights.json`).
    """
    ablate_tuple = tuple(ablate) if ablate else ()
    ablate_suffix = f"_ablate_{'_'.join(ablate_tuple)}" if ablate_tuple else ""
    # P8 provenance: a run that actually consumes a tuned vector must not write to the
    # same `results/{raw,summary}/<agent>_<layout>.csv` as the shipped identity baseline,
    # otherwise the gate comparison would silently compare a run against itself.
    weights_suffix = "_tuned" if (weights_path and "no_tuning" not in ablate_tuple) else ""

    catalog = {
        "B1": {
            "id": "B1_Random",
            "category": "Classical Baseline",
            "role": "Lower-Bound Baseline — Uniform Random Move Selection",
            "fsm": "None",
            "evaluator": "None",
            "search": "None (0-step random choice)",
            "budget": "O(1) Instant",
            "factory": lambda: RandomAgent(),
        },
        "B2": {
            "id": "B2_Greedy",
            "category": "Classical Baseline",
            "role": "Myopic Baseline — 1-Step Immediate Score Maximizer",
            "fsm": "None",
            "evaluator": "Immediate Game Score s.getScore()",
            "search": "1-Step Greedy Lookahead",
            "budget": "O(|A|) Instant",
            "factory": lambda: GreedyAgent(),
        },
        "B3": {
            "id": "B3_Reflex_BFS",
            "category": "Classical Baseline",
            "role": "Reactive Baseline — Maze-Distance Reflex Rule Agent",
            "fsm": "Implicit Reflex Penalty (Ghost dist <= 3)",
            "evaluator": "ManualHeuristicEvaluator (1-step BFS lookahead)",
            "search": "1-Step Reflex Lookahead",
            "budget": "O(|A|) with O(1) BFS Cache",
            "factory": lambda: ReflexAgent(),
        },
        "B4": {
            "id": "B4_BehaviorTree",
            "category": "Classical Baseline",
            "role": "Game-AI Baseline — Hierarchical Priority Behavior Tree",
            "fsm": "Priority BT (Evade -> Chase Scared -> Forage Pellet)",
            "evaluator": "BFS Distance Condition & Action Nodes",
            "search": "1-Step Priority Tree Traversal",
            "budget": "O(|A|) with O(1) BFS Cache",
            "factory": lambda: BehaviorTreeAgent(),
        },
        "E1": {
            "id": "E1_Expectimax_D2_NoFSM",
            "category": "Expectimax Ablation",
            "role": "Search Baseline — Fixed-Depth Expectimax without FSM",
            "fsm": "Disabled (No mode guidance)",
            "evaluator": "ManualHeuristicEvaluator",
            "search": "Fixed-Depth Expectimax (d=2)",
            "budget": "Unbounded (No internal time cutoff)",
            "factory": lambda: FSMGuidedExpectimaxAgent(
                evaluator=ManualHeuristicEvaluator(), depth=2, use_fsm=False
            ),
        },
        "E2": {
            "id": "E2_FSM_Expectimax_D2",
            "category": "Expectimax Ablation",
            "role": "Sub-Contribution 1 — 4-Mode FSM + Fixed-Depth Expectimax",
            "fsm": "Enabled (4-Mode Rule FSM + Root Soft Guidance)",
            "evaluator": "ManualHeuristicEvaluator",
            "search": "Fixed-Depth Expectimax (d=2)",
            "budget": "Unbounded (Violates 40ms on complex 4-ghost mazes)",
            "factory": lambda: FSMGuidedExpectimaxAgent(
                evaluator=ManualHeuristicEvaluator(), depth=2, use_fsm=True
            ),
        },
        # ------------------------------------------------------------------
        # E2T: fair-budget control for the reviewer objection "E2 vs E6 is not a
        # fair comparison". Exact E2 substrate (ModeFSM v1 + ManualHeuristicEvaluator,
        # no flat Numba model / pocket filter / guard / horizon pruning); only the
        # search schedule changes to strict full-depth iterative deepening under the
        # E6 envelope (22 ms / 8,500 nodes).
        # ------------------------------------------------------------------
        "E2T": {
            "id": "E2T_FSM_Expectimax_Timed22ms",
            "category": "Expectimax Ablation",
            "role": "Fair-Budget Control — E2's ModeFSM v1 + ManualHeuristicEvaluator given E6's 22 ms envelope",
            "fsm": "Enabled (4-Mode Rule FSM + Root Soft Guidance)",
            "evaluator": "ManualHeuristicEvaluator",
            "search": "Strict Full-Depth Iterative Deepening (d=1..8, partial depth discarded)",
            "budget": f"22.0 ms / 8,500 nodes strict full-depth commit (budget-mode={budget_mode})",
            "factory": lambda: E2TimedFSMExpectimaxAgent(budget_mode=budget_mode),
        },
        "E3": {
            "id": "E3_FSM_Adaptive_Expectimax",
            "category": "Main Contribution",
            "role": "Main Contribution 1 — Real-Time Adaptive Iterative-Deepening Expectimax",
            "fsm": "Enabled (4-Mode Rule FSM + Root Soft Guidance)",
            "evaluator": "ManualHeuristicEvaluator",
            "search": "Adaptive Iterative Deepening (d=1..5, bitmasked clock polling)",
            "budget": "20.0 ms internal deadline (40 ms real-time target)",
            "factory": lambda: E3AdaptiveExpectimaxAgent(),
        },
        "E4": {
            "id": "E4_FSM_FastBounded_Expectimax",
            "category": "Main Contribution",
            "role": "Main Contribution 2 — Fast Topology-Bounded Adaptive Expectimax",
            "fsm": "Enabled (4-Mode Rule FSM + Root Soft Guidance)",
            "evaluator": "Fast O(1) 2D-Slice ManualHeuristic (Root-cached pellets)",
            "search": "Multi-Horizon Blended Iterative Deepening (d<=3 compact, d<=4 large)",
            "budget": "18.0 ms internal deadline + GC Timing Guard",
            "factory": lambda: E4FastBoundedExpectimaxAgent(),
        },
        "E5": {
            "id": f"E5_AsyncTopology_MultiCore_Edge{ablate_suffix}",
            "category": "Main Edge Contribution",
            "role": "Edge Architecture — Async Multi-Core FSM v2 + Guard + Pocket Filter",
            "fsm": f"Core 0: ModeFSMv2 (Hysteresis + Smooth Weights) + Guard {list(ablate_tuple) if ablate_tuple else '[Full]'}",
            "evaluator": "UnifiedEvaluator + O(1) Multi-Source BFS FoodField",
            "search": "Core 0 Flat D2 + Cores 1-3 Parallel Expectimax",
            "budget": "Non-Blocking Tactical Loop on Core 0",
            "factory": lambda: AsyncTopologyExpectimaxAgent(num_workers=3, ablate=ablate_tuple),
        },
        "E6": {
            "id": f"E6_SyncTopology_Bounded_Expectimax{ablate_suffix}{weights_suffix}",
            "category": "Main Contribution",
            "role": "Proposed Sync Architecture (P4) — Numba Value-Aware Interaction-Horizon Expectimax",
            "fsm": f"ModeFSMv2 (Hysteresis + Smooth Weights) + Guard {list(ablate_tuple) if ablate_tuple else '[Full]'}",
            "evaluator": "UnifiedEvaluator + O(1) Multi-Source BFS FoodField",
            "search": "Numba @njit Iterative Deepening (d <= 16) + Value-Aware Horizon (d > 2r and K*exp(-(d-2r)/tau) < eps)",
            "budget": f"22.0 ms / 8,500 nodes strict full-depth commit (budget-mode={budget_mode})",
            "factory": lambda: E6SyncTopologyExpectimaxAgent(
                ablate=ablate_tuple, budget_mode=budget_mode, weights_path=weights_path
            ),
        },
        "E7": {
            "id": f"E7_AsyncPondering_Expectimax{ablate_suffix}{weights_suffix}",
            "category": "Main Edge Contribution",
            "role": "Proposed Async Architecture (P6) — TT-Gated Reflex + Worker Pondering + Lock-Free TT",
            "fsm": f"ModeFSMv2 (Hysteresis + Smooth Weights) + Guard {list(ablate_tuple) if ablate_tuple else '[Full]'}",
            "evaluator": "UnifiedEvaluator + O(1) Multi-Source BFS FoodField",
            "search": "Core-0 Reflex (depth-1) + TT Probe (exact Zobrist hash) + Lazy-SMP Workers Pondering (iterative deepening, horizon pruning)",
            "budget": f"Reflex O(1) + TT probe O(1) + async workers (budget-mode={budget_mode})",
            "factory": lambda: E7AsyncPonderingExpectimaxAgent(
                num_workers=3,
                ablate=ablate_tuple,
                budget_mode=budget_mode,
                weights_path=weights_path,
            ),
        },
        # ------------------------------------------------------------------
        # B6/B7: classical real-time search baselines (paper limitation vi).
        # Same flat forward model + UnifiedEvaluator + E6 budget as E6/E7, but no
        # FSM / guard / horizon / inference, so the comparison isolates the search
        # algorithm rather than the contributions under test.
        # ------------------------------------------------------------------
        "B6": {
            "id": "B6_AlphaBeta",
            "category": "Classical Real-Time Baseline",
            "role": "Real-Time Search Baseline — Iterative-Deepening Alpha-Beta Pruning",
            "fsm": "None (search-algorithm baseline by design)",
            "evaluator": "UnifiedEvaluator (frozen default weight vector)",
            "search": "Numba @njit Alpha-Beta Minimax (Pac-Man max, joint ghost min; d <= 8, iterative deepening)",
            "budget": f"22.0 ms / 8,500 nodes strict full-depth commit (budget-mode={budget_mode})",
            "factory": lambda: B6AlphaBetaAgent(budget_mode=budget_mode),
        },
        "B7": {
            "id": "B7_MCTS_UCT",
            "category": "Classical Real-Time Baseline",
            "role": "Real-Time Search Baseline — UCT Monte Carlo Tree Search (c = 1.414)",
            "fsm": "None (search-algorithm baseline by design)",
            "evaluator": "UnifiedEvaluator at rollout truncation",
            "search": "UCT tree (Pac-Man max / per-ghost min) + fast random rollouts (step_pacman_in_place + step_ghosts_random)",
            "budget": f"22.0 ms / 8,500 nodes strict full-depth commit (budget-mode={budget_mode})",
            "factory": lambda: B7MCTSRealTimeAgent(budget_mode=budget_mode),
        },
    }

    try:
        from agents.laya_agent import LayaDirectActionAgent, LayaHybridExpectimaxAgent

        catalog.update(
            {
                "B5": {
                    "id": "B5_Laya_DirectRouter",
                    "category": "External AI Baseline",
                    "role": "External AI Baseline — Open-Source Laya Semantic Action Router",
                    "fsm": "Laya Semantic Choice + Noul Danger Check",
                    "evaluator": "Zero-shot Semantic Action Selection",
                    "search": "1-Step Lookahead Summary",
                    "budget": "Cached Neural Router Inference",
                    "factory": lambda: LayaDirectActionAgent(),
                },
                "L1": {
                    "id": "L1_Laya_ModeRouter_ExpectimaxD2",
                    "category": "Hybrid Semantic-Search",
                    "role": "Hybrid Semantic-Search Agent — Laya Mode-Router + Expectimax D2",
                    "fsm": "Laya Router (4-Mode Semantic Classification + Global Cache)",
                    "evaluator": "ManualHeuristicEvaluator",
                    "search": "Fixed-Depth Expectimax (d=2)",
                    "budget": "Cached Semantic Routing + Expectimax",
                    "factory": lambda: LayaHybridExpectimaxAgent(depth=2),
                },
            }
        )
    except Exception:
        pass

    return catalog


def load_berkeley_layout(layout_name: str):
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    if lay_file.exists():
        with open(lay_file, "r") as f:
            return berkeley_layout.Layout([line.strip() for line in f])
    return berkeley_layout.getLayout(layout_name)


CATEGORY_COLORS = {
    "Classical Baseline": "yellow",
    "Classical Real-Time Baseline": "yellow",
    "Expectimax Ablation": "blue",
    "Main Contribution": "green",
    "Main Edge Contribution": "green",
    "External AI Baseline": "magenta",
    "Hybrid Semantic-Search": "cyan",
}


def print_session_header(args, catalog: dict):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    py_ver = platform.python_version()
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"
    cpu_count = os.cpu_count() or 1
    git_hash = get_git_provenance()
    cpu_temp, throttled = get_rpi_hardware_telemetry()
    total_runs = len(args.agents) * len(args.layouts)
    total_eps = total_runs * args.episodes
    pipe = STYLE.sep()
    selected = ", ".join(f"{k} ({catalog[k]['id']})" for k in args.agents)
    last_seed = args.base_seed + args.episodes - 1

    STYLE.title("PAC-MAN MODE-GUIDED ADAPTIVE EXPECTIMAX", "Real-Time Benchmark Suite (Phase P3)")
    STYLE.kv("Timestamp", f"{now_str}{pipe}Git: {git_hash}")
    STYLE.kv("Runtime", f"Python {py_ver}{pipe}{os_info}{pipe}{cpu_count} logical CPUs")
    if cpu_temp != "N/A":
        STYLE.kv("RPi5 Hardware", f"Temp: {cpu_temp}°C{pipe}Throttled: {throttled}")
    STYLE.kv("Decision Budget", f"{TIME_BUDGET_MS:.1f} ms/move{pipe}Max Steps: {args.max_steps}/ep")
    if getattr(args, "tick_ms", 0.0) and args.tick_ms > 0:
        pacing = "on" if pacer_enabled_for(args.budget_mode, args.tick_ms) else "off (deterministic mode)"
        STYLE.kv(
            "Tick Protocol",
            f"{args.tick_ms:.1f} ms period{pipe}budget-mode {args.budget_mode}"
            f"{pipe}pacing {pacing}{pipe}T_d {args.decision_deadline_ms:.1f} ms",
        )
    else:
        STYLE.kv("Tick Protocol", f"off{pipe}budget-mode {args.budget_mode}")
    STYLE.kv("Ghost Policy", f"{args.ghost.capitalize()}Ghost{pipe}Ablate: {args.ablate or 'None'}")
    STYLE.kv("Agents", selected)
    STYLE.kv("Layouts", ", ".join(args.layouts))
    STYLE.kv("Protocol", f"{args.episodes} paired episodes/config{pipe}seeds {args.base_seed}..{last_seed}")
    STYLE.kv(
        "Workload",
        f"{total_runs} configs x {args.episodes} eps = {total_eps} games{pipe}GUI {'on' if args.gui else 'off'}",
    )
    print(STYLE.rule())


def print_agent_catalog_table(catalog: dict):
    widths = (4, 32, 22)
    order = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "E1", "E2", "E2T", "E3", "E4", "E5", "E6", "E7", "L1"]
    rows = [(k, catalog[k]) for k in order if k in catalog]
    mech_width = max([len("Search / Decision Mechanism")] + [len(m["search"]) for _, m in rows])
    table_width = 2 + sum(widths) + 3 * len(widths) + mech_width
    sep = STYLE.sep()

    header = (
        "  "
        + sep.join(
            STYLE.paint(_cell(text, w), "bold") for text, w in zip(("Code", "Agent Identifier", "Category"), widths)
        )
        + sep
        + STYLE.paint("Search / Decision Mechanism", "bold")
    )

    STYLE.title("AGENT CATALOG", "Pac-Man Expectimax Research Repository", table_width)
    print(header)
    print(STYLE.rule(table_width, heavy=False))
    for key, meta in rows:
        color = CATEGORY_COLORS.get(meta["category"], "bold")
        print(
            "  "
            + STYLE.paint(_cell(key, widths[0]), "bold", color)
            + sep
            + _cell(meta["id"], widths[1])
            + sep
            + STYLE.paint(_cell(meta["category"], widths[2]), color)
            + sep
            + meta["search"]
        )
    print(STYLE.rule(table_width))
    print(
        "  "
        + STYLE.paint("Usage", "dim")
        + "  python -m experiments.runner --agents E5 --layouts smallClassic --episodes 250 --ablate no_hysteresis\n"
    )


def print_agent_info_banner(
    run_idx: int,
    total_runs: int,
    key: str,
    meta: dict,
    layout_name: str,
    num_episodes: int,
    base_seed: int,
    ghost_type: str,
    max_steps: int,
    use_gui: bool,
):
    lay = load_berkeley_layout(layout_name)
    num_ghosts = lay.getNumGhosts() if lay else "?"
    width, height = (lay.width, lay.height) if lay else ("?", "?")
    num_food = lay.food.count() if lay else "?"
    num_caps = len(lay.capsules) if lay else "?"
    branch_factor = 4 ** (1 + int(num_ghosts)) if isinstance(num_ghosts, int) else "?"
    cells = width * height if isinstance(width, int) else "?"
    pipe = STYLE.sep()
    color = CATEGORY_COLORS.get(meta["category"], "bold")

    STYLE.title(f"RUN {run_idx}/{total_runs}", f"[{key}] {meta['id']}")
    STYLE.kv("Category", STYLE.paint(meta["category"], color))
    STYLE.kv("Role", meta["role"])
    STYLE.kv("Tactical Router", meta["fsm"])
    STYLE.kv("Leaf Evaluator", meta["evaluator"])
    STYLE.kv("Search Engine", meta["search"])
    STYLE.kv("Time Budget", meta["budget"])
    print(STYLE.rule(heavy=False))
    STYLE.kv(
        "Environment",
        f"{layout_name}{pipe}{width}x{height} ({cells} cells){pipe}{num_ghosts} {ghost_type.capitalize()}Ghosts (branching <= {branch_factor})",
    )
    STYLE.kv("Targets", f"{num_food} pellets (+10){pipe}{num_caps} capsules (scared ghost +200)")
    STYLE.kv(
        "Protocol",
        f"{num_episodes} eps{pipe}seeds {base_seed}..{base_seed + num_episodes - 1}{pipe}max_steps={max_steps}{pipe}GUI {'on' if use_gui else 'off'}",
    )
    print(STYLE.rule())


def _empty_metrics() -> dict:
    return {
        "win_pct": 0.0,
        "reward_mean": 0.0,
        "reward_se": 0.0,
        "steps_mean": 0.0,
        "revisit_mean": 0.0,
        "dt_mean": 0.0,
        "violations": 0,
    }


def _make_ghosts(num_ghosts: int, ghost_type: str):
    if ghost_type.lower() == "directional":
        return [ghostAgents.DirectionalGhost(i + 1) for i in range(num_ghosts)]
    return [ghostAgents.RandomGhost(i + 1) for i in range(num_ghosts)]


def run_benchmark(
    agent_factory,
    agent_name: str,
    layout_name: str,
    num_episodes: int = EVAL_EPISODES,
    base_seed: int = 1000,
    ghost_type: str = "random",
    max_steps: int = 3000,
    use_gui: bool = False,
    zoom: float = 1.0,
    frame_time: float = 0.04,
    tick_ms: float = 0.0,
    budget_mode: str = "time",
    decision_deadline_ms: float = DEFAULT_DECISION_DEADLINE_MS,
    trace_out: Path | str | None = None,
    trace_collector: list | None = None,
) -> dict:
    """Runs `num_episodes` seeded games and returns the aggregate summary dict.

    P5 additions: `tick_ms > 0` enables `edge.pacer.TickPacer` on every `getAction`
    (time mode only), `budget_mode="nodes"` switches the agent to a node-budget-only
    search so traces are reproducible, and `trace_out`/`trace_collector` capture the
    per-episode decision trace used by the determinism gate.
    """
    lay = load_berkeley_layout(layout_name)
    if lay is None:
        raise ValueError(f"File '{ENGINE_DIR / 'layouts' / (layout_name + '.lay')}' tidak ditemukan.")

    pacer = None
    if tick_ms > 0:
        pacer = TickPacer(
            period_ms=tick_ms,
            decision_deadline_ms=decision_deadline_ms,
            enabled=pacer_enabled_for(budget_mode, tick_ms),
        )

    logger = TelemetryLogger(
        agent_name, layout_name, ghost_type=ghost_type, budget_mode=budget_mode, tick_ms=tick_ms
    )
    rules = berkeley_pacman.ClassicGameRules(timeout=30)

    all_search_depths = []
    all_search_nodes = []
    total_search_timeouts = 0
    rewards_so_far = []
    steps_so_far = []
    revisits_so_far = []
    dt_means_so_far = []
    wins_so_far = 0
    stalls_so_far = 0
    violations_so_far = 0
    traces = trace_collector if trace_collector is not None else []
    keep_traces = trace_collector is not None or trace_out is not None

    # Warm-up BFS distance cache AND Numba JIT compilation before starting episode timer loop!
    dummy_game = rules.newGame(
        lay, RandomAgent(), [ghostAgents.RandomGhost(1)], textDisplay.NullGraphics(), quiet=True, catchExceptions=False
    )
    get_maze_distance_cache(dummy_game.state)
    warmup_agent = agent_factory()
    if hasattr(warmup_agent, "registerInitialState"):
        warmup_agent.registerInitialState(dummy_game.state)
    if hasattr(warmup_agent, "get_action"):
        warmup_agent.get_action(dummy_game.state)
    if hasattr(warmup_agent, "final"):
        warmup_agent.final(dummy_game.state)

    STYLE.heading("Evaluation")
    bar = ProgressBar(num_episodes)
    if bar.interactive:
        bar.update(0, _empty_metrics())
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
        pac_agent = TimedAgentWrapper(raw_agent, max_steps=max_steps, pacer=pacer)
        ghosts = _make_ghosts(lay.getNumGhosts(), ghost_type)

        game = rules.newGame(lay, pac_agent, ghosts, display, quiet=not use_gui, catchExceptions=False)
        pac_agent.game = game
        game.run()

        tt_hit = float(getattr(raw_agent, "tt_hit_rate", 0.0))

        if pac_agent.search_depths:
            all_search_depths.extend(pac_agent.search_depths)
            all_search_nodes.extend(pac_agent.search_nodes)
            total_search_timeouts += pac_agent.search_timeouts

        steps = len(pac_agent.dt_ms_list)
        score = float(game.state.getScore())
        win = bool(game.state.isWin()) and not pac_agent.stalled
        ep_dt_mean = float(np.mean(pac_agent.dt_ms_list)) if pac_agent.dt_ms_list else 0.0
        traj_metrics = pac_agent.compute_trajectory_metrics(game.state)

        wins_so_far += int(win)
        stalls_so_far += int(pac_agent.stalled)
        violations_so_far += int(pac_agent.violations)
        rewards_so_far.append(score)
        steps_so_far.append(steps)
        revisits_so_far.append(traj_metrics["revisit_ratio"])
        dt_means_so_far.append(ep_dt_mean)

        logger.log_episode(
            ep_id=ep,
            seed=seed,
            cum_reward=score,
            score=int(score),
            win=win,
            steps=steps,
            dt_ms_list=pac_agent.dt_ms_list,
            violations=pac_agent.violations,
            revisit_ratio=traj_metrics["revisit_ratio"],
            unique_ratio=traj_metrics["unique_ratio"],
            stall_steps=traj_metrics["stall_steps"],
            steps_per_pellet=traj_metrics["steps_per_pellet"],
            steps_to_win=steps if win else -1,
            stalled=pac_agent.stalled,
            tick_stats=pac_agent.tick_stats(),
            tt_hit_rate=tt_hit,
        )
        if keep_traces:
            traces.append(pac_agent.trace(seed, win, score))

        done_eps = ep + 1
        r_arr = np.asarray(rewards_so_far, dtype=np.float64)
        bar.update(
            done_eps,
            {
                "win_pct": (wins_so_far / done_eps) * 100.0,
                "reward_mean": float(np.mean(r_arr)),
                "reward_se": float(np.std(r_arr, ddof=1) / np.sqrt(done_eps)) if done_eps > 1 else 0.0,
                "steps_mean": float(np.mean(steps_so_far)),
                "revisit_mean": float(np.mean(revisits_so_far)),
                "dt_mean": float(np.mean(dt_means_so_far)),
                "violations": violations_so_far,
            },
        )

    total_elapsed = time.perf_counter() - t_start_bench
    csv_path = logger.export_csv()
    summary = logger.summary_dict()

    r_all = np.asarray(rewards_so_far, dtype=np.float64)
    total_decisions = int(np.sum(steps_so_far))
    viol_rate_pct = (summary["total_violations"] / max(1, total_decisions)) * 100.0
    pipe = STYLE.sep()
    viol_color = "red" if summary["total_violations"] > 0 else "green"

    STYLE.heading(f"Summary{pipe}{agent_name} on {layout_name} ({ghost_type.capitalize()}Ghost)")
    STYLE.kv(
        "Reward",
        f"{summary['reward_mean']:.2f} {STYLE.pm} {summary['reward_se']:.2f}"
        f"{pipe}median {float(np.median(r_all)):.1f}"
        f"{pipe}range [{float(np.min(r_all)):.0f}, {float(np.max(r_all)):.0f}]",
    )
    STYLE.kv(
        "Outcomes",
        STYLE.paint(
            f"win {summary['win_rate_pct']:.1f}% (95% CI [{summary['win_ci95_low']:.1f}%, {summary['win_ci95_high']:.1f}%])",
            "green",
        )
        + pipe
        + f"loss {summary['death_rate_pct']:.1f}% ({num_episodes - wins_so_far}/{num_episodes})"
        + pipe
        + f"stalled {stalls_so_far}/{num_episodes}",
    )
    STYLE.kv(
        "Trajectory",
        f"{summary['steps_mean']:.1f} steps/ep"
        f"{pipe}steps/win {summary['steps_to_win_mean']:.1f}"
        f"{pipe}steps/pellet {summary['steps_per_pellet_mean']:.2f}",
    )
    STYLE.kv(
        "Oscillation",
        f"revisit(A-B-A) {summary['revisit_ratio_mean']*100:.2f}%"
        f"{pipe}unique cells {summary['unique_ratio_mean']*100:.1f}%"
        f"{pipe}max stall streak {summary['stall_steps_mean']:.1f} steps",
    )
    STYLE.kv(
        "Latency",
        f"mean {summary['dt_mean_ms']:.3f} ms{pipe}p50 {summary['dt_p50_ms']:.3f} ms"
        f"{pipe}p95 {summary['dt_p95_ms']:.3f} ms{pipe}p99 {summary['dt_p99_ms']:.3f} ms{pipe}max {summary['dt_max_ms']:.3f} ms",
    )
    STYLE.kv(
        f"{TIME_BUDGET_MS:.0f}ms Compliance",
        STYLE.paint(
            f"{summary['total_violations']} / {total_decisions:,} violations ({viol_rate_pct:.4f}%)",
            viol_color,
        ),
    )

    if summary.get("ticks_total", 0) > 0:
        overrun_pct = summary["tick_overrun_pct"]
        STYLE.kv(
            "Tick Protocol",
            f"{tick_ms:.1f} ms period{pipe}{summary['ticks_total']:,} ticks"
            f"{pipe}overruns {summary['tick_overruns_total']:,} ({overrun_pct:.3f}%)"
            f"{pipe}lateness p95 {summary['tick_lateness_p95_ms']:.2f} ms",
        )
        STYLE.kv(
            "Decision Latency",
            STYLE.paint(
                f"p95 {summary['decision_latency_p95_ms']:.2f} ms"
                f"{pipe}misses {summary['decision_misses_total']:,} "
                f"(T_d {decision_deadline_ms:.1f} ms)",
                "red" if summary["decision_misses_total"] > 0 else "green",
            ),
        )
    elif tick_ms > 0:
        STYLE.kv(
            "Tick Protocol",
            f"{tick_ms:.1f} ms period{pipe}pacing off (budget-mode {budget_mode}, deterministic)",
        )

    if all_search_depths:
        total_d = len(all_search_depths)
        depth_counts = {d: all_search_depths.count(d) for d in sorted(set(all_search_depths))}
        depth_str = ", ".join(f"d={d}: {cnt} ({(cnt / total_d) * 100:.1f}%)" for d, cnt in depth_counts.items())
        STYLE.kv(
            "Search Telemetry",
            f"{np.mean(all_search_nodes):.1f} nodes/move"
            f"{pipe}budget stops {total_search_timeouts}/{total_d} ({(total_search_timeouts / total_d) * 100:.1f}%)",
        )
        STYLE.kv("Depth Distribution", depth_str)

    STYLE.kv("Wall-Clock", _format_duration(total_elapsed))
    STYLE.kv("Raw & Summary CSV", f"{csv_path}  |  results/summary/{csv_path.name}")
    print(STYLE.rule())

    summary["total_decisions"] = total_decisions
    summary["elapsed_s"] = total_elapsed
    summary["csv_path"] = str(csv_path)
    summary["budget_mode"] = budget_mode
    summary["tick_ms"] = tick_ms
    if trace_out is not None:
        trace_path = Path(trace_out)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent": agent_name,
            "layout": layout_name,
            "ghost_type": ghost_type,
            "budget_mode": budget_mode,
            "tick_ms": tick_ms,
            "base_seed": base_seed,
            "episodes": traces,
        }
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        summary["trace_path"] = str(trace_path)
        STYLE.kv("Decision Trace", str(trace_path))
    return summary


def print_final_comparison_table(all_results: list):
    if not all_results:
        return
    columns = (
        ("Layout", 15, "<"),
        ("Agent ID", 36, "<"),
        ("Eps", 4, ">"),
        (f"Mean Reward {STYLE.pm} SE", 18, ">"),
        ("Win % (95% CI)", 18, ">"),
        ("Revisit", 7, ">"),
        ("Steps/W", 7, ">"),
        ("P95 DT", 8, ">"),
        ("Viol", 5, ">"),
    )
    sep = STYLE.sep()
    table_width = 2 + sum(w for _, w, _ in columns) + 3 * (len(columns) - 1)

    STYLE.title("FINAL SESSION SUMMARY", "Consolidated Experimental Results (Phase P3)", table_width)
    print("  " + sep.join(STYLE.paint(_cell(name, w, a), "bold") for name, w, a in columns))
    print(STYLE.rule(table_width, heavy=False))
    for res in all_results:
        reward = f"{res['reward_mean']:.2f} {STYLE.pm} {res['reward_se']:.2f}"
        win_ci = f"{res['win_rate_pct']:.1f}% [{res['win_ci95_low']:.0f},{res['win_ci95_high']:.0f}]"
        rev_str = f"{res['revisit_ratio_mean']*100:.1f}%"
        stw_str = f"{res['steps_to_win_mean']:.0f}" if res["steps_to_win_mean"] > 0 else "—"
        viol = res["total_violations"]
        cells = [
            _cell(res["layout"], columns[0][1], columns[0][2]),
            _cell(res["agent"], columns[1][1], columns[1][2]),
            _cell(str(res["episodes"]), columns[2][1], columns[2][2]),
            _cell(reward, columns[3][1], columns[3][2]),
            STYLE.paint(_cell(win_ci, columns[4][1], columns[4][2]), "green"),
            _cell(rev_str, columns[5][1], columns[5][2]),
            _cell(stw_str, columns[6][1], columns[6][2]),
            _cell(f"{res['dt_p95_ms']:.2f}ms", columns[7][1], columns[7][2]),
            STYLE.paint(_cell(str(viol), columns[8][1], columns[8][2]), "red" if viol > 0 else "green"),
        ]
        print("  " + sep.join(cells))
    print(STYLE.rule(table_width))
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Unified Custom Benchmark Runner for Pac-Man Expectimax Research"
    )
    parser.add_argument(
        "--list-agents",
        action="store_true",
        help="Tampilkan tabel katalog seluruh kode agen yang tersedia beserta spesifikasinya",
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["E1", "E2", "E3", "E4"],
        help="Pilih satu atau beberapa kode agen (contoh: --agents B3 B4 E1 E4 E5)",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=["smallClassic", "mediumClassic", "originalClassic"],
        choices=AVAILABLE_LAYOUTS,
        help="Pilih satu atau beberapa layout Berkeley Pac-Man",
    )
    parser.add_argument("--episodes", type=int, default=250, help="Jumlah episode (default: 250)")
    parser.add_argument("--base-seed", type=int, default=1000, help="Base random seed (default: 1000)")
    parser.add_argument(
        "--ghost",
        type=str,
        default="random",
        choices=["random", "directional"],
        help="Kebijakan agen hantu CS188: random (RandomGhost) atau directional (DirectionalGhost)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3000,
        help="Batas langkah maksimum per episode sebelum dianggap macet/stalled (default: 3000)",
    )
    parser.add_argument(
        "--ablate",
        nargs="*",
        default=[],
        choices=["no_hysteresis", "no_guard", "no_pocket", "no_horizon", "no_tt", "no_pondering", "no_inference", "no_tuning"],
        help="Flag ablasi komponen (contoh: --ablate no_hysteresis atau --ablate no_guard)",
    )
    parser.add_argument(
        "--weights-path",
        type=str,
        default=None,
        help="Path JSON bobot hasil tuning CMA-ES (P8; default config/tuned_weights.json)",
    )
    parser.add_argument(
        "--tick-ms",
        type=float,
        default=0.0,
        help="Periode tick real-time dalam ms untuk edge.pacer (0 = pacing off; 40 = 25 Hz, konsisten TIME_BUDGET_MS)",
    )
    parser.add_argument(
        "--budget-mode",
        type=str,
        default="time",
        choices=BUDGET_MODES,
        help="time = deadline wall-clock (realistis, non-deterministik); nodes = budget node saja (deterministik, untuk ablasi algoritmik)",
    )
    parser.add_argument(
        "--decision-deadline-ms",
        type=float,
        default=DEFAULT_DECISION_DEADLINE_MS,
        help="Target latensi keputusan Core 0 (T_d) untuk metrik decision-miss (default: 10 ms)",
    )
    parser.add_argument(
        "--trace-out",
        type=str,
        default=None,
        help="Tulis jejak aksi per episode ke JSON (dipakai untuk gate determinisme mode nodes)",
    )
    parser.add_argument("--gui", action="store_true", help="Tampilkan visualisasi GUI Pac-Man")
    args = parser.parse_args()

    if args.tick_ms < 0:
        raise ValueError(f"--tick-ms tidak boleh negatif (diberikan {args.tick_ms})")
    validate_budget_mode(args.agents, args.budget_mode)
    validate_ablation_support(args.agents, args.ablate)

    catalog = get_agent_catalog(
        ablate=tuple(args.ablate),
        budget_mode=args.budget_mode,
        weights_path=args.weights_path,
    )

    if args.list_agents:
        print_agent_catalog_table(catalog)
        return

    for k in args.agents:
        if k not in catalog:
            raise ValueError(f"Kode agen '{k}' tidak dikenali. Pilihan: {list(catalog.keys())}")

    print_session_header(args, catalog)

    if any(k in ("B5", "L1") for k in args.agents):
        from agents.laya_agent import get_laya_router

        STYLE.heading("Model Loading")
        STYLE.kv("Laya AI Router", "pre-loading open-source model into memory")
        get_laya_router()

    all_session_results = []
    total_runs = len(args.layouts) * len(args.agents)
    run_idx = 0

    for layout_name in args.layouts:
        zoom = 0.85 if layout_name in ("originalClassic", "contestClassic") else 1.0
        frame_time = 0.02 if layout_name == "originalClassic" else 0.04
        for agent_key in args.agents:
            run_idx += 1
            meta = catalog[agent_key]
            print_agent_info_banner(
                run_idx,
                total_runs,
                agent_key,
                meta,
                layout_name,
                args.episodes,
                args.base_seed,
                args.ghost,
                args.max_steps,
                args.gui,
            )
            summary = run_benchmark(
                meta["factory"],
                meta["id"],
                layout_name,
                num_episodes=args.episodes,
                base_seed=args.base_seed,
                ghost_type=args.ghost,
                max_steps=args.max_steps,
                use_gui=args.gui,
                zoom=zoom,
                frame_time=frame_time,
                tick_ms=args.tick_ms,
                budget_mode=args.budget_mode,
                decision_deadline_ms=args.decision_deadline_ms,
                trace_out=args.trace_out,
            )
            all_session_results.append(summary)

    print_final_comparison_table(all_session_results)


if __name__ == "__main__":
    main()