"""B6/B7: classical real-time search baselines (paper limitation vi).

The manuscript limitation "no Alpha-Beta, MCTS, or rule-based agent was evaluated"
is addressed by two *real-time* classical agents that deliberately share the E6
decision substrate (flat CS188 forward model, UnifiedEvaluator, 22 ms / 8500 nodes,
strict full-depth commit) so the comparison isolates the search algorithm:

  * B6 — iterative-deepening Alpha-Beta with joint ghost min nodes;
  * B7 — real-time UCT (c = 1.414) with fast random rollouts.

What these tests lock down:
1. both agents are registered in the runner catalog and accept `--budget-mode
   time|nodes` (and therefore `--tick-ms 40`, which is a runner-level pacer);
2. their decisions are legal CS188 actions;
3. in `nodes` mode the decision trace is bit-identical across runs and does not
   branch on the wall clock (the P5 determinism contract);
4. the new `step_ghosts_random` rollout helper is deterministic given its RNG state
   and never leaves a ghost on a wall cell;
5. a real `--tick-ms 40` run completes with tick telemetry (time mode).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENGINE_DIR = ROOT / "berkeley_engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import layout as berkeley_layout  # noqa: E402
import pacman as berkeley_pacman  # noqa: E402
import ghostAgents  # noqa: E402
import textDisplay  # noqa: E402

import agents.classical_search as classical_module  # noqa: E402
from agents.classical_search import (  # noqa: E402
    B6AlphaBetaAgent,
    B7MCTSRealTimeAgent,
    mcts_rng_seed,
)
from engine.forward_model import (  # noqa: E402
    clone_flat_state,
    encode_berkeley_state,
    njit_rand_next,
    step_ghosts_random,
)
from experiments import telemetry  # noqa: E402
from experiments.runner import (  # noqa: E402
    get_agent_catalog,
    pacer_enabled_for,
    run_benchmark,
    validate_budget_mode,
)

NODE_BUDGET = 400  # deliberately small: these tests check legality/determinism, not strength
MAX_STEPS = 80


@pytest.fixture()
def isolated_results(tmp_path, monkeypatch):
    """Redirects telemetry output so the gate data in results/ is never clobbered."""
    monkeypatch.setattr(telemetry, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(telemetry, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(telemetry, "SUMMARY_DIR", tmp_path / "summary")
    monkeypatch.setattr(telemetry, "get_rpi_hardware_telemetry", lambda: ("N/A", "N/A"))
    return tmp_path


def _make_game(layout_name: str = "smallClassic"):
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    with open(lay_file, "r") as f:
        lay = berkeley_layout.Layout([line.strip() for line in f])
    rules = berkeley_pacman.ClassicGameRules(timeout=30)
    ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]
    return rules.newGame(
        lay, ghostAgents.RandomGhost(0), ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False
    )


class JumpyTimeModule:
    """Fake `time` module whose clock leaps 7 ms on every read (P5 clock test)."""

    def __init__(self):
        self._now = 0.0

    def perf_counter(self) -> float:
        self._now += 0.007
        return self._now


def _run(agent_cls, *, budget_mode="nodes", tick_ms=0.0, max_steps=MAX_STEPS, episodes=1):
    traces: list = []
    factory = lambda: agent_cls(  # noqa: E731
        budget_mode=budget_mode, max_nodes_per_move=NODE_BUDGET
    )
    summary = run_benchmark(
        factory,
        f"{agent_cls.__name__}_test",
        "smallClassic",
        num_episodes=episodes,
        base_seed=1000,
        ghost_type="random",
        max_steps=max_steps,
        budget_mode=budget_mode,
        tick_ms=tick_ms,
        trace_collector=traces,
    )
    return summary, traces


# ---------------------------------------------------------------------------
# 1. Catalog registration + budget/tick protocol
# ---------------------------------------------------------------------------
def test_catalog_registers_b6_b7():
    catalog = get_agent_catalog()
    assert catalog["B6"]["id"] == "B6_AlphaBeta"
    assert catalog["B7"]["id"] == "B7_MCTS_UCT"
    assert catalog["B6"]["category"] == "Classical Real-Time Baseline"
    assert catalog["B7"]["category"] == "Classical Real-Time Baseline"

    for code in ("B6", "B7"):
        assert "UnifiedEvaluator" in catalog[code]["evaluator"]
        assert "8,500 nodes" in catalog[code]["budget"]


def test_catalog_forwards_budget_mode_to_b6_b7():
    nodes_cat = get_agent_catalog(budget_mode="nodes")
    time_cat = get_agent_catalog(budget_mode="time")
    for code in ("B6", "B7"):
        assert nodes_cat[code]["budget"].endswith("(budget-mode=nodes)")
        assert time_cat[code]["budget"].endswith("(budget-mode=time)")
        assert nodes_cat[code]["factory"]().budget_mode == "nodes"
        assert time_cat[code]["factory"]().budget_mode == "time"


def test_classical_baselines_support_both_budget_modes_and_tick_pacing():
    # Synchronous agents, so neither mode is refused (unlike E5).
    validate_budget_mode(["B6"], "nodes")
    validate_budget_mode(["B7"], "nodes")
    validate_budget_mode(["B6", "B7"], "time")
    # tick-ms 40 is honoured by the runner pacer in time mode only (P5 protocol).
    assert pacer_enabled_for("time", 40.0) is True
    assert pacer_enabled_for("nodes", 40.0) is False


def test_agents_reject_unknown_budget_mode():
    with pytest.raises(ValueError):
        B6AlphaBetaAgent(budget_mode="cheap")
    with pytest.raises(ValueError):
        B7MCTSRealTimeAgent(budget_mode="cheap")


# ---------------------------------------------------------------------------
# 2. CS188 legality
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("agent_cls", [B6AlphaBetaAgent, B7MCTSRealTimeAgent])
def test_agents_return_legal_cs188_actions(agent_cls):
    game = _make_game()
    agent = agent_cls(budget_mode="nodes", max_nodes_per_move=NODE_BUDGET)
    agent.registerInitialState(game.state)

    legal = set(game.state.getLegalPacmanActions())
    for _ in range(3):
        action = agent.get_action(game.state)
        assert action in legal, f"{agent_cls.__name__} returned illegal action {action!r}"
        assert agent.nodes_expanded > 0
        assert agent.last_completed_depth >= 1


# ---------------------------------------------------------------------------
# 3. Deterministic rollout helper (used by B7)
# ---------------------------------------------------------------------------
def test_step_ghosts_random_is_deterministic_and_legal():
    game = _make_game()
    base = encode_berkeley_state(game.state)

    s1 = clone_flat_state(base)
    s2 = clone_flat_state(base)
    rng1 = np.array([np.uint64(123456789)], dtype=np.uint64)
    rng2 = np.array([np.uint64(123456789)], dtype=np.uint64)

    step_ghosts_random(s1, rng1)
    step_ghosts_random(s2, rng2)

    assert np.array_equal(s1.ghost_x2, s2.ghost_x2)
    assert np.array_equal(s1.ghost_y2, s2.ghost_y2)
    assert np.array_equal(s1.ghost_dir, s2.ghost_dir)
    assert int(rng1[0]) == int(rng2[0])
    assert int(rng1[0]) != 123456789  # the generator actually advanced

    # Ghosts must stay on walkable cells (doubled coords are even after a full move).
    lay = s1.layout
    for g_i in range(s1.num_ghosts):
        cx = int(s1.ghost_x2[g_i]) >> 1
        cy = int(s1.ghost_y2[g_i]) >> 1
        assert lay.cell_to_idx[cx, cy] >= 0

    # Different seeds must (at least sometimes) diverge, otherwise the rollout is a
    # constant policy and the "random rollout" claim would be vacuous. At the initial
    # state both ghosts sit in one-exit corridors, so walk a few plies to reach a
    # junction before comparing streams.
    def track(seed: int, steps: int = 12):
        s = clone_flat_state(base)
        rng = np.array([np.uint64(seed)], dtype=np.uint64)
        out = []
        for _ in range(steps):
            step_ghosts_random(s, rng)
            out.append((tuple(int(v) for v in s.ghost_x2), tuple(int(v) for v in s.ghost_y2)))
            for g_i in range(s.num_ghosts):
                assert lay.cell_to_idx[int(s.ghost_x2[g_i]) >> 1, int(s.ghost_y2[g_i]) >> 1] >= 0
        return out

    assert track(7) != track(999)


def test_rand_next_never_stalls_at_zero():
    state = np.array([np.uint64(0x9E3779B97F4A7C15)], dtype=np.uint64)
    seen = {int(njit_rand_next(state)) for _ in range(32)}
    assert len(seen) == 32  # a stuck/looping generator would collapse this set


def test_mcts_seed_depends_only_on_state():
    game = _make_game()
    flat = encode_berkeley_state(game.state)
    cloned = clone_flat_state(flat)
    assert mcts_rng_seed(flat) == mcts_rng_seed(cloned)
    cloned.pac_cell = (cloned.pac_cell + 1) % cloned.layout.num_cells
    assert mcts_rng_seed(flat) != mcts_rng_seed(cloned)


# ---------------------------------------------------------------------------
# 4. P5 determinism gate: identical traces in `nodes` mode, clock-independent
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("agent_cls", [B6AlphaBetaAgent, B7MCTSRealTimeAgent])
def test_nodes_mode_trace_is_reproducible_and_clock_independent(monkeypatch, isolated_results, agent_cls):
    summary1, trace1 = _run(agent_cls)
    monkeypatch.setattr(classical_module, "time", JumpyTimeModule())
    summary2, trace2 = _run(agent_cls)

    assert summary1["budget_mode"] == "nodes"
    assert trace1 == trace2, "node-budget mode must not branch on wall-clock time"
    assert len(trace1) == 1
    assert len(trace1[0]["actions"]) > 5, "trace equality would be vacuous otherwise"
    assert len(trace1[0]["actions"]) == len(trace1[0]["nodes"])
    for key in ("win_rate_pct", "reward_mean", "steps_mean", "episodes"):
        assert summary1[key] == summary2[key], key


@pytest.mark.parametrize("agent_cls", [B6AlphaBetaAgent, B7MCTSRealTimeAgent])
def test_nodes_mode_respects_shared_node_budget(isolated_results, agent_cls):
    summary, traces = _run(agent_cls, max_steps=40)
    nodes = [n for ep in traces for n in ep["nodes"]]
    assert nodes, "agents must report nodes_expanded telemetry"
    # B7 charges tree nodes + rollout plies and is capped exactly. B6 charges a
    # guaranteed depth-1 pass (bounded by 4 actions x ghost fan-out) and floors each
    # deepening attempt at 200 nodes, mirroring E6; the small slack covers that floor.
    assert max(nodes) <= NODE_BUDGET + 200
    # Pacing is a wall-clock protocol: off in nodes mode (P5).
    assert summary["ticks_total"] == 0


# ---------------------------------------------------------------------------
# 5. Real-time tick protocol (time mode, --tick-ms 40)
# ---------------------------------------------------------------------------
def test_b6_runs_under_tick_pacing(isolated_results):
    summary, traces = _run(
        B6AlphaBetaAgent, budget_mode="time", tick_ms=40.0, max_steps=30
    )
    assert summary["budget_mode"] == "time"
    assert summary["tick_ms"] == 40.0
    assert summary["ticks_total"] > 0
    # Only the *documented* tick overrun counter is checked; decision latency itself
    # is machine-load dependent and is reported separately (P5).
    assert summary["tick_overrun_pct"] >= 0.0
    assert sum(len(ep["actions"]) for ep in traces) > 0
