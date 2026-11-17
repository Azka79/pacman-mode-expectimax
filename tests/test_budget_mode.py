"""Phase P5 gate: `--budget-mode nodes` must reproduce a bit-identical decision trace.

Gate P5 (`IMPROVEMENT_PLAN`): "mode `nodes` menghasilkan jejak identik pada dua kali
run dengan seed sama". The E6 search is the deterministic reference agent here; the
asynchronous E5/E7 path needs the P6 barrier protocol before it can make the same
claim (runner.validate_budget_mode refuses it explicitly).

The tests cover three things:
1. two runs with the same seeds produce identical actions, depths, node counts,
   wins, scores and aggregate metrics;
2. the trace is unchanged when the wall clock is replaced by a wildly jittery fake
   clock - proving the decision path never branches on elapsed time in nodes mode;
3. pacing is off in nodes mode (no tick is scheduled), so the trace cannot depend on
   OS scheduling either.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agents.sync_topology_expectimax as sync_module  # noqa: E402
from agents.sync_topology_expectimax import E6SyncTopologyExpectimaxAgent  # noqa: E402
from experiments import telemetry  # noqa: E402
from experiments.runner import get_agent_catalog, run_benchmark  # noqa: E402

NODE_BUDGET = 1200  # small on purpose: the test checks determinism, not strength


@pytest.fixture()
def isolated_results(tmp_path, monkeypatch):
    """Redirects telemetry output to a temp dir so gate data is never clobbered."""
    monkeypatch.setattr(telemetry, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(telemetry, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(telemetry, "SUMMARY_DIR", tmp_path / "summary")
    monkeypatch.setattr(telemetry, "get_rpi_hardware_telemetry", lambda: ("N/A", "N/A"))
    return tmp_path


def _run_nodes_mode(episodes: int = 2, base_seed: int = 1000):
    traces: list = []
    factory = lambda: E6SyncTopologyExpectimaxAgent(  # noqa: E731
        budget_mode="nodes", max_nodes_per_move=NODE_BUDGET
    )
    summary = run_benchmark(
        factory,
        "E6_nodes_trace",
        "smallClassic",
        num_episodes=episodes,
        base_seed=base_seed,
        ghost_type="random",
        max_steps=300,
        budget_mode="nodes",
        tick_ms=0.0,
        trace_collector=traces,
    )
    return summary, traces


class JumpyTimeModule:
    """Fake `time` module whose clock leaps 7 ms on every read."""

    def __init__(self):
        self._now = 0.0

    def perf_counter(self) -> float:
        self._now += 0.007
        return self._now

    def sleep(self, seconds: float) -> None:  # pragma: no cover - defensive
        self._now += float(seconds)


def test_nodes_mode_trace_is_identical_across_two_runs(isolated_results):
    s1, t1 = _run_nodes_mode()
    s2, t2 = _run_nodes_mode()

    assert s1["budget_mode"] == "nodes"
    assert s1["tick_ms"] == 0.0
    assert len(t1) == 2 and len(t2) == 2
    assert t1 == t2, "node-budget mode must be reproducible seed-for-seed"

    # The trace itself must be non-trivial (otherwise equality is vacuous).
    assert sum(len(ep["actions"]) for ep in t1) > 20
    assert all(len(ep["actions"]) == len(ep["nodes"]) for ep in t1)

    # NOTE: `total_violations` is deliberately *not* compared. It counts moves whose
    # measured decision latency exceeded TIME_BUDGET_MS (runner.py: `if dt_ms >
    # TIME_BUDGET_MS: self.violations += 1`), i.e. it is derived from the wall clock and
    # therefore fluctuates with machine load even though the decision path is fully
    # deterministic. The determinism claim under test is carried by `t1 == t2` above
    # (actions, depths, nodes), which is clock-independent.
    for key in ("win_rate_pct", "reward_mean", "steps_mean", "episodes"):
        assert s1[key] == s2[key], key


def test_nodes_mode_ignores_wall_clock(monkeypatch, isolated_results):
    _, baseline = _run_nodes_mode(episodes=1)

    monkeypatch.setattr(sync_module, "time", JumpyTimeModule())
    _, jittered = _run_nodes_mode(episodes=1)

    assert jittered == baseline, "nodes mode must not branch on elapsed wall-clock time"


def test_nodes_mode_disables_pacing(isolated_results):
    summary, _ = _run_nodes_mode(episodes=1)
    assert summary["ticks_total"] == 0
    assert summary["tick_overruns_total"] == 0
    assert summary["tick_overrun_pct"] == 0.0


def test_catalog_forwards_budget_mode():
    assert get_agent_catalog(budget_mode="nodes")["E6"]["factory"]().budget_mode == "nodes"
    assert get_agent_catalog()["E6"]["factory"]().budget_mode == "time"
    assert get_agent_catalog(budget_mode="nodes")["E6"]["budget"].endswith("(budget-mode=nodes)")
