"""Phase P5: real-time tick pacer arithmetic, budget-mode gating, tick telemetry.

The pacer is a wall-clock protocol, so both the clock and the sleeper are injected:
`tests` drives `edge.pacer.TickPacer` with a `FakeClock`, which makes the schedule,
the overrun accounting and the decision-latency split fully deterministic.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge.pacer import TickPacer  # noqa: E402
from experiments import telemetry  # noqa: E402
from experiments.runner import pacer_enabled_for, validate_budget_mode  # noqa: E402


class FakeClock:
    """Monotonic fake clock advanced only by explicit `sleep()` calls."""

    def __init__(self, start: float = 100.0):
        self.now = float(start)
        self.sleeps = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.now += float(seconds)


def _make_pacer(clock, period_ms=40.0, decision_deadline_ms=10.0, **kwargs):
    # spin_tail_ms=0 keeps the fake clock authoritative (no busy-wait loop).
    return TickPacer(
        period_ms=period_ms,
        spin_tail_ms=0.0,
        decision_deadline_ms=decision_deadline_ms,
        clock=clock,
        sleeper=clock.sleep,
        **kwargs,
    )


def test_pacer_waits_to_fixed_period_and_counts_no_overrun():
    clock = FakeClock()
    pacer = _make_pacer(clock)
    pacer.reset()

    # Tick 1 starts immediately: the schedule is anchored on the first call.
    assert pacer.wait_for_tick() == pytest.approx(0.0)
    pacer.record_decision(clock(), clock() + 0.001)  # 1 ms decision
    clock.now += 0.001

    # Tick 2 must block until t0 + 40 ms, i.e. it pays the remaining 39 ms.
    waited = pacer.wait_for_tick()
    assert waited == pytest.approx(0.0)  # arriving early is not "late"
    assert clock.now == pytest.approx(100.040)

    stats = pacer.stats()
    assert stats["ticks"] == 2
    assert stats["overruns"] == 0
    assert stats["overrun_pct"] == 0.0
    assert stats["tick_duration_mean_ms"] == pytest.approx(40.0)
    assert stats["decision_mean_ms"] == pytest.approx(1.0)


def test_pacer_counts_overrun_when_decision_exceeds_period():
    clock = FakeClock()
    pacer = _make_pacer(clock)
    pacer.reset()

    pacer.wait_for_tick()
    t0 = clock()
    clock.now += 0.050  # 50 ms decision on a 40 ms period -> 10 ms overrun
    pacer.record_decision(t0, clock())

    pacer.wait_for_tick()
    stats = pacer.stats()
    assert stats["ticks"] == 2
    assert stats["overruns"] == 1
    assert stats["overrun_pct"] == pytest.approx(50.0)
    assert stats["lateness_max_ms"] == pytest.approx(10.0)
    assert stats["tick_duration_mean_ms"] == pytest.approx(50.0)


def test_pacer_does_not_accumulate_schedule_error():
    clock = FakeClock()
    pacer = _make_pacer(clock)
    pacer.reset()

    pacer.wait_for_tick()
    t0 = clock()
    clock.now += 0.010  # 10 ms decision, still inside the period
    pacer.record_decision(t0, clock())

    # 30 ms left in the period: the wait must be exactly 30 ms, not 40 ms.
    clock_before = clock.now
    pacer.wait_for_tick()
    assert clock.now - clock_before == pytest.approx(0.030)

    stats = pacer.stats()
    assert stats["overruns"] == 0
    assert stats["tick_duration_mean_ms"] == pytest.approx(40.0)


def test_pacer_resyncs_after_a_stall_longer_than_one_period():
    clock = FakeClock()
    pacer = _make_pacer(clock)
    pacer.reset()

    pacer.wait_for_tick()
    t0 = clock()
    clock.now += 0.250  # 250 ms stall (e.g. OS preemption / GC)
    pacer.record_decision(t0, clock())

    pacer.wait_for_tick()  # resync: no attempt to replay the 6 missed ticks
    assert pacer.stats()["overruns"] == 1

    clock_before = clock.now
    pacer.wait_for_tick()  # next boundary is one period after the stall, not 6 periods
    assert clock.now - clock_before == pytest.approx(0.040)
    assert clock.now == pytest.approx(100.290)

    stats = pacer.stats()
    assert stats["overruns"] == 1
    assert stats["lateness_max_ms"] == pytest.approx(210.0)


def test_pacer_decision_latency_is_separate_from_tick_period():
    clock = FakeClock()
    pacer = _make_pacer(clock, decision_deadline_ms=10.0)
    pacer.reset()

    pacer.wait_for_tick()
    pacer.record_decision(0.0, 0.012)  # 12 ms > T_d = 10 ms
    pacer.record_decision(0.0, 0.004)  # 4 ms, fine

    stats = pacer.stats()
    assert stats["decision_misses"] == 1
    assert stats["decision_miss_pct"] == pytest.approx(50.0)
    assert stats["decision_p95_ms"] == pytest.approx(11.6)
    # A decision miss is not a tick overrun: only one tick has started so far.
    assert stats["overruns"] == 0


def test_pacer_disabled_is_a_noop():
    clock = FakeClock()
    pacer = _make_pacer(clock, enabled=False)
    pacer.reset()

    assert pacer.wait_for_tick() == 0.0
    pacer.record_decision(0.0, 0.5)
    assert clock.sleeps == []
    assert clock.now == pytest.approx(100.0)

    stats = pacer.stats()
    assert stats["enabled"] is False
    assert "ticks" not in stats


@pytest.mark.parametrize(
    "budget_mode,tick_ms,expected",
    [("time", 40.0, True), ("nodes", 40.0, False), ("time", 0.0, False), ("nodes", 0.0, False)],
)
def test_pacer_enabled_only_in_time_mode(budget_mode, tick_ms, expected):
    assert pacer_enabled_for(budget_mode, tick_ms) is expected


def test_validate_budget_mode_rejects_async_agents_in_nodes_mode():
    validate_budget_mode(["E6"], "nodes")  # sync agent: fine
    validate_budget_mode(["E5"], "time")  # time mode: fine
    with pytest.raises(ValueError, match="nodes"):
        validate_budget_mode(["E5"], "nodes")
    with pytest.raises(ValueError, match="budget-mode"):
        validate_budget_mode(["E6"], "gpu")


def test_telemetry_logs_tick_overrun_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(telemetry, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(telemetry, "SUMMARY_DIR", tmp_path / "summary")
    monkeypatch.setattr(telemetry, "get_rpi_hardware_telemetry", lambda: ("N/A", "N/A"))

    logger = telemetry.TelemetryLogger("E6_test", "smallClassic", budget_mode="time", tick_ms=40.0)
    clock = FakeClock()
    pacer = _make_pacer(clock)
    pacer.reset()
    pacer.wait_for_tick()
    t0 = clock()
    clock.now += 0.050
    pacer.record_decision(t0, clock())
    pacer.wait_for_tick()

    logger.log_episode(
        ep_id=0,
        seed=1000,
        cum_reward=1500.0,
        score=1500,
        win=True,
        steps=1,
        dt_ms_list=[50.0],
        violations=0,
        tick_stats=pacer.stats(),
    )
    summary = logger.summary_dict()

    assert summary["budget_mode"] == "time"
    assert summary["tick_ms"] == 40.0
    assert summary["ticks_total"] == 2
    assert summary["tick_overruns_total"] == 1
    assert summary["tick_overrun_pct"] == pytest.approx(50.0)
    # Two ticks -> linear-interpolated p95 of [0.0, 10.0] = 9.5 ms
    assert summary["tick_lateness_p95_ms"] == pytest.approx(9.5)
    assert summary["decision_latency_p95_ms"] == pytest.approx(50.0)
    assert summary["decision_misses_total"] == 1

    raw = logger.export_csv()
    header = raw.read_text(encoding="utf-8").splitlines()[0].split(",")
    for column in ("budget_mode", "tick_ms", "ticks", "tick_overruns", "tick_overrun_pct"):
        assert column in header
