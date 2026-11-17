"""Fixed-period real-time tick pacer (Phase P5, `edge/pacer.py`).

The CS188 game loop is turn-based and never idles: `NullGraphics` imposes no delay
between two `getAction` calls, so an asynchronous worker would get no wall-clock time
to work with (IMPROVEMENT_PLAN, D12). The pacer forces every Core-0 decision to start
on a fixed grid of period `T` (default 40 ms = 25 Hz, matching `TIME_BUDGET_MS`):
coarse `sleep` first, then a short spin-wait for the last `spin_tail_ms` so the tick
boundary is hit with sub-millisecond precision.

Two metrics are deliberately kept apart (plan P5):

* **decision latency** - how long Core 0's own `get_action` takes (target `T_d`,
  e.g. 10 ms);
* **tick duration** - time between consecutive tick starts (target `T`). A tick that
  starts later than its schedule is an *overrun*, which is what Gate P5 measures
  (`overrun < 1%`).

Determinism note: pacing is a *wall-clock* protocol, so it is disabled under
`--budget-mode nodes`. In that mode the node budget alone defines the search extent,
which makes two runs with the same seed produce identical traces
(`tests/test_pacer.py` verifies both the pacer arithmetic and that determinism).
"""

import time

DEFAULT_PERIOD_MS = 40.0
DEFAULT_SPIN_TAIL_MS = 0.5
DEFAULT_DECISION_DEADLINE_MS = 10.0


def _percentile(values, q: float) -> float:
    """`np.percentile`-compatible linear interpolation without a numpy dependency."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


class TickPacer:
    """Schedules `get_action` calls on a fixed period and records overruns.

    Parameters
    ----------
    period_ms:
        Tick period `T` in milliseconds. `<= 0` disables pacing entirely.
    spin_tail_ms:
        Length of the busy-wait tail used after the coarse sleep. Keep it well below
        one OS scheduler quantum (~1-15 ms); 0.5 ms is the plan default.
    decision_deadline_ms:
        Target for Core 0's own decision latency `T_d`. Exceeding it is counted as a
        *decision miss* (a latency metric, not a tick overrun).
    enabled:
        Master switch. Forced off under `--budget-mode nodes`.
    clock / sleeper:
        Injection points for deterministic unit tests.
    overrun_tolerance_ms:
        Scheduling slop accepted before a late tick start counts as an overrun. The
        default of 0 ms keeps the gate strict (`overrun < 1%`).
    """

    __slots__ = (
        "period_s",
        "spin_tail_s",
        "decision_deadline_s",
        "overrun_tolerance_s",
        "enabled",
        "_clock",
        "_sleep",
        "_next_tick",
        "_tick_starts",
        "_lateness_ms",
        "_decision_ms",
        "_overruns",
        "_decision_misses",
    )

    def __init__(
        self,
        period_ms: float = DEFAULT_PERIOD_MS,
        spin_tail_ms: float = DEFAULT_SPIN_TAIL_MS,
        decision_deadline_ms: float = DEFAULT_DECISION_DEADLINE_MS,
        enabled: bool = True,
        clock=time.perf_counter,
        sleeper=time.sleep,
        overrun_tolerance_ms: float = 0.0,
    ):
        self.period_s = max(0.0, float(period_ms)) / 1000.0
        self.spin_tail_s = max(0.0, float(spin_tail_ms)) / 1000.0
        self.decision_deadline_s = max(0.0, float(decision_deadline_ms)) / 1000.0
        self.overrun_tolerance_s = max(0.0, float(overrun_tolerance_ms)) / 1000.0
        self.enabled = bool(enabled) and self.period_s > 0.0
        self._clock = clock
        self._sleep = sleeper
        self._next_tick = None
        self._tick_starts = []
        self._lateness_ms = []
        self._decision_ms = []
        self._overruns = 0
        self._decision_misses = 0

    # ------------------------------------------------------------------ lifecycle

    def reset(self) -> None:
        """Clears the schedule and all measurements; call once per episode."""
        self._next_tick = None
        self._tick_starts = []
        self._lateness_ms = []
        self._decision_ms = []
        self._overruns = 0
        self._decision_misses = 0

    # --------------------------------------------------------------------- waiting

    def _sleep_until(self, target: float) -> None:
        """Coarse sleep up to `target - spin_tail`, then busy-wait the remainder."""
        remaining = target - self._clock()
        if remaining <= 0.0:
            return
        tail = min(self.spin_tail_s, remaining)
        coarse = remaining - tail
        if coarse > 0.0:
            self._sleep(coarse)
        while self._clock() < target:
            pass

    def wait_for_tick(self) -> float:
        """Blocks until the next tick boundary and returns the paid wait in ms.

        The first call after `reset()` starts the schedule immediately (no overrun).
        A later call that arrives after its scheduled start is recorded as an
        overrun; the schedule is then advanced by exactly one period so errors never
        accumulate.
        """
        if not self.enabled:
            return 0.0

        now = self._clock()
        if self._next_tick is None:
            self._next_tick = now

        scheduled = self._next_tick
        late = now - scheduled
        if late > self.overrun_tolerance_s:
            self._overruns += 1
            self._lateness_ms.append(late * 1000.0)
        else:
            self._lateness_ms.append(0.0)

        if now < scheduled:
            self._sleep_until(scheduled)

        start = self._clock()
        self._tick_starts.append(start)
        if late > self.period_s:
            # One stall longer than a whole period: resynchronise instead of burning
            # through a backlog of already-missed ticks.
            self._next_tick = start + self.period_s
        else:
            self._next_tick = scheduled + self.period_s
        return max(0.0, late) * 1000.0

    # ------------------------------------------------------------------ decisions

    def record_decision(self, t_start: float, t_end: float | None = None) -> float:
        """Records one Core-0 decision latency and returns it in milliseconds."""
        end = self._clock() if t_end is None else float(t_end)
        latency_ms = (end - float(t_start)) * 1000.0
        if not self.enabled:
            return latency_ms
        self._decision_ms.append(latency_ms)
        if latency_ms > self.decision_deadline_s * 1000.0:
            self._decision_misses += 1
        return latency_ms

    # -------------------------------------------------------------------- reporting

    def _durations_ms(self) -> list:
        starts = self._tick_starts
        return [(starts[i] - starts[i - 1]) * 1000.0 for i in range(1, len(starts))]

    def stats(self) -> dict:
        """Per-episode tick statistics (all keys are telemetry column names)."""
        period_ms = self.period_s * 1000.0
        if not self.enabled:
            return {"enabled": False, "period_ms": period_ms}

        ticks = len(self._tick_starts)
        durations = self._durations_ms()
        decisions = self._decision_ms
        return {
            "enabled": True,
            "period_ms": period_ms,
            "decision_deadline_ms": self.decision_deadline_s * 1000.0,
            "ticks": ticks,
            "overruns": self._overruns,
            "overrun_pct": (self._overruns / ticks * 100.0) if ticks else 0.0,
            "lateness_mean_ms": (sum(self._lateness_ms) / ticks) if ticks else 0.0,
            "lateness_p95_ms": _percentile(self._lateness_ms, 95.0),
            "lateness_max_ms": max(self._lateness_ms) if self._lateness_ms else 0.0,
            "tick_duration_mean_ms": (sum(durations) / len(durations)) if durations else 0.0,
            "tick_duration_p95_ms": _percentile(durations, 95.0),
            "tick_duration_max_ms": max(durations) if durations else 0.0,
            "decision_mean_ms": (sum(decisions) / len(decisions)) if decisions else 0.0,
            "decision_p95_ms": _percentile(decisions, 95.0),
            "decision_max_ms": max(decisions) if decisions else 0.0,
            "decision_misses": self._decision_misses,
            "decision_miss_pct": (self._decision_misses / len(decisions) * 100.0) if decisions else 0.0,
        }
