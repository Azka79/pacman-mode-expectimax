"""Telemetry Logger with Oscillation, Stall, and Hardware Provenance Metrics (Phase P0)."""

import csv
import subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RAW_DIR = RESULTS_DIR / "raw"
SUMMARY_DIR = RESULTS_DIR / "summary"


def get_git_provenance() -> str:
    """Returns git commit hash and dirty status via `git describe --always --dirty`."""
    try:
        out = subprocess.check_output(
            ["git", "describe", "--always", "--dirty"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out if out else "unknown"
    except Exception:
        return "unknown"


def get_rpi_hardware_telemetry() -> tuple[str, str]:
    """Reads CPU temperature and throttling flags on Raspberry Pi via vcgencmd."""
    cpu_temp = "N/A"
    throttled = "N/A"
    try:
        t_out = subprocess.check_output(
            ["vcgencmd", "measure_temp"], stderr=subprocess.DEVNULL, text=True, timeout=1.0
        ).strip()
        # Format: temp=54.2'C -> 54.2
        if "=" in t_out:
            cpu_temp = t_out.split("=")[1].replace("'C", "").strip()
    except Exception:
        pass

    try:
        th_out = subprocess.check_output(
            ["vcgencmd", "get_throttled"], stderr=subprocess.DEVNULL, text=True, timeout=1.0
        ).strip()
        if "=" in th_out:
            throttled = th_out.split("=")[1].strip()
    except Exception:
        pass

    return cpu_temp, throttled


def wilson_ci_95(wins: int, n: int) -> tuple[float, float]:
    """Computes 95% Wilson score confidence interval (in percentage 0..100)."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return float(low), float(high)


class TelemetryLogger:
    """Logs episode-level raw trajectories to results/raw/ and aggregated summaries to results/summary/."""

    def __init__(
        self,
        agent_name: str,
        layout_name: str,
        ghost_type: str = "random",
        budget_mode: str = "time",
        tick_ms: float = 0.0,
    ):
        self.agent_name = agent_name
        self.layout_name = layout_name
        self.ghost_type = ghost_type.lower()
        self.budget_mode = budget_mode
        self.tick_ms = float(tick_ms)
        self.git_hash = get_git_provenance()
        self.records: list[dict] = []

        RAW_DIR.mkdir(parents=True, exist_ok=True)
        SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    def log_episode(
        self,
        ep_id: int,
        seed: int,
        cum_reward: float,
        score: int,
        win: bool,
        steps: int,
        dt_ms_list: list[float],
        violations: int,
        revisit_ratio: float = 0.0,
        unique_ratio: float = 1.0,
        stall_steps: int = 0,
        steps_per_pellet: float = 0.0,
        steps_to_win: int = -1,
        stalled: bool = False,
        tick_stats: dict | None = None,
        tt_hit_rate: float = 0.0,
    ) -> None:
        """Records one episode.

        `tick_stats` is the `edge.pacer.TickPacer.stats()` payload for the episode
        (Plan P5 telemetry: tick overrun, tick duration, decision latency). When
        pacing is off it is None/`{"enabled": False}` and every tick column is 0.
        """
        tick = tick_stats or {}
        if dt_ms_list:
            arr = np.asarray(dt_ms_list, dtype=np.float64)
            dt_mean = float(np.mean(arr))
            dt_p50 = float(np.percentile(arr, 50))
            dt_p95 = float(np.percentile(arr, 95))
            dt_p99 = float(np.percentile(arr, 99))
            dt_max = float(np.max(arr))
        else:
            dt_mean = dt_p50 = dt_p95 = dt_p99 = dt_max = 0.0

        cpu_temp, throttled = get_rpi_hardware_telemetry()

        self.records.append(
            {
                "ep_id": ep_id,
                "seed": seed,
                "agent": self.agent_name,
                "layout": self.layout_name,
                "ghost_type": self.ghost_type,
                "git_hash": self.git_hash,
                "cum_reward": round(float(cum_reward), 2),
                "score": int(score),
                "win": int(bool(win)),
                "stalled": int(bool(stalled)),
                "steps": int(steps),
                "steps_to_win": int(steps_to_win) if win and steps_to_win > 0 else -1,
                "steps_per_pellet": round(float(steps_per_pellet), 4),
                "revisit_ratio": round(float(revisit_ratio), 4),
                "unique_ratio": round(float(unique_ratio), 4),
                "stall_steps": int(stall_steps),
                "dt_mean_ms": round(dt_mean, 4),
                "dt_p50_ms": round(dt_p50, 4),
                "dt_p95_ms": round(dt_p95, 4),
                "dt_p99_ms": round(dt_p99, 4),
                "dt_max_ms": round(dt_max, 4),
                "violations": int(violations),
                "budget_mode": self.budget_mode,
                "tick_ms": round(self.tick_ms, 3),
                "ticks": int(tick.get("ticks", 0)),
                "tick_overruns": int(tick.get("overruns", 0)),
                "tick_overrun_pct": round(float(tick.get("overrun_pct", 0.0)), 4),
                "tick_lateness_p95_ms": round(float(tick.get("lateness_p95_ms", 0.0)), 4),
                "tick_lateness_max_ms": round(float(tick.get("lateness_max_ms", 0.0)), 4),
                "tick_duration_p95_ms": round(float(tick.get("tick_duration_p95_ms", 0.0)), 4),
                "tick_duration_max_ms": round(float(tick.get("tick_duration_max_ms", 0.0)), 4),
                "decision_latency_mean_ms": round(float(tick.get("decision_mean_ms", 0.0)), 4),
                "decision_latency_p95_ms": round(float(tick.get("decision_p95_ms", 0.0)), 4),
                "decision_latency_max_ms": round(float(tick.get("decision_max_ms", 0.0)), 4),
                "decision_misses": int(tick.get("decision_misses", 0)),
                "tt_hit_rate": round(float(tt_hit_rate), 4),
                "cpu_temp": cpu_temp,
                "throttled": throttled,
            }
        )

    def export_csv(self) -> Path:
        """Writes raw episode CSV to results/raw/ (and legacy results/) and updates results/summary/."""
        suffix = "" if self.ghost_type == "random" else f"_{self.ghost_type}"
        filename = f"{self.agent_name}_{self.layout_name}{suffix}.csv"
        raw_path = RAW_DIR / filename
        legacy_path = RESULTS_DIR / filename

        if not self.records:
            return raw_path

        fieldnames = list(self.records[0].keys())
        for target_path in (raw_path, legacy_path):
            with open(target_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.records)

        # Export 1-row summary CSV to results/summary/ (tracked in git)
        summary = self.summary_dict()
        summary_path = SUMMARY_DIR / filename
        sum_fields = list(summary.keys())
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=sum_fields)
            writer.writeheader()
            writer.writerow(summary)

        return raw_path

    def summary_dict(self) -> dict:
        n = len(self.records)
        if n == 0:
            return {}

        rewards = np.asarray([r["cum_reward"] for r in self.records], dtype=np.float64)
        wins = np.asarray([r["win"] for r in self.records], dtype=np.int32)
        stalls = np.asarray([r["stalled"] for r in self.records], dtype=np.int32)
        steps = np.asarray([r["steps"] for r in self.records], dtype=np.float64)
        win_steps = [r["steps_to_win"] for r in self.records if r["win"] == 1 and r["steps_to_win"] > 0]
        spp = np.asarray([r["steps_per_pellet"] for r in self.records], dtype=np.float64)
        revisit = np.asarray([r["revisit_ratio"] for r in self.records], dtype=np.float64)
        unique = np.asarray([r["unique_ratio"] for r in self.records], dtype=np.float64)
        stall_s = np.asarray([r["stall_steps"] for r in self.records], dtype=np.float64)

        dt_mean = np.asarray([r["dt_mean_ms"] for r in self.records], dtype=np.float64)
        dt_p50 = np.asarray([r["dt_p50_ms"] for r in self.records], dtype=np.float64)
        dt_p95 = np.asarray([r["dt_p95_ms"] for r in self.records], dtype=np.float64)
        dt_p99 = np.asarray([r["dt_p99_ms"] for r in self.records], dtype=np.float64)
        dt_max = np.asarray([r["dt_max_ms"] for r in self.records], dtype=np.float64)
        viols = np.asarray([r["violations"] for r in self.records], dtype=np.int32)

        ticks = np.asarray([r["ticks"] for r in self.records], dtype=np.int64)
        tick_overruns = np.asarray([r["tick_overruns"] for r in self.records], dtype=np.int64)
        tick_dur_p95 = np.asarray([r["tick_duration_p95_ms"] for r in self.records], dtype=np.float64)
        tick_late_p95 = np.asarray([r["tick_lateness_p95_ms"] for r in self.records], dtype=np.float64)
        decision_p95 = np.asarray([r["decision_latency_p95_ms"] for r in self.records], dtype=np.float64)
        decision_misses = np.asarray([r["decision_misses"] for r in self.records], dtype=np.int64)
        tt_hits = np.asarray([r["tt_hit_rate"] for r in self.records], dtype=np.float64)
        ticks_total = int(np.sum(ticks))
        overruns_total = int(np.sum(tick_overruns))
        decision_miss_total = int(np.sum(decision_misses))

        win_count = int(np.sum(wins))
        ci_low, ci_high = wilson_ci_95(win_count, n)
        cpu_temp, throttled = get_rpi_hardware_telemetry()

        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "git_hash": self.git_hash,
            "agent": self.agent_name,
            "layout": self.layout_name,
            "ghost_type": self.ghost_type,
            "episodes": n,
            "win_rate_pct": round((win_count / n) * 100.0, 2),
            "win_ci95_low": round(ci_low, 2),
            "win_ci95_high": round(ci_high, 2),
            "death_rate_pct": round(((n - win_count) / n) * 100.0, 2),
            "stall_rate_pct": round((int(np.sum(stalls)) / n) * 100.0, 2),
            "reward_mean": round(float(np.mean(rewards)), 2),
            "reward_se": round(float(np.std(rewards, ddof=1) / np.sqrt(n)) if n > 1 else 0.0, 2),
            "reward_median": round(float(np.median(rewards)), 2),
            "steps_mean": round(float(np.mean(steps)), 2),
            "steps_to_win_mean": round(float(np.mean(win_steps)), 2) if win_steps else -1.0,
            "steps_per_pellet_mean": round(float(np.mean(spp)), 3),
            "revisit_ratio_mean": round(float(np.mean(revisit)), 4),
            "unique_ratio_mean": round(float(np.mean(unique)), 4),
            "stall_steps_mean": round(float(np.mean(stall_s)), 2),
            "dt_mean_ms": round(float(np.mean(dt_mean)), 3),
            "dt_p50_ms": round(float(np.median(dt_p50)), 3),
            "dt_p95_ms": round(float(np.percentile(dt_p95, 95)), 3),
            "dt_p99_ms": round(float(np.percentile(dt_p99, 99)), 3),
            "dt_max_ms": round(float(np.max(dt_max)), 3),
            "total_violations": int(np.sum(viols)),
            "budget_mode": self.budget_mode,
            "tick_ms": round(self.tick_ms, 3),
            "ticks_total": ticks_total,
            "tick_overruns_total": overruns_total,
            "tick_overrun_pct": round((overruns_total / ticks_total) * 100.0, 4) if ticks_total else 0.0,
            "tick_lateness_p95_ms": round(float(np.percentile(tick_late_p95, 95)), 3),
            "tick_duration_p95_ms": round(float(np.percentile(tick_dur_p95, 95)), 3),
            "decision_latency_p95_ms": round(float(np.percentile(decision_p95, 95)), 3),
            "decision_misses_total": decision_miss_total,
            "tt_hit_rate_mean": round(float(np.mean(tt_hits)), 4),
            "cpu_temp": cpu_temp,
            "throttled": throttled,
        }