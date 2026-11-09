import csv
import numpy as np
from pathlib import Path

class TelemetryLogger:
    __slots__ = ('agent_name', 'layout', 'records')

    def __init__(self, agent_name: str, layout: str):
        self.agent_name = agent_name
        self.layout = layout
        self.records = []

    def log_episode(self, ep_id: int, seed: int, cum_reward: float, score: int,
                    win: bool, steps: int, dt_ms_list: list, violations: int):
        arr = np.asarray(dt_ms_list, dtype=np.float64) if dt_ms_list else np.zeros(1)
        self.records.append((
            ep_id,
            seed,
            round(float(cum_reward), 2),
            int(score),
            int(win),
            int(not win),
            int(steps),
            round(float(np.mean(arr)), 4),
            round(float(np.percentile(arr, 95)), 4),
            round(float(np.max(arr)), 4),
            int(violations)
        ))

    def export_csv(self, out_dir: str = "results") -> Path:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        filepath = Path(out_dir) / f"{self.agent_name}_{self.layout}.csv"
        headers = [
            "episode", "seed", "cum_reward", "score", "win", "death",
            "steps", "dt_mean_ms", "dt_p95_ms", "dt_max_ms", "deadline_violations"
        ]
        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(self.records)
        return filepath

    def summary_dict(self) -> dict:
        data = np.array(self.records, dtype=np.float64)
        n = len(data)
        rewards = data[:, 2]
        return {
            "agent": self.agent_name,
            "layout": self.layout,
            "episodes": n,
            "reward_mean": float(np.mean(rewards)),
            "reward_se": float(np.std(rewards, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            "win_rate_pct": float(np.mean(data[:, 4]) * 100.0),
            "death_rate_pct": float(np.mean(data[:, 5]) * 100.0),
            "steps_mean": float(np.mean(data[:, 6])),
            "dt_mean_ms": float(np.mean(data[:, 7])),
            "dt_p95_ms": float(np.percentile(data[:, 8], 95)),
            "dt_max_ms": float(np.max(data[:, 9])),
            "total_violations": int(np.sum(data[:, 10]))
        }