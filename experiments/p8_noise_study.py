"""Repeatability study for the P8 objective `J` (noise floor + paired re-check).

The P8 sweep reported a best-so-far `J` of 0.9401 for the tuned vector, but
re-measuring that same vector at the end of the run gave 0.9293.  The identity
start was 0.9317.  A spread that large means the sweep's "gain" is not
distinguishable from measurement noise, and the objective is dominated by
`dt_mean_ms`, which depends on machine load.

This script repeats the measurement of both arms on the *same* seeds and reports

  * the within-arm spread (the **noise floor** of `J`, `dt_mean_ms`, revisit), and
  * the **paired** tuned-minus-identity delta with a 95% CI and a paired t-test,

per layout, so the P8 record can state a resolution explicitly instead of quoting
a single lucky number.

Important scope note (do not over-read the result): repeats resample *machine
noise* (scheduler jitter, cache state), not seeds.  Every repetition plays the
same seed block, so this instrument answers "is the tuned vector repeatably
better on this machine?" — it does **not** estimate seed-to-seed generalisation.
For that, the P9 held-out benchmark (seeds 1000+) is required.

Usage:
    python -m experiments.p8_noise_study --repeats 10
    python -m experiments.p8_noise_study --layouts originalClassic mediumClassic --repeats 5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.tune_cmaes import parse_seed_spec, run_episodes, score_metrics
from evaluator.tuned_weights import DEFAULT_WEIGHTS, load_tuned_weights

try:  # scipy is present in the project env; degrade gracefully if not.
    from scipy import stats as _sp_stats
except ImportError:  # pragma: no cover - exercised only on a stripped env
    _sp_stats = None


def measure(vector, seeds, layout, ghost_type, budget_mode):
    metrics = run_episodes(
        vector,
        layout=layout,
        seeds=seeds,
        ghost_type=ghost_type,
        budget_mode=budget_mode,
    )
    return score_metrics(metrics), metrics


def _stdev(values) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def paired_stats(deltas: list[float]) -> dict:
    """Paired summary of `tuned - identity` repetition deltas.

    `deltas` holds one value per repetition, so `n == repeats`.  A paired t-test
    over these answers "does the tuned arm repeatably differ from identity on this
    machine?", which is the only question a noise study can answer.
    """
    n = len(deltas)
    mean = statistics.fmean(deltas) if n else 0.0
    sd = _stdev(deltas)
    out = {
        "n": n,
        "delta_mean": mean,
        "delta_stdev": sd,
        "ci95_low": float("nan"),
        "ci95_high": float("nan"),
        "t_stat": float("nan"),
        "p_ttest": 1.0,
        "significant": False,
        # True when the statistic cannot be tested: zero variance means the value is
        # deterministic across repeats, so a t-test has no sampling error to divide by.
        # This happens for `revisit`, which depends only on the seed (the agent's path
        # is identical every repetition), so a constant non-zero difference is a
        # deterministic fact, not evidence of a tuning effect.
        "degenerate": False,
    }
    if n < 2:
        return out
    if sd == 0.0:
        out["degenerate"] = True
        out["p_ttest"] = 1.0
        out["significant"] = False
        return out
    se = sd / math.sqrt(n)
    # Two-sided 95% CI via the Student-t quantile when scipy is available.
    if _sp_stats is not None:
        crit = float(_sp_stats.t.ppf(0.975, df=n - 1))
    else:  # pragma: no cover - normal approximation fallback
        crit = 1.959963984540054
    out["ci95_low"] = mean - crit * se
    out["ci95_high"] = mean + crit * se
    if se > 0.0:
        out["t_stat"] = mean / se
        if _sp_stats is not None:
            out["p_ttest"] = float(_sp_stats.ttest_1samp(deltas, 0.0).pvalue)
        else:  # pragma: no cover
            out["p_ttest"] = math.erfc(abs(out["t_stat"]) / math.sqrt(2.0))
    out["significant"] = bool(out["p_ttest"] < 0.05)
    return out


def summarise_arm(records: dict) -> dict:
    return {
        "J_mean": statistics.fmean(records["J"]),
        "J_stdev": _stdev(records["J"]),
        "J_min": min(records["J"]),
        "J_max": max(records["J"]),
        "dt_mean": statistics.fmean(records["dt"]),
        "dt_stdev": _stdev(records["dt"]),
        "dt_min": min(records["dt"]),
        "dt_max": max(records["dt"]),
        "revisit_mean": statistics.fmean(records["revisit"]),
        "win_mean": statistics.fmean(records["win"]),
        "J_runs": list(records["J"]),
        "dt_runs": list(records["dt"]),
        "revisit_runs": list(records["revisit"]),
        "win_runs": list(records["win"]),
    }


def run_layout(arms: dict, seeds, layout, ghost_type, budget_mode, repeats, label="") -> dict:
    """Plays both arms on identical seeds, `repeats` times, and compares them."""
    records = {name: {"J": [], "dt": [], "revisit": [], "win": []} for name in arms}

    for rep in range(repeats):
        for name, vec in arms.items():
            J, m = measure(vec, seeds, layout, ghost_type, budget_mode)
            records[name]["J"].append(J)
            records[name]["dt"].append(m["dt_mean_ms"])
            records[name]["revisit"].append(m["revisit_ratio"])
            records[name]["win"].append(m["win_rate"])
            print(
                f"{label}rep {rep + 1}/{repeats} {name:>8}: "
                f"J={J:+.4f} dt={m['dt_mean_ms']:6.2f}ms "
                f"revisit={m['revisit_ratio']:.4f} win={m['win_rate']:.2f}",
                flush=True,
            )

    summary = {name: summarise_arm(rec) for name, rec in records.items()}
    d_J = [t - i for t, i in zip(records["tuned"]["J"], records["identity"]["J"])]
    d_dt = [t - i for t, i in zip(records["tuned"]["dt"], records["identity"]["dt"])]
    d_rev = [t - i for t, i in zip(records["tuned"]["revisit"], records["identity"]["revisit"])]

    return {
        "layout": layout,
        "ghost_type": ghost_type,
        "budget_mode": budget_mode,
        "repeats": repeats,
        "train_seeds": [seeds[0], seeds[-1]],
        "n_seeds": len(seeds),
        "arms": summary,
        "paired": {
            "delta_J": paired_stats(d_J),
            "delta_dt": paired_stats(d_dt),
            "delta_revisit": paired_stats(d_rev),
            "win_disagreements": sum(
                1 for t, i in zip(records["tuned"]["win"], records["identity"]["win"]) if t != i
            ),
        },
        # Resolution of the instrument: the pooled within-arm stdev of `J`.
        "noise_floor_J": max(summary["identity"]["J_stdev"], summary["tuned"]["J_stdev"]),
    }


def _print_layout(result: dict, label: str = "") -> None:
    a = result["arms"]["identity"]
    b = result["arms"]["tuned"]
    p = result["paired"]
    dJ, ddt = p["delta_J"], p["delta_dt"]
    print(f"\n=== {label}{result['layout']} | {result['ghost_type']}Ghost | "
          f"{result['n_seeds']} seeds x {result['repeats']} repeats ===")
    print(f"{'arm':>8}: {'J mean +/- sd':>18} | {'J range':>17} | {'dt mean +/- sd':>18} | {'dt range':>16} | win")
    for name, s in (("identity", a), ("tuned", b)):
        print(
            f"{name:>8}: {s['J_mean']:+.4f} +/- {s['J_stdev']:.4f} | "
            f"{s['J_min']:+.4f}..{s['J_max']:+.4f} | "
            f"{s['dt_mean']:6.2f} +/- {s['dt_stdev']:5.2f} ms | "
            f"{s['dt_min']:5.2f}..{s['dt_max']:5.2f} ms | {s['win_mean']:.2f}"
        )
    print(
        f"paired delta(tuned-identity): J {dJ['delta_mean']:+.4f} "
        f"[95% CI {dJ['ci95_low']:+.4f}, {dJ['ci95_high']:+.4f}] "
        f"p={dJ['p_ttest']:.4f} {'SIGNIFICANT' if dJ['significant'] else 'not significant'}"
    )
    print(
        f"                              dt {ddt['delta_mean']:+.3f} ms "
        f"[95% CI {ddt['ci95_low']:+.3f}, {ddt['ci95_high']:+.3f}] p={ddt['p_ttest']:.4f}"
    )
    print(f"noise floor (pooled within-arm J sd) = {result['noise_floor_J']:.4f}; "
          f"win disagreements = {p['win_disagreements']}/{result['repeats']}")


def _finite(value):
    """Replaces non-finite floats with None so the JSON stays standards-compliant."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-path", default="results/logs/p8_tuned_originalClassic.json")
    ap.add_argument(
        "--layouts",
        nargs="+",
        default=["originalClassic"],
        help="layouts to measure (default: originalClassic, the P8 training layout)",
    )
    ap.add_argument("--ghosts", default="random")
    ap.add_argument("--budget-mode", default="time", choices=["time", "binary", "nodes"],
                    help="'time' (default) or 'nodes' for deterministic replays")
    ap.add_argument("--train-seeds", default="0:4")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/logs/p8_noise_study.json")
    args = ap.parse_args(argv)

    # `nodes` belongs to budget-mode choices of the agents, not to the tuner's
    # objective; keep the CLI honest about what the agent accepts.
    if args.budget_mode == "binary":
        ap.error("--budget-mode must be 'time' or 'nodes'")

    seeds = parse_seed_spec(args.train_seeds)
    tuned = load_tuned_weights(args.weights_path, required=True)
    arms = {"identity": np.asarray(DEFAULT_WEIGHTS, dtype=np.float64), "tuned": tuned}

    results = {}
    for layout in args.layouts:
        results[layout] = run_layout(
            arms, seeds, layout, args.ghosts, args.budget_mode, args.repeats,
            label=f"[{layout}] ",
        )
        _print_layout(results[layout])

    print("\n=== summary (paired tuned-identity) ===")
    for layout, r in results.items():
        dJ = r["paired"]["delta_J"]
        print(
            f"{layout:<18}: dJ = {dJ['delta_mean']:+.4f} "
            f"[{dJ['ci95_low']:+.4f}, {dJ['ci95_high']:+.4f}] p={dJ['p_ttest']:.4f} | "
            f"noise floor {r['noise_floor_J']:.4f}"
        )

    payload = {
        "provenance": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpus_logical": os.cpu_count(),
            "note": "repeats resample machine noise only; seeds are fixed per arm",
        },
        "ghost_type": args.ghosts,
        "budget_mode": args.budget_mode,
        "train_seeds": [seeds[0], seeds[-1]],
        "repeats": args.repeats,
        "weights_path": args.weights_path,
        "layouts": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_finite(payload), indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
