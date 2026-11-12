"""Automated Regression Gate Checker for `git bisect run` (Section 5.5).

Example:
    python -m experiments.regression_check --agent E4 --layout smallClassic --episodes 60 --min-win 0.60
"""

import sys
import argparse
from experiments.runner import get_agent_catalog, run_benchmark


def main():
    catalog = get_agent_catalog()
    parser = argparse.ArgumentParser(description="Regression check for git bisect")
    parser.add_argument("--agent", type=str, required=True, choices=list(catalog.keys()))
    parser.add_argument("--layout", type=str, default="smallClassic")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--min-win", type=float, default=0.60, help="Minimum win rate fraction (0.0 .. 1.0)")
    parser.add_argument("--max-revisit", type=float, default=1.0, help="Maximum allowed revisit ratio (0.0 .. 1.0)")
    args = parser.parse_args()

    meta = catalog[args.agent]
    summary = run_benchmark(
        meta["factory"],
        meta["id"],
        args.layout,
        num_episodes=args.episodes,
        base_seed=1000,
    )
    win_frac = summary["win_rate_pct"] / 100.0
    revisit = summary["revisit_ratio_mean"]

    if win_frac < args.min_win or revisit > args.max_revisit:
        print(
            f"[FAIL] Regression detected: win={win_frac:.3f} (min={args.min_win:.3f}), "
            f"revisit={revisit:.3f} (max={args.max_revisit:.3f})"
        )
        sys.exit(1)

    print(f"[PASS] Gate satisfied: win={win_frac:.3f}, revisit={revisit:.3f}")
    sys.exit(0)


if __name__ == "__main__":
    main()