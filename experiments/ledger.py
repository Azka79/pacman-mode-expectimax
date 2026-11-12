"""Experiment Ledger Appender & Baseline Document Generator (Phase P0 - Section 5.4 & 5.6).

Usage:
    # Append current summary results to results/LEDGER.md and generate results/BASELINE.md:
    python -m experiments.ledger --append --phase p0 --tag v1-instrumented --write-baseline
"""

import csv
import sys
import argparse
from datetime import datetime
from pathlib import Path
from experiments.telemetry import get_git_provenance

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SUMMARY_DIR = RESULTS_DIR / "summary"
LEDGER_PATH = RESULTS_DIR / "LEDGER.md"
BASELINE_PATH = RESULTS_DIR / "BASELINE.md"


def load_all_summaries() -> list[dict]:
    rows = []
    if not SUMMARY_DIR.exists():
        return rows
    for csv_file in sorted(SUMMARY_DIR.glob("*.csv")):
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
    return rows


def append_to_ledger(phase: str, tag: str, allow_dirty: bool = False, write_baseline: bool = False):
    git_hash = get_git_provenance()
    if "dirty" in git_hash and not allow_dirty:
        print(
            f"[ERROR] Working tree is dirty ({git_hash}). "
            "Section 5.6 requires a clean working tree before recording to LEDGER.md! "
            "(Commit your code changes first, or pass --allow-dirty for local testing)."
        )
        sys.exit(1)

    summaries = load_all_summaries()
    if not summaries:
        print("[WARN] No summary CSVs found in results/summary/. Run experiments.runner first.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    header_needed = not LEDGER_PATH.exists()

    with open(LEDGER_PATH, "a", encoding="utf-8") as f:
        if header_needed:
            f.write("# Experimental Results Ledger\n\n")
            f.write(
                "| Timestamp | Phase | Tag | Git Hash | Layout | Ghost | Agent | N | Win % (95% CI) | Mean Reward ± SE | Steps/Win | Revisit % | Stall Steps | P95 DT (ms) | Viol |\n"
            )
            f.write("|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        for s in summaries:
            win_ci = f"{s['win_rate_pct']}% [{s['win_ci95_low']}, {s['win_ci95_high']}]"
            rew = f"{s['reward_mean']} ± {s['reward_se']}"
            rev_pct = f"{float(s['revisit_ratio_mean']) * 100.0:.2f}%"
            f.write(
                f"| {now_str} | {phase} | {tag} | `{s['git_hash']}` | {s['layout']} | {s['ghost_type']} | "
                f"`{s['agent']}` | {s['episodes']} | {win_ci} | {rew} | {s['steps_to_win_mean']} | "
                f"{rev_pct} | {s['stall_steps_mean']} | {s['dt_p95_ms']} | {s['total_violations']} |\n"
            )

    print(f"[OK] Appended {len(summaries)} summary records to {LEDGER_PATH}")

    if write_baseline:
        with open(BASELINE_PATH, "w", encoding="utf-8") as f:
            f.write(f"# Phase P0 Frozen Baseline Metrics (`{tag}` / `{git_hash}`)\n\n")
            f.write(
                "| Layout | Ghost | Agent | N | Win % [95% Wilson CI] | Mean Reward ± SE | Steps/Win | Revisit % | Max Stall | P95 DT (ms) | Violations |\n"
            )
            f.write("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
            for s in summaries:
                win_ci = f"{s['win_rate_pct']}% [{s['win_ci95_low']}%, {s['win_ci95_high']}%]"
                rew = f"{s['reward_mean']} ± {s['reward_se']}"
                rev_pct = f"{float(s['revisit_ratio_mean']) * 100.0:.2f}%"
                f.write(
                    f"| {s['layout']} | {s['ghost_type']} | `{s['agent']}` | {s['episodes']} | {win_ci} | "
                    f"{rew} | {s['steps_to_win_mean']} | {rev_pct} | {s['stall_steps_mean']} | "
                    f"{s['dt_p95_ms']} | {s['total_violations']} |\n"
                )
        print(f"[OK] Baseline reference written to {BASELINE_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Append experiment summaries to LEDGER.md")
    parser.add_argument("--append", action="store_true", help="Append current results/summary/*.csv to LEDGER.md")
    parser.add_argument("--phase", type=str, default="p0", help="Phase identifier (e.g. p0, p1, p4)")
    parser.add_argument("--tag", type=str, default="v1-instrumented", help="Git version tag")
    parser.add_argument("--write-baseline", action="store_true", help="Also generate results/BASELINE.md")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow appending even if working tree is dirty")
    args = parser.parse_args()

    if args.append:
        append_to_ledger(args.phase, args.tag, allow_dirty=args.allow_dirty, write_baseline=args.write_baseline)


if __name__ == "__main__":
    main()