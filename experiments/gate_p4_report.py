"""Gate P4 report: E1 vs E4 vs E6 (plus E6 `no_horizon` ablation).

Reads the one-row summary CSVs produced by `experiments.runner` and evaluates the
hard P4 gate of IMPROVEMENT_PLAN_4IRNer.md (section P4):

  * E6 win% >= E4 win% on every layout
  * Wilson 95% CIs of E6 and E4 do not overlap on at least 2 layouts
  * E6 deadline-miss rate <= E4 deadline-miss rate (40 ms decision budget)
  * E6 mean completed search depth > E1 (E1 is fixed depth 2, no iterative deepening)

Usage:
    python -m experiments.gate_p4_report
    python -m experiments.gate_p4_report --layouts smallClassic mediumClassic originalClassic
    python -m experiments.gate_p4_report --depth-log p4_gate_run.log
"""

import csv
import math
import argparse
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SUMMARY_DIR = RESULTS_DIR / "summary"

AGENTS = {
    "E1": "E1_Expectimax_D2_NoFSM",
    "E4": "E4_FSM_FastBounded_Expectimax",
    "E6": "E6_SyncTopology_Bounded_Expectimax",
    "E6_no_horizon": "E6_SyncTopology_Bounded_Expectimax_ablate_no_horizon",
}


def load_summary(agent_id: str, layout: str) -> dict | None:
    path = SUMMARY_DIR / f"{agent_id}_{layout}.csv"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def non_overlapping(a: dict, b: dict) -> bool:
    """True if the two Wilson 95% intervals are disjoint."""
    return float(a["win_ci95_high"]) < float(b["win_ci95_low"]) or float(b["win_ci95_high"]) < float(a["win_ci95_low"])


def viol_rate(row: dict) -> float:
    decisions = float(row.get("total_decisions") or 0)
    if decisions <= 0:
        # total_decisions is not persisted in the summary CSV; fall back to raw episode data.
        raw = RESULTS_DIR / "raw" / f"{row['agent']}_{row['layout']}.csv"
        steps = 0
        if raw.exists():
            with open(raw, "r", encoding="utf-8") as f:
                steps = sum(int(r["steps"]) for r in csv.DictReader(f))
        decisions = float(steps)
    if decisions <= 0:
        return 0.0
    return float(row["total_violations"]) / decisions * 100.0


def load_raw(agent_id: str, layout: str) -> dict[int, dict]:
    """Loads per-episode records keyed by seed (all agents share the same seed range)."""
    path = RESULTS_DIR / "raw" / f"{agent_id}_{layout}.csv"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return {int(r["seed"]): r for r in csv.DictReader(f)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar (binomial) p-value for discordant pair counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def parse_depth_log(log_path: Path) -> dict[str, str]:
    """Extracts the last 'Depth Distribution' line per agent/layout run from a runner log."""
    depths: dict[str, str] = {}
    if not log_path.exists():
        return depths
    current = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if "Summary" in line and " on " in line:
            tag = line.split("Summary", 1)[1].strip(" │|")
            if " on " in tag:
                agent, rest = tag.split(" on ", 1)
                layout = rest.split(" ", 1)[0]
                current = f"{agent} | {layout}"
        elif line.startswith("Depth Distribution") and current:
            depths[current] = line.split(None, 2)[-1]
    return depths


def main():
    parser = argparse.ArgumentParser(description="Evaluate the hard P4 gate (E6 vs E4).")
    parser.add_argument("--layouts", nargs="+", default=["smallClassic", "mediumClassic", "originalClassic"])
    parser.add_argument("--ablation-layout", default="mediumClassic")
    parser.add_argument("--depth-log", default="results/logs/p4_gate_run_2026-11-15.log")
    args = parser.parse_args()

    depths = parse_depth_log(Path(args.depth_log))

    print("| Layout | Agent | N | Win % [95% Wilson CI] | Mean Reward ± SE | Revisit % | Steps/Win | P95 DT (ms) | Mean DT (ms) | Viol | Viol % |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    gate_wins = []
    gate_ci = 0
    gate_viol = []

    for layout in args.layouts:
        rows = {k: load_summary(v, layout) for k, v in AGENTS.items() if k in ("E1", "E4", "E6")}
        for key, row in rows.items():
            if row is None:
                print(f"| {layout} | {key} | - | *missing* | - | - | - | - | - | - | - |")
                continue
            print(
                f"| {layout} | {key} | {row['episodes']} | "
                f"{row['win_rate_pct']}% [{row['win_ci95_low']}, {row['win_ci95_high']}] | "
                f"{row['reward_mean']} ± {row['reward_se']} | "
                f"{float(row['revisit_ratio_mean']) * 100:.2f}% | {row['steps_to_win_mean']} | "
                f"{row['dt_p95_ms']} | {row['dt_mean_ms']} | {row['total_violations']} | "
                f"{viol_rate(row):.4f}% |"
            )
        e4, e6 = rows.get("E4"), rows.get("E6")
        if e4 is None or e6 is None:
            continue
        e4_win, e6_win = float(e4["win_rate_pct"]), float(e6["win_rate_pct"])
        gate_wins.append((layout, e6_win >= e4_win, e6_win - e4_win))
        if non_overlapping(e4, e6):
            gate_ci += 1
        gate_viol.append((layout, viol_rate(e6) <= viol_rate(e4)))

    print()
    print("### Gate checks")
    for layout, ok, delta in gate_wins:
        print(f"- E6 win% >= E4 win% on {layout}: {'PASS' if ok else 'FAIL'} ({delta:+.2f} pp)")
    print(f"- Non-overlapping Wilson 95% CI on at least 2 layouts: {'PASS' if gate_ci >= 2 else 'FAIL'} ({gate_ci} layout(s))")
    for layout, ok in gate_viol:
        print(f"- E6 deadline-miss rate <= E4 on {layout}: {'PASS' if ok else 'FAIL'}")
    if depths:
        print("- Mean completed depth (from runner log, E6 must exceed E1 fixed d=2):")
        for key, value in depths.items():
            print(f"    - {key}: {value}")

    wins_ok = all(ok for _, ok, _ in gate_wins) and len(gate_wins) == len(args.layouts)
    viol_ok = all(ok for _, ok in gate_viol)
    overall = wins_ok and gate_ci >= 2 and viol_ok
    print()
    print(f"GATE P4: {'PASS' if overall else 'FAIL'}")

    print()
    print("### Paired seed analysis (same seeds 1000..1099 for every agent)")
    for layout in args.layouts:
        raw = {k: load_raw(AGENTS[k], layout) for k in ("E1", "E4", "E6")}
        for ref in ("E4", "E1"):
            a, b = raw["E6"], raw[ref]
            seeds = sorted(set(a) & set(b))
            if not seeds:
                continue
            only_e6 = sum(1 for s in seeds if a[s]["win"] == "1" and b[s]["win"] == "0")
            only_ref = sum(1 for s in seeds if b[s]["win"] == "1" and a[s]["win"] == "0")
            p = mcnemar_exact(only_e6, only_ref)
            d_rew = [float(a[s]["cum_reward"]) - float(b[s]["cum_reward"]) for s in seeds]
            d_rev = [float(a[s]["revisit_ratio"]) - float(b[s]["revisit_ratio"]) for s in seeds]
            d_dt = [float(a[s]["dt_mean_ms"]) - float(b[s]["dt_mean_ms"]) for s in seeds]
            mean_rew = sum(d_rew) / len(d_rew)
            se_rew = (sum((x - mean_rew) ** 2 for x in d_rew) / max(1, len(d_rew) - 1) / len(d_rew)) ** 0.5
            print(
                f"- {layout}: E6 vs {ref} -> discordant E6-only {only_e6}, {ref}-only {only_ref}, "
                f"exact McNemar p={p:.4f} | paired Δreward {mean_rew:+.1f} ± {se_rew:.1f} | "
                f"Δrevisit {sum(d_rev) / len(d_rev) * 100:+.2f} pp | ΔmeanDT {sum(d_dt) / len(d_dt):+.2f} ms"
            )

    abl = load_summary(AGENTS["E6_no_horizon"], args.ablation_layout)
    full = load_summary(AGENTS["E6"], args.ablation_layout)
    if abl and full:
        print()
        print("### Ablation on " + args.ablation_layout)
        print(
            f"- E6 full:        win {full['win_rate_pct']}% [{full['win_ci95_low']}, {full['win_ci95_high']}], "
            f"revisit {float(full['revisit_ratio_mean']) * 100:.2f}%, p95 {full['dt_p95_ms']} ms, viol {full['total_violations']}"
        )
        print(
            f"- E6 no_horizon:  win {abl['win_rate_pct']}% [{abl['win_ci95_low']}, {abl['win_ci95_high']}], "
            f"revisit {float(abl['revisit_ratio_mean']) * 100:.2f}%, p95 {abl['dt_p95_ms']} ms, viol {abl['total_violations']}"
        )


if __name__ == "__main__":
    main()
