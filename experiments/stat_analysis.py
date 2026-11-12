"""Automated Statistical Analysis, Wilson CI, Two-Proportion Test & IEEE LaTeX Generator (Phase P0)."""

import csv
import math
import argparse
from pathlib import Path
import numpy as np
from experiments.telemetry import wilson_ci_95

try:
    from scipy import stats as sp_stats
except ImportError:
    sp_stats = None

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RAW_DIR = RESULTS_DIR / "raw"

AGENT_ORDER = [
    ("B1_Random", "B1: Random"),
    ("B2_Greedy", "B2: Greedy (1-Step)"),
    ("B3_Reflex_BFS", "B3: Reflex-BFS"),
    ("B4_BehaviorTree", "B4: Behavior Tree"),
    ("B5_Laya_DirectRouter", "B5: Laya Direct Router"),
    ("E1_Expectimax_D2_NoFSM", "E1: Expectimax ($d=2$, No FSM)"),
    ("L1_Laya_ModeRouter_ExpectimaxD2", "L1: Laya-FSM + Expectimax ($d=2$)"),
    ("E2_FSM_Expectimax_D2", "E2: Rule-FSM + Expectimax ($d=2$)"),
    ("E3_FSM_Adaptive_Expectimax", "E3: Adaptive FSM-Expectimax"),
    ("E4_FSM_FastBounded_Expectimax", "E4: Fast Topology-Bounded"),
    ("E5_AsyncTopology_MultiCore_Edge", "E5: Async Multi-Core (v0)"),
]

LAYOUT_ORDER = [
    "smallClassic",
    "mediumClassic",
    "originalClassic",
    "capsuleClassic",
    "trickyClassic",
    "trappedClassic",
    "minimaxClassic",
    "contestClassic",
]


def _normal_two_tailed_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def two_proportion_z_test(wins_a: int, n_a: int, wins_b: int, n_b: int) -> tuple[float, float]:
    """Two-proportion z-test comparing independent/paired win rates."""
    if n_a <= 0 or n_b <= 0:
        return 0.0, 1.0
    p_a = wins_a / n_a
    p_b = wins_b / n_b
    p_pool = (wins_a + wins_b) / (n_a + n_b)
    if p_pool <= 0.0 or p_pool >= 1.0:
        return 0.0, 1.0
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    if se < 1e-12:
        return 0.0, 1.0
    z = (p_a - p_b) / se
    return z, _normal_two_tailed_p(z)


def compute_paired_tests(
    rewards_a: np.ndarray, wins_a: np.ndarray, rewards_b: np.ndarray, wins_b: np.ndarray
) -> dict:
    n = min(len(rewards_a), len(rewards_b))
    if n < 2:
        return {
            "t_stat": 0.0,
            "p_ttest": 1.0,
            "p_wilcoxon": 1.0,
            "cohens_d": 0.0,
            "p_mcnemar": 1.0,
            "p_2prop": 1.0,
        }

    diff = rewards_a[:n] - rewards_b[:n]
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))

    if sd_diff > 1e-9:
        t_stat = mean_diff / (sd_diff / math.sqrt(n))
        cohens_d = mean_diff / sd_diff
    else:
        t_stat = 0.0
        cohens_d = 0.0

    if sp_stats is not None and n >= 5:
        _, p_ttest = sp_stats.ttest_rel(rewards_a[:n], rewards_b[:n])
        p_ttest = float(p_ttest) if not math.isnan(p_ttest) else 1.0
        nonzero_diff = diff[diff != 0]
        if len(nonzero_diff) >= 5:
            try:
                _, p_wilcox = sp_stats.wilcoxon(nonzero_diff)
                p_wilcox = float(p_wilcox)
            except Exception:
                p_wilcox = _normal_two_tailed_p(t_stat)
        else:
            p_wilcox = 1.0
    else:
        p_ttest = _normal_two_tailed_p(t_stat)
        p_wilcox = p_ttest

    wa = wins_a[:n].astype(int)
    wb = wins_b[:n].astype(int)
    b01 = int(np.sum((wa == 1) & (wb == 0)))
    b10 = int(np.sum((wa == 0) & (wb == 1)))
    if b01 + b10 > 0:
        chi2 = ((abs(b01 - b10) - 1.0) ** 2) / (b01 + b10)
        p_mcnemar = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    else:
        p_mcnemar = 1.0

    _, p_2prop = two_proportion_z_test(int(np.sum(wa)), n, int(np.sum(wb)), n)

    return {
        "n": n,
        "mean_diff": mean_diff,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcox,
        "cohens_d": cohens_d,
        "p_mcnemar": p_mcnemar,
        "p_2prop": p_2prop,
    }


def _get_col(row: dict, candidates: tuple, default=0.0):
    for key in candidates:
        if key in row and row[key] != "":
            return row[key]
    return default


def load_csv_record(agent_id: str, layout_name: str, ghost_type: str = "random") -> dict | None:
    suffix = "" if ghost_type == "random" else f"_{ghost_type}"
    fname = f"{agent_id}_{layout_name}{suffix}.csv"
    csv_path = RAW_DIR / fname
    if not csv_path.exists():
        csv_path = RESULTS_DIR / fname
    if not csv_path.exists():
        return None

    rewards, wins, steps, win_steps, revisits, stalls, dt_mean, dt_p95, dt_max, viols = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rewards.append(float(_get_col(row, ("cum_reward", "reward", "score"), 0.0)))
            w = int(float(_get_col(row, ("win", "is_win"), 0)))
            s = int(float(_get_col(row, ("steps", "num_steps"), 0)))
            wins.append(w)
            steps.append(s)
            if w == 1:
                win_steps.append(s)

            revisits.append(float(_get_col(row, ("revisit_ratio",), 0.0)))
            stalls.append(int(float(_get_col(row, ("stall_steps",), 0))))

            dt_m = float(_get_col(row, ("dt_mean_ms", "mean_dt_ms", "dt_mean"), 0.0))
            dt_p = float(_get_col(row, ("dt_p95_ms", "p95_dt_ms", "dt_p95"), 0.0))
            dt_x = float(_get_col(row, ("dt_max_ms", "max_dt_ms", "dt_max"), 0.0))
            dt_mean.append(dt_m)
            dt_p95.append(dt_p)
            dt_max.append(dt_x)

            v_raw = _get_col(
                row,
                ("violations", "budget_violations", "total_violations", "deadline_violations", "viol"),
                None,
            )
            if v_raw is not None:
                viols.append(int(float(v_raw)))
            else:
                viols.append(1 if dt_x > 40.0 else 0)

    if not rewards:
        return None

    r_arr = np.asarray(rewards, dtype=np.float64)
    w_arr = np.asarray(wins, dtype=np.int32)
    s_arr = np.asarray(steps, dtype=np.int32)
    n = len(r_arr)
    win_count = int(np.sum(w_arr))
    ci_low, ci_high = wilson_ci_95(win_count, n)
    total_steps = int(np.sum(s_arr))
    total_viols = int(np.sum(viols))

    return {
        "n": n,
        "rewards": r_arr,
        "wins": w_arr,
        "reward_mean": float(np.mean(r_arr)),
        "reward_se": float(np.std(r_arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "reward_median": float(np.median(r_arr)),
        "reward_iqr": float(np.percentile(r_arr, 75) - np.percentile(r_arr, 25)),
        "win_rate": float(np.mean(w_arr) * 100.0),
        "win_ci_low": ci_low,
        "win_ci_high": ci_high,
        "steps_mean": float(np.mean(s_arr)),
        "steps_to_win": float(np.mean(win_steps)) if win_steps else -1.0,
        "revisit_pct": float(np.mean(revisits) * 100.0),
        "stall_mean": float(np.mean(stalls)),
        "dt_mean": float(np.mean(dt_mean)),
        "dt_p95": float(np.percentile(dt_p95, 95)),
        "dt_max": float(np.max(dt_max)),
        "total_viols": total_viols,
        "viol_rate_pct": (total_viols / max(1, total_steps)) * 100.0,
    }


def _sig_marker(p_val: float) -> str:
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def generate_analysis(ref_agent_id: str, tex_out_path: Path, ghost_type: str = "random"):
    data_by_layout = {lay: {} for lay in LAYOUT_ORDER}

    for lay in LAYOUT_ORDER:
        for agent_id, _ in AGENT_ORDER:
            rec = load_csv_record(agent_id, lay, ghost_type=ghost_type)
            if rec is not None:
                data_by_layout[lay][agent_id] = rec

    print("\n" + "=" * 132)
    print(f"  STATISTICAL EVALUATION & WILSON 95% CI (Ref: {ref_agent_id} | Ghost: {ghost_type.capitalize()}Ghost)")
    print("=" * 132)

    for lay in LAYOUT_ORDER:
        lay_data = data_by_layout[lay]
        if not lay_data:
            continue
        ref_rec = lay_data.get(ref_agent_id)
        print(f"\n  [Layout: {lay}]")
        print("-" * 132)
        print(
            f"  {'Agent ID':<32} | {'N':>3} | {'Mean Reward ± SE':>18} | {'Win % [95% Wilson CI]':>21} | "
            f"{'Rev%':>5} | {'Stp/W':>5} | {'P95 DT':>8} | {'Viol%':>6} | {'ΔReward':>11} | {'p(2prop)':>8}"
        )
        print("-" * 132)

        for agent_id, _ in AGENT_ORDER:
            if agent_id not in lay_data:
                continue
            rec = lay_data[agent_id]
            rew_str = f"{rec['reward_mean']:7.2f} ± {rec['reward_se']:5.2f}"
            win_ci_str = f"{rec['win_rate']:5.1f}% [{rec['win_ci_low']:4.1f},{rec['win_ci_high']:4.1f}]"
            stw_str = f"{rec['steps_to_win']:5.0f}" if rec["steps_to_win"] > 0 else "  —  "

            if ref_rec is not None and agent_id != ref_agent_id:
                st = compute_paired_tests(rec["rewards"], rec["wins"], ref_rec["rewards"], ref_rec["wins"])
                sig = _sig_marker(st["p_wilcoxon"])
                diff_str = f"{st['mean_diff']:+7.1f} {sig:<3}"
                p2_str = f"{st['p_2prop']:.4f}"
            else:
                diff_str = "   [REF]   " if agent_id == ref_agent_id else "    N/A    "
                p2_str = "   —    "

            print(
                f"  {agent_id:<32} | {rec['n']:>3d} | {rew_str:>18} | {win_ci_str:>21} | "
                f"{rec['revisit_pct']:4.1f}% | {stw_str:>5} | {rec['dt_p95']:6.2f}ms | {rec['viol_rate_pct']:5.2f}% | "
                f"{diff_str:>11} | {p2_str:>8}"
            )
        print("-" * 132)

    tex_lines = [
        "% ===========================================================================",
        "% AUTO-GENERATED IEEE BOOKTABS TABLE — COPY DIRECTLY INTO OVERLEAF",
        "% ===========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Quantitative Performance, Oscillation Telemetry, and Real-Time Compliance Across Stochastic Pac-Man Environments.}",
        "\\label{tab:main_benchmark_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccccc}",
        "\\toprule",
        "\\textbf{Layout} & \\textbf{Agent Architecture} & $N$ & \\textbf{Mean Reward $\\pm$ SE} & \\textbf{Win (\\%) [95\\% CI]} & \\textbf{Steps/Win} & \\textbf{Revisit (\\%)} & \\textbf{Mean DT (ms)} & \\textbf{P95 DT (ms)} & \\textbf{Viol. (\\%)} & \\textbf{Cohen's $d$} \\\\",
        "\\midrule",
    ]

    for lay_idx, lay in enumerate(LAYOUT_ORDER):
        lay_data = data_by_layout[lay]
        if not lay_data:
            continue
        ref_rec = lay_data.get(ref_agent_id)
        max_rew = max(r["reward_mean"] for r in lay_data.values())
        max_win = max(r["win_rate"] for r in lay_data.values())

        present_agents = [(aid, label) for aid, label in AGENT_ORDER if aid in lay_data]
        for row_idx, (agent_id, label_tex) in enumerate(present_agents):
            rec = lay_data[agent_id]
            lay_col = f"\\multirow{{{len(present_agents)}}}{{*}}{{\\texttt{{{lay}}}}}" if row_idx == 0 else ""

            rew_val = f"{rec['reward_mean']:.1f} $\\pm$ {rec['reward_se']:.1f}"
            if abs(rec["reward_mean"] - max_rew) < 1e-4:
                rew_val = f"\\textbf{{{rew_val}}}"

            win_val = f"{rec['win_rate']:.1f}\\% [{rec['win_ci_low']:.1f}, {rec['win_ci_high']:.1f}]"
            if abs(rec["win_rate"] - max_win) < 1e-4:
                win_val = f"\\textbf{{{win_val}}}"

            stw_tex = f"{rec['steps_to_win']:.0f}" if rec["steps_to_win"] > 0 else "---"
            viol_str = "\\textbf{0.00\\%}" if rec["total_viols"] == 0 else f"{rec['viol_rate_pct']:.2f}\\%"

            if ref_rec is not None and agent_id != ref_agent_id:
                st = compute_paired_tests(rec["rewards"], rec["wins"], ref_rec["rewards"], ref_rec["wins"])
                sig = _sig_marker(st["p_wilcoxon"])
                d_col = f"${st['cohens_d']:+.2f}${sig}"
            else:
                d_col = "Ref." if agent_id == ref_agent_id else "---"

            tex_lines.append(
                f"{lay_col} & {label_tex} & {rec['n']} & {rew_val} & {win_val} & {stw_tex} & "
                f"{rec['revisit_pct']:.1f}\\% & {rec['dt_mean']:.2f} & {rec['dt_p95']:.2f} & {viol_str} & {d_col} \\\\"
            )

        if lay_idx < len(LAYOUT_ORDER) - 1:
            tex_lines.append("\\midrule")

    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
        ]
    )

    tex_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tex_out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    print(f"\n[OK] IEEE LaTeX Table exported to: {tex_out_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis & IEEE LaTeX table generator")
    parser.add_argument("--ref", type=str, default="E4_FSM_FastBounded_Expectimax", help="ID agen referensi")
    parser.add_argument("--ghost", type=str, default="random", choices=["random", "directional"])
    parser.add_argument(
        "--export-tex",
        type=str,
        default=str(RESULTS_DIR / "ieee_tables.tex"),
        help="Lokasi file output LaTeX (.tex)",
    )
    args = parser.parse_args()
    generate_analysis(args.ref, Path(args.export_tex), ghost_type=args.ghost)


if __name__ == "__main__":
    main()