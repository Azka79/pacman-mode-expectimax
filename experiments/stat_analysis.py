"""Automated Statistical Analysis & IEEE LaTeX Table Generator.

Reads episode-level CSV logs from results/ and computes:
1. Summary metrics (Mean Reward ± SE, Median, IQR, Win Rate %, Mean/P95/Max DT, Violation Rate %).
2. Paired Hypothesis Tests against reference baselines (E2_FSM_Expectimax_D2 and E1_Expectimax_D2_NoFSM):
   - Paired Student's t-test (t-stat, p-value)
   - Wilcoxon Signed-Rank Test (p-value)
   - Cohen's d paired effect size
   - McNemar's Exact/Chi2 Win-Rate Test
3. Publication-ready IEEE LaTeX tables (saved to results/ieee_tables.tex and printed to console).

Usage:
    python -m experiments.stat_analysis
    python -m experiments.stat_analysis --ref E2_FSM_Expectimax_D2 --export-tex results/ieee_tables.tex
"""

import csv
import math
import argparse
from pathlib import Path
import numpy as np

try:
    from scipy import stats as sp_stats
except ImportError:
    sp_stats = None

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Canonical ordering of agents for IEEE tables
AGENT_ORDER = [
    ("B1_Random", "B1: Random"),
    ("B2_Greedy", "B2: Greedy (1-Step)"),
    ("B3_Reflex_BFS", "B3: Reflex-BFS"),
    ("B4_BehaviorTree", "B4: Behavior Tree"),
    ("B5_Laya_DirectRouter", "B5: Laya Direct Router"),
    ("E1_Expectimax_D2_NoFSM", "E1: Expectimax ($d=2$, No FSM)"),
    ("L1_Laya_ModeRouter_ExpectimaxD2", "L1: Laya-FSM + Expectimax ($d=2$)"),
    ("E2_FSM_Expectimax_D2", "E2: Rule-FSM + Expectimax ($d=2$)"),
    ("E3_FSM_Adaptive_Expectimax", "E3: Adaptive FSM-Expectimax (Ours)"),
    ("E4_FSM_FastBounded_Expectimax", "E4: Fast Topology-Bounded (Ours)"),
    ("E5_AsyncTopology_MultiCore_Edge", "E5: Async Multi-Core Edge (Ours)"),
]

LAYOUT_ORDER = ["smallClassic", "mediumClassic", "originalClassic"]


def _normal_two_tailed_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def compute_paired_tests(rewards_a: np.ndarray, wins_a: np.ndarray,
                         rewards_b: np.ndarray, wins_b: np.ndarray) -> dict:
    """Computes paired statistical comparisons between Agent A and Reference B."""
    n = min(len(rewards_a), len(rewards_b))
    if n < 2:
        return {"t_stat": 0.0, "p_ttest": 1.0, "p_wilcoxon": 1.0, "cohens_d": 0.0, "p_mcnemar": 1.0}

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

    # McNemar's test on paired binary win outcomes
    wa = wins_a[:n].astype(int)
    wb = wins_b[:n].astype(int)
    b01 = int(np.sum((wa == 1) & (wb == 0)))  # A wins, B loses
    b10 = int(np.sum((wa == 0) & (wb == 1)))  # A loses, B wins
    if b01 + b10 > 0:
        chi2 = ((abs(b01 - b10) - 1.0) ** 2) / (b01 + b10)
        p_mcnemar = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    else:
        p_mcnemar = 1.0

    return {
        "n": n,
        "mean_diff": mean_diff,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcox,
        "cohens_d": cohens_d,
        "p_mcnemar": p_mcnemar,
    }


def load_csv_record(csv_path: Path) -> dict | None:
    if not csv_path.exists():
        return None
    rewards, wins, steps, dt_mean, dt_p95, dt_max, viols = [], [], [], [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rewards.append(float(row["cum_reward"]))
            wins.append(int(row["win"]))
            steps.append(int(row["steps"]))
            dt_mean.append(float(row["dt_mean_ms"]))
            dt_p95.append(float(row["dt_p95_ms"]))
            dt_max.append(float(row["dt_max_ms"]))
            viols.append(int(row["violations"]))

    if not rewards:
        return None

    r_arr = np.asarray(rewards, dtype=np.float64)
    w_arr = np.asarray(wins, dtype=np.int32)
    s_arr = np.asarray(steps, dtype=np.int32)
    n = len(r_arr)
    total_steps = int(np.sum(s_arr))
    total_viols = int(np.sum(viols))

    return {
        "n": n,
        "rewards": r_arr,
        "wins": w_arr,
        "reward_mean": float(np.mean(r_arr)),
        "reward_se": float(np.std(r_arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "reward_median": float(np.median(r_arr)),
        "reward_iqr": float(np.percentile(r_arr, 75) - np.percentile(r_arr, 25)),
        "win_rate": float(np.mean(w_arr) * 100.0),
        "steps_mean": float(np.mean(s_arr)),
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


def generate_analysis(ref_agent_id: str, tex_out_path: Path):
    data_by_layout = {lay: {} for lay in LAYOUT_ORDER}

    for lay in LAYOUT_ORDER:
        for agent_id, _ in AGENT_ORDER:
            csv_file = RESULTS_DIR / f"{agent_id}_{lay}.csv"
            rec = load_csv_record(csv_file)
            if rec is not None:
                data_by_layout[lay][agent_id] = rec

    print("\n" + "=" * 116)
    print(f"  STATISTICAL EVALUATION &PAIRED HYPOTHESIS TESTING (Reference Baseline: {ref_agent_id})")
    print("=" * 116)

    for lay in LAYOUT_ORDER:
        lay_data = data_by_layout[lay]
        if not lay_data:
            continue
        ref_rec = lay_data.get(ref_agent_id)
        print(f"\n  [Layout: {lay}]")
        print("-" * 116)
        print(
            f"  {'Agent ID':<32} | {'N':>3} | {'Mean Reward ± SE':>18} | {'Win %':>6} | "
            f"{'Mean DT':>8} | {'Max DT':>8} | {'Viol %':>7} | {'ΔReward vs Ref':>14} | {'p-val (t/W)':>12} | {'Cohen d':>7}"
        )
        print("-" * 116)

        for agent_id, _ in AGENT_ORDER:
            if agent_id not in lay_data:
                continue
            rec = lay_data[agent_id]
            rew_str = f"{rec['reward_mean']:7.2f} ± {rec['reward_se']:5.2f}"
            if ref_rec is not None and agent_id != ref_agent_id:
                st = compute_paired_tests(rec["rewards"], rec["wins"], ref_rec["rewards"], ref_rec["wins"])
                sig = _sig_marker(st["p_wilcoxon"])
                diff_str = f"{st['mean_diff']:+7.2f} {sig:<3}"
                p_str = f"{st['p_ttest']:.3f}/{st['p_wilcoxon']:.3f}"
                d_str = f"{st['cohens_d']:+6.2f}"
            else:
                diff_str = "   [REF]   " if agent_id == ref_agent_id else "    N/A    "
                p_str = "     —     "
                d_str = "   —   "

            print(
                f"  {agent_id:<32} | {rec['n']:>3d} | {rew_str:>18} | {rec['win_rate']:5.1f}% | "
                f"{rec['dt_mean']:6.2f}ms | {rec['dt_max']:6.2f}ms | {rec['viol_rate_pct']:6.3f}% | "
                f"{diff_str:>14} | {p_str:>12} | {d_str:>7}"
            )
        print("-" * 116)

    # Build IEEE Booktabs LaTeX Table
    tex_lines = [
        "% ===========================================================================",
        "% AUTO-GENERATED IEEE BOOKTABS TABLE — COPY DIRECTLY INTO OVERLEAF",
        "% Required packages in preamble: \\usepackage{booktabs, multirow, siunitx}",
        "% ===========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Quantitative Performance and Real-Time Compliance Across Stochastic Pac-Man Environments ($N=250$ Paired Episodes per Layout, Hard Budget $= 40.0$~ms/move).}",
        "\\label{tab:main_benchmark_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccccc}",
        "\\toprule",
        "\\textbf{Layout} & \\textbf{Agent Architecture} & $N$ & \\textbf{Mean Reward $\\pm$ SE} & \\textbf{Median (IQR)} & \\textbf{Win (\\%)} & \\textbf{Mean DT (ms)} & \\textbf{P95 DT (ms)} & \\textbf{Max DT (ms)} & \\textbf{Viol. (\\%)} & \\textbf{Cohen's $d$} \\\\",
        "\\midrule",
    ]

    for lay_idx, lay in enumerate(LAYOUT_ORDER):
        lay_data = data_by_layout[lay]
        if not lay_data:
            continue
        ref_rec = lay_data.get(ref_agent_id)

        # Find best reward and win rate in this layout for bolding
        max_rew = max(r["reward_mean"] for r in lay_data.values())
        max_win = max(r["win_rate"] for r in lay_data.values())

        present_agents = [(aid, label) for aid, label in AGENT_ORDER if aid in lay_data]
        for row_idx, (agent_id, label_tex) in enumerate(present_agents):
            rec = lay_data[agent_id]
            lay_col = f"\\multirow{{{len(present_agents)}}}{{*}}{{\\texttt{{{lay}}}}}" if row_idx == 0 else ""

            rew_val = f"{rec['reward_mean']:.1f} $\\pm$ {rec['reward_se']:.1f}"
            if abs(rec["reward_mean"] - max_rew) < 1e-4:
                rew_val = f"\\textbf{{{rew_val}}}"

            win_val = f"{rec['win_rate']:.1f}\\%"
            if abs(rec["win_rate"] - max_win) < 1e-4:
                win_val = f"\\textbf{{{win_val}}}"

            med_iqr = f"{rec['reward_median']:.0f} ({rec['reward_iqr']:.0f})"
            viol_str = f"\\textbf{{0.00\\%}}" if rec["total_viols"] == 0 else f"{rec['viol_rate_pct']:.2f}\\%"

            if ref_rec is not None and agent_id != ref_agent_id:
                st = compute_paired_tests(rec["rewards"], rec["wins"], ref_rec["rewards"], ref_rec["wins"])
                sig = _sig_marker(st["p_wilcoxon"])
                d_col = f"${st['cohens_d']:+.2f}${sig}"
            else:
                d_col = "Ref." if agent_id == ref_agent_id else "---"

            tex_lines.append(
                f"{lay_col} & {label_tex} & {rec['n']} & {rew_val} & {med_iqr} & {win_val} & "
                f"{rec['dt_mean']:.2f} & {rec['dt_p95']:.2f} & {rec['dt_max']:.2f} & {viol_str} & {d_col} \\\\"
            )

        if lay_idx < len(LAYOUT_ORDER) - 1:
            tex_lines.append("\\midrule")

    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\vspace{1mm}",
        "\\\\ {\\footnotesize Note: $* p < 0.05$,$** p < 0.01$, $*** p < 0.001$ via paired Wilcoxon signed-rank test against reference baseline \\texttt{E2}.}",
        "\\end{table*}",
    ])

    tex_content = "\n".join(tex_lines)
    tex_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tex_out_path, "w", encoding="utf-8") as f:
        f.write(tex_content + "\n")

    print(f"\n[OK] IEEE LaTeX Table exported to: {tex_out_path}")
    print("     (Salin isi file tersebut langsung ke dokumen Overleaf Anda!)\n")


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis & IEEE LaTeX table generator")
    parser.add_argument("--ref", type=str, default="E2_FSM_Expectimax_D2", help="ID agen referensi uji hipotesis")
    parser.add_argument(
        "--export-tex",
        type=str,
        default=str(RESULTS_DIR / "ieee_tables.tex"),
        help="Lokasi file output LaTeX (.tex)",
    )
    args = parser.parse_args()
    generate_analysis(args.ref, Path(args.export_tex))


if __name__ == "__main__":
    main()