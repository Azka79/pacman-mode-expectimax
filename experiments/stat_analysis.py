"""Automated Statistical Analysis, Wilson CI, Two-Proportion Test & IEEE LaTeX Generator (Phase P0)."""

import csv
import math
import argparse
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
from experiments.telemetry import wilson_ci_95

try:
    from scipy import stats as sp_stats
except ImportError:
    sp_stats = None

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RAW_DIR = RESULTS_DIR / "raw"


def _ensure_utf8_stdout() -> None:
    """Keeps the report printable on a legacy Windows console.

    The tables use `±`, `Δ` and `—`. A default `cmd`/PowerShell console is cp1252,
    so printing raised `UnicodeEncodeError` *before* the `.tex` was written, which
    made `python -m experiments.stat_analysis` unusable on a fresh Windows shell.
    Reconfiguring with `errors="replace"` preserves the glyphs where the terminal
    supports them and never aborts the export.
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover - non-reconfigurable stream
        pass

AGENT_ORDER = [
    ("B1_Random", "B1: Random"),
    ("B2_Greedy", "B2: Greedy (1-Step)"),
    ("B3_Reflex_BFS", "B3: Reflex-BFS"),
    ("B4_BehaviorTree", "B4: Behavior Tree"),
    ("B5_Laya_DirectRouter", "B5: Laya Direct Router"),
    ("B6_AlphaBeta", "B6: Alpha--Beta (ID)"),
    ("B7_MCTS_UCT", "B7: UCT-MCTS"),
    ("E1_Expectimax_D2_NoFSM", "E1: Expectimax ($d=2$, No FSM)"),
    ("L1_Laya_ModeRouter_ExpectimaxD2", "L1: Laya-FSM + Expectimax ($d=2$)"),
    ("E2_FSM_Expectimax_D2", "E2: Rule-FSM + Expectimax ($d=2$)"),
    ("E2T_FSM_Expectimax_Timed22ms", "E2T: Rule-FSM + Expectimax (ID, 22\\,ms)"),
    ("E3_FSM_Adaptive_Expectimax", "E3: Adaptive FSM-Expectimax"),
    ("E4_FSM_FastBounded_Expectimax", "E4: Fast Topology-Bounded"),
    ("E5_AsyncTopology_MultiCore_Edge", "E5: Async Multi-Core (v0)"),
    ("E6_SyncTopology_Bounded_Expectimax", "E6: Sync Topology-Bounded (Ours)"),
    ("E7_AsyncPondering_Expectimax", "E7: Async Pondering + TT (Ours)"),
]

#: P9 ablation study: (parent id, parent label, ablated id, ablation label, mechanism).
#: The generator emits one row per arm that actually has a raw CSV, so the table is
#: safe to regenerate while the sweep is still in progress.
E6_ID = "E6_SyncTopology_Bounded_Expectimax"
E7_ID = "E7_AsyncPondering_Expectimax"

ABLATION_ARMS = [
    (E6_ID, "E6: full", f"{E6_ID}_ablate_no_horizon", "E6 $-$ horizon pruning", "N1 value-aware freeze"),
    (E6_ID, "E6: full", f"{E6_ID}_ablate_no_inference", "E6 $-$ ghost inference", "P7 Bayesian chance model"),
    (E7_ID, "E7: full", f"{E7_ID}_ablate_no_horizon", "E7 $-$ horizon pruning", "N1 value-aware freeze"),
    (E7_ID, "E7: full", f"{E7_ID}_ablate_no_inference", "E7 $-$ ghost inference", "P7 Bayesian chance model"),
    (E7_ID, "E7: full", f"{E7_ID}_ablate_no_tt", "E7 $-$ TT probe", "P6 hash-gated transposition table"),
    (E7_ID, "E7: full", f"{E7_ID}_ablate_no_pondering", "E7 $-$ pondering", "P6 worker pondering"),
    (E6_ID, "E6: full", f"{E6_ID}_ablate_no_tuning", "E6 $-$ tuned weights", "P8 weight record"),
    (E7_ID, "E7: full", f"{E7_ID}_ablate_no_tuning", "E7 $-$ tuned weights", "P8 weight record"),
    (E6_ID, "E6: full", f"{E6_ID}_ablate_no_hysteresis", "E6 $-$ hysteresis", "P3 FSM v2 hysteresis"),
    (E6_ID, "E6: full", f"{E6_ID}_ablate_no_guard", "E6 $-$ guard", "P3 oscillation guard"),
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
    rewards_a: np.ndarray,
    wins_a: np.ndarray,
    rewards_b: np.ndarray,
    wins_b: np.ndarray,
    seeds_a=None,
    seeds_b=None,
) -> dict:
    """Paired statistics between two arms.

    When both `seeds_*` arrays are supplied the rows are aligned on the **seed**
    (not on file order), so two arms with different episode counts or a resumed
    partial run are still compared on identical games.  Without seeds the legacy
    positional alignment is used.
    """
    if seeds_a is not None and seeds_b is not None:
        index_b = {int(s): i for i, s in enumerate(seeds_b)}
        pairs = [(i, index_b[int(s)]) for i, s in enumerate(seeds_a) if int(s) in index_b]
        if pairs:
            ia = np.asarray([i for i, _ in pairs], dtype=np.int64)
            ib = np.asarray([j for _, j in pairs], dtype=np.int64)
            rewards_a, wins_a = np.asarray(rewards_a)[ia], np.asarray(wins_a)[ia]
            rewards_b, wins_b = np.asarray(rewards_b)[ib], np.asarray(wins_b)[ib]

    n = min(len(rewards_a), len(rewards_b))
    if n < 2:
        return {
            "n": n,
            "t_stat": 0.0,
            "p_ttest": 1.0,
            "p_wilcoxon": 1.0,
            "cohens_d": 0.0,
            "p_mcnemar": 1.0,
            "p_2prop": 1.0,
            "mean_diff": 0.0,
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


def _csv_path(agent_id: str, layout_name: str, ghost_type: str = "random") -> Path | None:
    """Resolves the raw CSV for an arm, preferring `results/raw/`."""
    suffix = "" if ghost_type == "random" else f"_{ghost_type}"
    fname = f"{agent_id}_{layout_name}{suffix}.csv"
    csv_path = RAW_DIR / fname
    if not csv_path.exists():
        csv_path = RESULTS_DIR / fname
    return csv_path if csv_path.exists() else None


def load_csv_record(agent_id: str, layout_name: str, ghost_type: str = "random") -> dict | None:
    csv_path = _csv_path(agent_id, layout_name, ghost_type)
    if csv_path is None:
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
    seeds_seen = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seeds_seen.append(int(float(row["seed"])) if row.get("seed") not in (None, "") else -1)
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
        "seeds": np.asarray(seeds_seen, dtype=np.int64),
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
    _ensure_utf8_stdout()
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
                st = compute_paired_tests(
                    rec["rewards"], rec["wins"], ref_rec["rewards"], ref_rec["wins"],
                    rec.get("seeds"), ref_rec.get("seeds"),
                )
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
        f"\\label{{tab:main_benchmark_results{'' if ghost_type == 'random' else '_' + ghost_type}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccccc}",
        "\\toprule",
        "\\textbf{Layout} & \\textbf{Agent Architecture} & $N$ & \\textbf{Mean Reward $\\pm$ SE} & \\textbf{Win (\\%) [95\\% CI]} & \\textbf{Steps/Win} & \\textbf{Revisit (\\%)} & \\textbf{Mean DT (ms)} & \\textbf{P95 DT (ms)} & \\textbf{Viol. (\\%)} & \\textbf{Cohen's $d$} \\\\",
        "\\midrule",
    ]

    emitted_layouts = 0
    for lay in LAYOUT_ORDER:
        lay_data = data_by_layout[lay]
        if not lay_data:
            continue
        if emitted_layouts:
            tex_lines.append("\\midrule")
        emitted_layouts += 1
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
                st = compute_paired_tests(
                    rec["rewards"], rec["wins"], ref_rec["rewards"], ref_rec["wins"],
                    rec.get("seeds"), ref_rec.get("seeds"),
                )
                sig = _sig_marker(st["p_wilcoxon"])
                d_col = f"${st['cohens_d']:+.2f}${sig}"
            else:
                d_col = "Ref." if agent_id == ref_agent_id else "---"

            tex_lines.append(
                f"{lay_col} & {label_tex} & {rec['n']} & {rew_val} & {win_val} & {stw_tex} & "
                f"{rec['revisit_pct']:.1f}\\% & {rec['dt_mean']:.2f} & {rec['dt_p95']:.2f} & {viol_str} & {d_col} \\\\"
            )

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


def generate_ablation_table(ref_agent_id: str, tex_out_path: Path, ghost_type: str = "random") -> int:
    """Emits the P9 ablation study table (one row per ablated component vs its full arm).

    The main table answers "which architecture wins"; this one answers "which
    mechanism inside it matters".  Rows are emitted only for arms whose raw CSV
    exists, and a row is skipped when its full-arm parent is missing, so a partially
    completed sweep still produces a truthful table instead of a fabricated one.

    Returns the number of ablation rows written.
    """
    _ensure_utf8_stdout()
    rows = []
    for lay in LAYOUT_ORDER:
        for parent_id, parent_label, ablated_id, ablated_label, mechanism in ABLATION_ARMS:
            parent = load_csv_record(parent_id, lay, ghost_type=ghost_type)
            ablated = load_csv_record(ablated_id, lay, ghost_type=ghost_type)
            if parent is None or ablated is None:
                continue
            st = compute_paired_tests(
                ablated["rewards"], ablated["wins"], parent["rewards"], parent["wins"],
                ablated.get("seeds"), parent.get("seeds"),
            )
            rows.append(
                {
                    "layout": lay,
                    "parent_label": parent_label,
                    "label": ablated_label,
                    "mechanism": mechanism,
                    "ablated_id": ablated_id,
                    "parent_id": parent_id,
                    "n": ablated["n"],
                    "win": ablated["win_rate"],
                    "ci_low": ablated["win_ci_low"],
                    "ci_high": ablated["win_ci_high"],
                    "d_win": ablated["win_rate"] - parent["win_rate"],
                    "p": st["p_mcnemar"],
                    "d_reward": st["mean_diff"],
                    "dt": ablated["dt_mean"],
                    "d_dt": ablated["dt_mean"] - parent["dt_mean"],
                }
            )

    lines = [
        "% ===========================================================================",
        "% AUTO-GENERATED IEEE BOOKTABS ABLATION TABLE - COPY DIRECTLY INTO OVERLEAF",
        "% Table is empty when no ablation arm has been benchmarked yet (never faked).",
        "% ===========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Component Ablation of the Proposed Architectures (Paired Episodes). "
        "$\\Delta$ is measured against the corresponding full model; see the source-CSV "
        "provenance comments below for exactly which run each row came from.}",
        "\\label{tab:ablation_study" + ("" if ghost_type == "random" else "_" + ghost_type) + "}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllccccccc}",
        "\\toprule",
        "\\textbf{Layout} & \\textbf{Full Model} & \\textbf{Ablated Component} & $N$ & "
        "\\textbf{Win (\\%) [95\\% CI]} & \\textbf{$\\Delta$Win (pp)} & \\textbf{McNemar $p$} & "
        "\\textbf{$\\Delta$Reward} & \\textbf{DT (ms)} & \\textbf{$\\Delta$DT (ms)} \\\\",
        "\\midrule",
    ]

    emitted_layouts = 0
    for lay in LAYOUT_ORDER:
        lay_rows = [r for r in rows if r["layout"] == lay]
        if not lay_rows:
            continue
        if emitted_layouts:
            lines.append("\\midrule")
        emitted_layouts += 1
        for i, r in enumerate(lay_rows):
            lay_col = (
                f"\\multirow{{{len(lay_rows)}}}{{*}}{{\\texttt{{{lay}}}}}" if i == 0 else ""
            )
            sig = _sig_marker(r["p"])
            p_tex = f"{r['p']:.3f}{sig}" if r["p"] >= 0.001 else "$<$0.001$^{***}$"
            lines.append(
                f"{lay_col} & {r['parent_label']} & {r['label']} & {r['n']} & "
                f"{r['win']:.1f}\\% [{r['ci_low']:.1f}, {r['ci_high']:.1f}] & "
                f"{r['d_win']:+.1f} & {p_tex} & {r['d_reward']:+.1f} & "
                f"{r['dt']:.2f} & {r['d_dt']:+.2f} \\\\"
            )

    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    lines.append("")
    lines.append("% ---- row provenance (source CSV + mtime; verify freshness before citing) ----")
    for r in rows:
        p = _csv_path(r["ablated_id"], r["layout"], ghost_type=ghost_type)
        if p is None:  # pragma: no cover - row exists only when the file does
            continue
        stamp = datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")
        lines.append(f"% {r['layout']:<18} {r['ablated_id']:<52} {stamp}  {p.name}")
    if not rows:
        lines.append("% (no ablation arm has been benchmarked yet)")

    tex_out_path.parent.mkdir(parents=True, exist_ok=True)
    tex_out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] IEEE ablation table exported to: {tex_out_path} ({len(rows)} rows)")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis & IEEE LaTeX table generator")
    parser.add_argument("--ref", type=str, default="E4_FSM_FastBounded_Expectimax", help="ID agen referensi")
    parser.add_argument("--ghost", type=str, default="random", choices=["random", "directional"])
    parser.add_argument(
        "--export-tex",
        type=str,
        default=None,
        help="Lokasi file output LaTeX (.tex); default results/ieee_tables.tex (+ _directional)",
    )
    parser.add_argument(
        "--ablation-tex",
        type=str,
        default=None,
        help="Lokasi tabel ablasi P9; default results/ieee_ablation_tables.tex (+ _directional)",
    )
    args = parser.parse_args()

    # DirectionalGhost runs must not overwrite the RandomGhost tables, otherwise the
    # paper could silently cite the wrong ghost policy.
    ghost_suffix = "" if args.ghost == "random" else f"_{args.ghost}"
    tex_path = Path(args.export_tex) if args.export_tex else RESULTS_DIR / f"ieee_tables{ghost_suffix}.tex"
    abl_path = (
        Path(args.ablation_tex)
        if args.ablation_tex
        else RESULTS_DIR / f"ieee_ablation_tables{ghost_suffix}.tex"
    )
    generate_analysis(args.ref, tex_path, ghost_type=args.ghost)
    generate_ablation_table(args.ref, abl_path, ghost_type=args.ghost)


if __name__ == "__main__":
    main()