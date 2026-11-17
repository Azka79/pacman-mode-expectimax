"""Compact two-table IEEE summary for the four core agents (E1, E4, E6, E7).

Motivation: `results/ieee_tables.tex` carries all thirteen architectures plus the
classical baselines, which is right for an appendix but too heavy to paste as the
manuscript's headline table.  This module emits a self-contained
`results/ieee_compact_tables.tex` with exactly two `table*` floats:

  Table I   main comparison  - RandomGhost, 3 layouts, E1/E4/E6/E7
  Table II  (a) component ablation of E6/E7, (b) DirectionalGhost generalisation

Nothing is hard-coded: every number is recomputed from the same per-episode CSVs
(`results/raw/*.csv`, seeds 1000-1099) through `experiments.stat_analysis`, so the
compact tables can never drift away from the long ones.  A row whose CSV is
missing is skipped and reported, never fabricated.

Usage:
    python -m experiments.compact_tables [--out results/ieee_compact_tables.tex]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments import stat_analysis as sa

RESULTS_DIR = sa.RESULTS_DIR

#: Four core agents only: (agent id, LaTeX label).
CORE_AGENTS = [
    ("E1_Expectimax_D2_NoFSM", "E1: Expectimax ($d{=}2$, no FSM)"),
    ("E4_FSM_FastBounded_Expectimax", "E4: Fast Topology-Bounded"),
    ("E6_SyncTopology_Bounded_Expectimax", "E6: Sync Topology-Bounded (ours)"),
    ("E7_AsyncPondering_Expectimax", "E7: Async Pondering + TT (ours)"),
]
REF_ID = "E4_FSM_FastBounded_Expectimax"

MAIN_LAYOUTS = ["smallClassic", "mediumClassic", "originalClassic"]
#: DirectionalGhost was only run on the two larger layouts, and only for E4/E6/E7.
DIRECTIONAL_LAYOUTS = ["mediumClassic", "originalClassic"]
DIRECTIONAL_AGENTS = CORE_AGENTS[1:]

#: Ablation mechanisms actually benchmarked at P9: (parent id, parent tag, arm id, mechanism).
ABLATION_MECHANISMS = [
    (sa.E6_ID, "E6", f"{sa.E6_ID}_ablate_no_horizon", "horizon pruning"),
    (sa.E7_ID, "E7", f"{sa.E7_ID}_ablate_no_tt", "TT probe"),
    (sa.E7_ID, "E7", f"{sa.E7_ID}_ablate_no_pondering", "pondering"),
]

MISSING: list[str] = []


def _p_tex(p: float) -> str:
    """Compact p-value with the usual significance stars (as superscripts)."""
    stars = sa._sig_marker(p)
    sup = f"$^{{{stars}}}$" if stars else ""
    if p < 0.001:
        return f"$<$0.001{sup}"
    return f"{p:.3f}{sup}"


def _bold(value: float, best: float) -> bool:
    return abs(value - best) < 1e-9


def _main_row_block(lay: str, ref: dict | None) -> list[str]:
    """One layout block: 4 rows, with `multirow` on the first one."""
    records = []
    for agent_id, label in CORE_AGENTS:
        rec = sa.load_csv_record(agent_id, lay, ghost_type="random")
        if rec is None:
            MISSING.append(f"{agent_id}_{lay}.csv")
            continue
        records.append((agent_id, label, rec))
    if not records:
        return []

    best_reward = max(r["reward_mean"] for *_, r in records)
    best_win = max(r["win_rate"] for *_, r in records)
    best_dt = min(r["dt_mean"] for *_, r in records)
    best_rev = min(r["revisit_pct"] for *_, r in records)

    lines = []
    for idx, (agent_id, label, rec) in enumerate(records):
        lay_col = (
            f"\\multirow{{{len(records)}}}{{*}}{{\\texttt{{{lay}}}}}"
            if idx == 0
            else ""
        )

        reward = f"{rec['reward_mean']:.1f} $\\pm$ {rec['reward_se']:.1f}"
        if _bold(rec["reward_mean"], best_reward):
            reward = f"\\textbf{{{reward}}}"

        win = f"{rec['win_rate']:.1f}\\% [{rec['win_ci_low']:.1f}, {rec['win_ci_high']:.1f}]"
        if _bold(rec["win_rate"], best_win):
            win = f"\\textbf{{{win}}}"

        rev = f"{rec['revisit_pct']:.2f}"
        if _bold(rec["revisit_pct"], best_rev):
            rev = f"\\textbf{{{rev}}}"

        dt = f"{rec['dt_mean']:.2f}"
        if _bold(rec["dt_mean"], best_dt):
            dt = f"\\textbf{{{dt}}}"

        if agent_id == REF_ID or ref is None:
            d_win, p_col = "Ref.", "---"
        else:
            d_win = f"${rec['win_rate'] - ref['win_rate']:+.1f}$"
            st = sa.compute_paired_tests(
                rec["rewards"], rec["wins"], ref["rewards"], ref["wins"],
                rec.get("seeds"), ref.get("seeds"),
            )
            p_col = _p_tex(st["p_mcnemar"])

        lines.append(
            f"{lay_col} & {label} & {reward} & {win} & {d_win} & {p_col} & "
            f"{rev} & {dt} & {rec['dt_p95']:.2f} & {rec['viol_rate_pct']:.2f}\\% \\\\"
        )
    return lines


def generate_compact_main(out_path: Path) -> int:
    """Table I: RandomGhost main comparison, 3 layouts x 4 core agents."""
    body: list[str] = []
    emitted = 0
    for lay in MAIN_LAYOUTS:
        ref = sa.load_csv_record(REF_ID, lay, ghost_type="random")
        block = _main_row_block(lay, ref)
        if not block:
            continue
        if emitted:
            body.append("\\midrule")
        emitted += 1
        body.extend(block)
        if ref is None:  # pragma: no cover - E4 exists in every P9 arm set
            MISSING.append(f"{REF_ID}_{lay}.csv (reference arm)")

    lines = [
        "% ===========================================================================",
        "% TABLE I - COMPACT MAIN COMPARISON (E1/E4/E6/E7 only).",
        "% AUTO-GENERATED by `python -m experiments.compact_tables` from results/raw/*.csv.",
        "% Requires: \\usepackage{booktabs,multirow,graphicx}",
        "% ===========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Compact main comparison of the four core agents on held-out seeds "
        "1000--1099 ($N=100$ per cell, RandomGhost). Best value per layout in bold. "
        "$\\Delta$Win is measured against E4 on seed-aligned episodes, with McNemar "
        "significance markers ($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$). "
        "DT is Core~0 wall clock per move.}",
        "\\label{tab:compact_main_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\footnotesize",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "\\textbf{Layout} & \\textbf{Agent} & \\textbf{Reward $\\pm$ SE} & "
        "\\textbf{Win (\\%) [95\\% CI]} & \\textbf{$\\Delta$Win (pp)} & "
        "\\textbf{McNemar $p$} & \\textbf{Revisit (\\%)} & \\textbf{Mean DT (ms)} & "
        "\\textbf{P95 DT (ms)} & \\textbf{Viol. (\\%)} \\\\",
        "\\midrule",
    ]
    lines.extend(body)
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "",
            "{\\footnotesize \\textit{Note:} E6/E7 ran under the 40~ms real-time "
            "protocol; E1 is clock-free and E4 is fixed-depth, so both were measured "
            "with pacing off on the same held-out seeds (see the P9 caveats). All "
            "timings come from a 4-core laptop, not a Raspberry~Pi~5.}",
            "\\end{table*}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return emitted


def _ablation_rows() -> list[dict]:
    rows = []
    for lay in MAIN_LAYOUTS:
        for parent_id, parent_tag, ablated_id, mechanism in ABLATION_MECHANISMS:
            parent = sa.load_csv_record(parent_id, lay, ghost_type="random")
            ablated = sa.load_csv_record(ablated_id, lay, ghost_type="random")
            if parent is None or ablated is None:
                if parent is not None:
                    MISSING.append(f"{ablated_id}_{lay}.csv")
                continue
            st = sa.compute_paired_tests(
                ablated["rewards"], ablated["wins"], parent["rewards"], parent["wins"],
                ablated.get("seeds"), parent.get("seeds"),
            )
            rows.append(
                {
                    "layout": lay,
                    "parent_tag": parent_tag,
                    "mechanism": mechanism,
                    "win": ablated["win_rate"],
                    "ci_low": ablated["win_ci_low"],
                    "ci_high": ablated["win_ci_high"],
                    "d_win": ablated["win_rate"] - parent["win_rate"],
                    "p": st["p_mcnemar"],
                    "d_reward": st["mean_diff"],
                    "d_dt": ablated["dt_mean"] - parent["dt_mean"],
                }
            )
    return rows


def _directional_rows() -> list[dict]:
    rows = []
    for lay in DIRECTIONAL_LAYOUTS:
        ref = sa.load_csv_record(REF_ID, lay, ghost_type="directional")
        present = []
        for agent_id, label in DIRECTIONAL_AGENTS:
            rec = sa.load_csv_record(agent_id, lay, ghost_type="directional")
            if rec is None:
                MISSING.append(f"{agent_id}_{lay}_directional.csv")
                continue
            present.append((agent_id, label, rec))
        if not present:
            continue
        best_reward = max(r["reward_mean"] for *_, r in present)
        best_win = max(r["win_rate"] for *_, r in present)
        best_dt = min(r["dt_mean"] for *_, r in present)
        for agent_id, label, rec in present:
            if agent_id == REF_ID or ref is None:
                p_col = "Ref."
            else:
                st = sa.compute_paired_tests(
                    rec["rewards"], rec["wins"], ref["rewards"], ref["wins"],
                    rec.get("seeds"), ref.get("seeds"),
                )
                p_col = _p_tex(st["p_mcnemar"])
            reward = f"{rec['reward_mean']:.1f} $\\pm$ {rec['reward_se']:.1f}"
            if _bold(rec["reward_mean"], best_reward):
                reward = f"\\textbf{{{reward}}}"
            win = f"{rec['win_rate']:.1f}\\% [{rec['win_ci_low']:.1f}, {rec['win_ci_high']:.1f}]"
            if _bold(rec["win_rate"], best_win):
                win = f"\\textbf{{{win}}}"
            dt = f"{rec['dt_mean']:.2f}"
            if _bold(rec["dt_mean"], best_dt):
                dt = f"\\textbf{{{dt}}}"
            rows.append(
                {
                    "layout": lay,
                    "label": label,
                    "reward": reward,
                    "win": win,
                    "p": p_col,
                    "revisit": rec["revisit_pct"],
                    "dt": dt,
                    "p95": rec["dt_p95"],
                    "viol": rec["viol_rate_pct"],
                }
            )
    return rows


def generate_compact_ablation_generalisation(out_path: Path) -> tuple[int, int]:
    """Table II: panel (a) ablation rows, panel (b) DirectionalGhost rows."""
    abl = _ablation_rows()
    direc = _directional_rows()

    lines = [
        "",
        "% ===========================================================================",
        "% TABLE II - (a) COMPONENT ABLATION, (b) DIRECTIONALGHOST GENERALISATION.",
        "% AUTO-GENERATED by `python -m experiments.compact_tables` from results/raw/*.csv.",
        "% Ablation and directional arms ran with pacing disabled (tick 0).",
        "% ===========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Mechanism ablation and deterministic-ghost generalisation for the "
        "proposed agents ($N=100$ per cell, held-out seeds 1000--1099, pacing "
        "disabled). (a)~Removing one mechanism from its full model: $\\Delta$ columns "
        "are ablated minus full, so a negative $\\Delta$Win means the mechanism helps. "
        "(b)~DirectionalGhost generalisation (two ghosts on \\texttt{mediumClassic}, "
        "four on \\texttt{originalClassic}); no directional arm was run for E1. "
        "Bold marks the best value per layout. "
        "Markers as in Table~\\ref{tab:compact_main_results}; $p$ is McNemar against E4.}",
        "\\label{tab:compact_ablation_generalisation}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\footnotesize",
        "\\begin{tabular}{lllccccc}",
        "\\toprule",
        "\\multicolumn{8}{l}{\\textit{(a) Component ablation, RandomGhost}} \\\\",
        "\\midrule",
        "\\textbf{Layout} & \\textbf{Full model} & \\textbf{Removed} & "
        "\\textbf{Win (\\%) [95\\% CI]} & \\textbf{$\\Delta$Win (pp)} & "
        "\\textbf{McNemar $p$} & \\textbf{$\\Delta$Reward} & "
        "\\textbf{$\\Delta$DT (ms)} \\\\",
        "\\midrule",
    ]

    emitted = 0
    for lay in MAIN_LAYOUTS:
        lay_rows = [r for r in abl if r["layout"] == lay]
        if not lay_rows:
            continue
        if emitted:
            lines.append("\\midrule")
        emitted += 1
        for i, r in enumerate(lay_rows):
            lay_col = (
                f"\\multirow{{{len(lay_rows)}}}{{*}}{{\\texttt{{{lay}}}}}"
                if i == 0
                else ""
            )
            lines.append(
                f"{lay_col} & {r['parent_tag']} & $-$ {r['mechanism']} & "
                f"{r['win']:.1f}\\% [{r['ci_low']:.1f}, {r['ci_high']:.1f}] & "
                f"${r['d_win']:+.1f}$ & {_p_tex(r['p'])} & "
                f"${r['d_reward']:+.1f}$ & ${r['d_dt']:+.2f}$ \\\\"
            )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "",
            "\\vspace{6pt}",
            "{\\footnotesize \\textit{(b) DirectionalGhost generalisation}}",
            "",
            "\\resizebox{\\textwidth}{!}{%",
            "\\footnotesize",
            "\\begin{tabular}{llccccc}",
            "\\toprule",
            "\\textbf{Layout} & \\textbf{Agent} & \\textbf{Reward $\\pm$ SE} & "
            "\\textbf{Win (\\%) [95\\% CI]} & \\textbf{McNemar vs E4} & "
            "\\textbf{Revisit (\\%)} & \\textbf{DT mean / P95 (ms)} \\\\",
            "\\midrule",
        ]
    )

    emitted = 0
    for lay in DIRECTIONAL_LAYOUTS:
        lay_rows = [r for r in direc if r["layout"] == lay]
        if not lay_rows:
            continue
        if emitted:
            lines.append("\\midrule")
        emitted += 1
        for i, r in enumerate(lay_rows):
            lay_col = (
                f"\\multirow{{{len(lay_rows)}}}{{*}}{{\\texttt{{{lay}}}}}"
                if i == 0
                else ""
            )
            lines.append(
                f"{lay_col} & {r['label']} & {r['reward']} & {r['win']} & {r['p']} & "
                f"{r['revisit']:.2f} & {r['dt']} / {r['p95']:.2f} \\\\"
            )

    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(abl), len(direc)


def build(out_path: Path) -> tuple[int, int, int]:
    """Writes both tables into one file so a single \\input yields both floats."""
    MISSING.clear()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_one = out_path.with_name(out_path.name + ".part1.tmp")
    part_two = out_path.with_name(out_path.name + ".part2.tmp")
    try:
        n_main = generate_compact_main(part_one)
        n_abl, n_dir = generate_compact_ablation_generalisation(part_two)
        out_path.write_text(
            part_one.read_text(encoding="utf-8") + part_two.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    finally:
        for tmp in (part_one, part_two):
            if tmp.exists():
                tmp.unlink()
    return n_main, n_abl, n_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Compact 2-table IEEE summary (E1/E4/E6/E7)")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output .tex path (default results/ieee_compact_tables.tex)",
    )
    args = parser.parse_args()
    out = Path(args.out) if args.out else RESULTS_DIR / "ieee_compact_tables.tex"

    sa._ensure_utf8_stdout()
    n_main, n_abl, n_dir = build(out)

    print(f"[OK] compact tables -> {out}")
    print(f"     Table I  : {n_main} layouts x {len(CORE_AGENTS)} core agents")
    print(f"     Table II : {n_abl} ablation rows, {n_dir} directional rows")
    if MISSING:
        print("     skipped (no CSV): " + ", ".join(sorted(set(MISSING))))


if __name__ == "__main__":
    main()

