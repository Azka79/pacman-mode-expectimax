"""
Ekstraksi diagnostik lengkap (WIN/LOSE/STAL, Belief Accuracy, Mean Depth, Mode Share)
dan pembuat grafik vektor standar IEEEtran (.pdf + .png 300 DPI) dari results/paper2/*.jsonl.

Cara pakai:
  python benchmarks/generate_paper_assets.py --in-dir results/paper2 --out-dir results/paper2/figures
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Palet ramah buta warna (Okabe-Ito) yang konsisten di semua grafik
ROUTER_STYLE = {
    "fsm": {"label": "TB-FSM (Local)", "color": "#0072B2", "marker": "o"},
    "laya": {"label": "TB-LAYA (On-Device)", "color": "#009E73", "marker": "s"},
    "jev": {"label": "TB-JEV (Cloud)", "color": "#D55E00", "marker": "^"},
    "gd1": {"label": "TB-GD1 (Cloud)", "color": "#CC79A7", "marker": "D"},
}

LAYOUT_TITLES = {
    "small": "smallClassic (2 Ghosts)",
    "medium": "mediumClassic (2 Ghosts)",
    "original": "originalClassic (4 Ghosts)",
}


def setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,  # TrueType agar teks bisa dicari di PDF IEEE
            "ps.fonttype": 42,
        }
    )


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    by_seed: Dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "seed" in rec:
                by_seed[int(rec["seed"])] = rec
        except json.JSONDecodeError:
            continue
    return [by_seed[s] for s in sorted(by_seed.keys())]


def extract_diagnostics(label: str, records: List[dict]) -> Optional[dict]:
    n = len(records)
    if n == 0:
        return None

    wins = sum(1 for r in records if r.get("win"))
    stals = sum(1 for r in records if (not r.get("win")) and r.get("stalled"))
    loses = n - wins - stals

    scores = [float(r["score"]) for r in records]
    steps = [int(r["steps"]) for r in records]
    revisits = [float(r["revisit_pct"]) for r in records]
    dt_means = [float(r["mean_dt_ms"]) for r in records]
    dt_p95s = [float(r["p95_dt_ms"]) for r in records]
    dt_maxs = [float(r["max_dt_ms"]) for r in records]
    viols = [float(r["violation_pct"]) for r in records]
    depths = [float(r.get("mean_depth", 0.0)) for r in records]
    nodes = [float(r.get("mean_nodes", 0.0)) for r in records]
    beliefs = [float(r.get("belief_acc_pct", 0.0)) for r in records]
    emergs = [int(r.get("emergency_ticks", 0)) for r in records]
    calls = [int(r.get("api_calls", 0)) for r in records]
    costs = [float(r.get("cost_usd", 0.0)) for r in records]

    # Latensi panggilan router dari semua panggilan ok=True
    ok_lats: List[float] = []
    for r in records:
        for c in r.get("router_calls", []):
            if c.get("ok"):
                ok_lats.append(float(c.get("latency_ms", 0.0)))
    if ok_lats:
        api_mean_ms = float(np.mean(ok_lats))
    else:
        nz = [float(r["mean_api_ms"]) for r in records if int(r.get("api_calls", 0)) > 0]
        api_mean_ms = float(np.mean(nz)) if nz else 0.0

    # Distribusi mode gabungan seluruh langkah
    mode_totals = {"collect": 0, "evade": 0, "capsule": 0, "hunt": 0}
    for r in records:
        mc = r.get("mode_counts", {}) or {}
        for m in mode_totals:
            mode_totals[m] += int(mc.get(m, 0))
    total_mode_ticks = max(1, sum(mode_totals.values()))
    mode_pct = {m: 100.0 * mode_totals[m] / total_mode_ticks for m in mode_totals}

    return {
        "label": label,
        "n": n,
        "win_pct": 100.0 * wins / n,
        "lose_pct": 100.0 * loses / n,
        "stal_pct": 100.0 * stals / n,
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "steps_mean": float(np.mean(steps)),
        "revisit_mean": float(np.mean(revisits)),
        "dt_mean": float(np.mean(dt_means)),
        "dt_p95": float(np.mean(dt_p95s)),
        "dt_max": float(np.max(dt_maxs)),
        "viol_mean": float(np.mean(viols)),
        "depth_mean": float(np.mean(depths)),
        "nodes_mean": float(np.mean(nodes)),
        "belief_mean": float(np.mean(beliefs)),
        "emerg_mean": float(np.mean(emergs)),
        "calls_mean": float(np.mean(calls)),
        "api_mean_ms": api_mean_ms,
        "cost_total": sum(costs),
        "mode_collect_pct": mode_pct["collect"],
        "mode_evade_pct": mode_pct["evade"],
        "mode_capsule_pct": mode_pct["capsule"],
        "mode_hunt_pct": mode_pct["hunt"],
        # Simpan array mentah per episode untuk boxplot
        "raw_dt_means": dt_means,
        "raw_dt_p95s": dt_p95s,
        "raw_dt_maxs": dt_maxs,
    }


def print_and_save_diagnostics(rows: List[dict], out_dir: Path) -> None:
    print("\n" + "=" * 138)
    print(
        f"{'Run Label':<32} | {'N':>3} | {'WIN%':>5} | {'LOSE%':>5} | {'STAL%':>5} | "
        f"{'Steps':>5} | {'Depth':>5} | {'Bel%':>5} | {'Emrg':>4} | "
        f"{'Col%':>5} | {'Eva%':>5} | {'Cap%':>5} | {'Hnt%':>5}"
    )
    print("-" * 138)
    for d in rows:
        print(
            f"{d['label']:<32} | {d['n']:3d} | {d['win_pct']:5.1f} | {d['lose_pct']:5.1f} | "
            f"{d['stal_pct']:5.1f} | {d['steps_mean']:5.1f} | {d['depth_mean']:5.2f} | "
            f"{d['belief_mean']:5.1f} | {d['emerg_mean']:4.1f} | "
            f"{d['mode_collect_pct']:5.1f} | {d['mode_evade_pct']:5.1f} | "
            f"{d['mode_capsule_pct']:5.1f} | {d['mode_hunt_pct']:5.1f}"
        )
    print("=" * 138)

    # Simpan CSV bersih (tanpa array mentah)
    csv_path = out_dir / "diagnostics_summary.csv"
    scalar_keys = [k for k in rows[0].keys() if not k.startswith("raw_")]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scalar_keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(r[k], 3) if isinstance(r[k], float) else r[k] for k in scalar_keys})

    # Simpan tabel diagnostik LaTeX IEEE
    tex_path = out_dir / "diagnostics_table.tex"
    lines = [
        "% Auto-generated diagnostic table (WIN/LOSE/STAL, Belief Accuracy, Depth)",
        "\\begin{tabular}{lccccccc}",
        "\\hline",
        "Configuration & WIN (\\%) & LOSE (\\%) & STAL (\\%) & Steps & Depth & Belief (\\%) & Emerg./Ep \\\\",
        "\\hline",
    ]
    for d in rows:
        nm = d["label"].replace("_", "\\_")
        lines.append(
            f"{nm} & {d['win_pct']:.1f} & {d['lose_pct']:.1f} & {d['stal_pct']:.1f} & "
            f"{d['steps_mean']:.1f} & {d['depth_mean']:.2f} & {d['belief_mean']:.1f} & {d['emerg_mean']:.1f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}"])
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Diagnostik tersimpan di {csv_path} dan {tex_path}")


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Grafik tersimpan: {pdf_path} & {png_path}")


def plot_fig1_pareto(data_map: Dict[str, dict], out_dir: Path) -> None:
    """Fig 1: Win Rate vs. Router Latency (log scale) di 3 layout."""
    layouts = ["small", "medium", "original"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), sharey=True)

    for ax, lay in zip(axes, layouts):
        points = [
            ("fsm", f"{lay}_mixed_tb_fsm", "choice"),
            ("jev", f"{lay}_mixed_tb_jev_choice", "choice"),
            ("gd1", f"{lay}_mixed_tb_gd1_choice", "choice"),
            ("laya", f"{lay}_mixed_tb_laya_choice", "choice"),
        ]
        for rkey, file_key, _ in points:
            d = data_map.get(file_key)
            if not d:
                continue
            st = ROUTER_STYLE[rkey]
            # FSM berjalan sinkron (<0.05 ms); diposisikan di 0.1 ms pada sumbu log
            x_val = 0.1 if rkey == "fsm" else max(0.1, d["api_mean_ms"])
            y_val = d["win_pct"]
            ax.scatter(
                x_val,
                y_val,
                color=st["color"],
                marker=st["marker"],
                s=52,
                edgecolors="black",
                linewidths=0.6,
                zorder=4,
                label=st["label"] if lay == "small" else None,
            )
            # Label nilai persentase di dekat titik
            offset_y = 3.5 if y_val < 82 else -7.5
            ax.annotate(
                f"{y_val:.0f}%",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(0, offset_y),
                ha="center",
                fontsize=7.2,
                color=st["color"],
                fontweight="bold",
            )

        # Sorot TB-LAYA (probs) pada originalClassic untuk menunjukkan efek hedging
        if lay == "original" and "original_mixed_tb_laya_probs" in data_map:
            dp = data_map["original_mixed_tb_laya_probs"]
            ax.scatter(
                dp["api_mean_ms"],
                dp["win_pct"],
                facecolors="none",
                edgecolors=ROUTER_STYLE["laya"]["color"],
                marker="s",
                s=65,
                linewidths=1.2,
                zorder=5,
                label="TB-LAYA (probs)",
            )
            ax.annotate(
                f"probs: {dp['win_pct']:.0f}%",
                (dp["api_mean_ms"], dp["win_pct"]),
                textcoords="offset points",
                xytext=(-22, 6),
                ha="center",
                fontsize=6.8,
                color=ROUTER_STYLE["laya"]["color"],
            )

        ax.axvline(40.0, color="#666666", linestyle=":", linewidth=0.9, zorder=2)
        if lay == "small":
            ax.text(46.0, 12.0, "40 ms\n(25 Hz)", fontsize=6.6, color="#555555")

        ax.set_xscale("log")
        ax.set_xlim(0.04, 6500)
        ax.set_xticks([0.1, 10, 500, 3000])
        ax.set_xticklabels(["<0.1\n(FSM)", "10", "500", "3000"])
        ax.set_ylim(10, 96)
        ax.set_title(LAYOUT_TITLES[lay])
        ax.set_xlabel("Policy Router Latency (ms, log)")
        ax.grid(True, which="major")

    axes[0].set_ylabel("Win Rate (%) [N=100]")
    handles, labels = axes[0].get_legend_handles_labels()
    # Ambil handle tambahan dari panel original jika ada
    h2, l2 = axes[2].get_legend_handles_labels()
    handles.extend(h2)
    labels.extend(l2)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(labels),
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.35,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_pareto_latency_winrate")


def plot_fig2_realtime_dt(data_map: Dict[str, dict], out_dir: Path) -> None:
    """Fig 2: Distribusi per-episode Mean, P95, dan Max Local DT vs batas 40 ms (originalClassic)."""
    keys = [
        ("TB-FSM", "original_mixed_tb_fsm"),
        ("TB-LAYA\n(choice)", "original_mixed_tb_laya_choice"),
        ("TB-LAYA\n(probs)", "original_mixed_tb_laya_probs"),
        ("TB-JEV\n(choice)", "original_mixed_tb_jev_choice"),
        ("TB-GD1\n(choice)", "original_mixed_tb_gd1_choice"),
    ]
    present = [(lbl, data_map[k]) for lbl, k in keys if k in data_map]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(3.55, 2.55))  # Single-column IEEE
    x = np.arange(len(present))
    width = 0.25

    mean_data = [d["raw_dt_means"] for _, d in present]
    p95_data = [d["raw_dt_p95s"] for _, d in present]
    max_data = [d["raw_dt_maxs"] for _, d in present]

    bp1 = ax.boxplot(
        mean_data,
        positions=x - width,
        widths=width * 0.85,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 0.9},
        boxprops={"facecolor": "#56B4E9", "linewidth": 0.6},
        whiskerprops={"linewidth": 0.6},
        capprops={"linewidth": 0.6},
    )
    bp2 = ax.boxplot(
        p95_data,
        positions=x,
        widths=width * 0.85,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 0.9},
        boxprops={"facecolor": "#E69F00", "linewidth": 0.6},
        whiskerprops={"linewidth": 0.6},
        capprops={"linewidth": 0.6},
    )
    bp3 = ax.boxplot(
        max_data,
        positions=x + width,
        widths=width * 0.85,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.45, "color": "#D55E00"},
        medianprops={"color": "black", "linewidth": 0.9},
        boxprops={"facecolor": "#D55E00", "alpha": 0.75, "linewidth": 0.6},
        whiskerprops={"linewidth": 0.6},
        capprops={"linewidth": 0.6},
    )

    ax.axhline(40.0, color="#B22222", linestyle="--", linewidth=1.1, label="25 Hz Deadline (40 ms)")
    ax.axhline(10.0, color="#444444", linestyle=":", linewidth=0.8, label="Search Budget (10 ms)")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in present])
    ax.set_ylim(0, 44)
    ax.set_ylabel("Per-Episode Local DT (ms)")
    ax.set_title("Real-Time Isolation on Pi 5 (originalClassic)")
    ax.grid(True, axis="y")

    legend_handles = [
        bp1["boxes"][0],
        bp2["boxes"][0],
        bp3["boxes"][0],
        plt.Line2D([0], [0], color="#B22222", linestyle="--", linewidth=1.1),
    ]
    ax.legend(
        legend_handles,
        ["Ep. Mean", "Ep. P95", "Ep. Max", "40 ms Limit"],
        loc="upper right",
        ncol=2,
        framealpha=0.9,
        fontsize=6.8,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_realtime_dt_distribution")


def plot_fig3_ablation_choice_vs_probs(data_map: Dict[str, dict], out_dir: Path) -> None:
    """Fig 3: Ablasi choice vs probs pada originalClassic (Win Rate & Revisit Ratio)."""
    routers = [
        ("TB-LAYA\n(2755 ms)", "laya"),
        ("TB-JEV\n(564 ms)", "jev"),
        ("TB-GD1\n(696 ms)", "gd1"),
    ]
    choice_wins, probs_wins = [], []
    choice_revs, probs_revs = [], []
    labels = []

    for lbl, rk in routers:
        dc = data_map.get(f"original_mixed_tb_{rk}_choice")
        dp = data_map.get(f"original_mixed_tb_{rk}_probs")
        if dc and dp:
            labels.append(lbl)
            choice_wins.append(dc["win_pct"])
            probs_wins.append(dp["win_pct"])
            choice_revs.append(dc["revisit_mean"])
            probs_revs.append(dp["revisit_mean"])

    if not labels:
        return

    fsm = data_map.get("original_mixed_tb_fsm")
    x = np.arange(len(labels))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.5))

    # Panel A: Win Rate
    b1 = ax1.bar(x - w / 2, choice_wins, w, label="Discrete (choice)", color="#0072B2", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, probs_wins, w, label="Probability Blending (probs)", color="#009E73", edgecolor="black", linewidth=0.5)
    if fsm:
        ax1.axhline(fsm["win_pct"], color="#333333", linestyle="--", linewidth=0.9, label=f"TB-FSM Baseline ({fsm['win_pct']:.0f}%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 58)
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_title("(a) Win Rate: Discrete vs. Blended Weights")
    ax1.grid(True, axis="y")

    # Panel B: Revisit Ratio
    b3 = ax2.bar(x - w / 2, choice_revs, w, color="#0072B2", edgecolor="black", linewidth=0.5)
    b4 = ax2.bar(x + w / 2, probs_revs, w, color="#009E73", edgecolor="black", linewidth=0.5)
    if fsm:
        ax2.axhline(fsm["revisit_mean"], color="#333333", linestyle="--", linewidth=0.9)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.2)

    # Anotasi penurunan signifikan TB-LAYA (p=0.0003)
    ax2.annotate(
        "p = 0.0003***",
        xy=(x[0] + w / 2, probs_revs[0] + 0.55),
        xytext=(x[0], max(choice_revs[0], probs_revs[0]) + 1.15),
        ha="center",
        fontsize=7.2,
        fontweight="bold",
        color="#00664B",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 10.2)
    ax2.set_ylabel("Revisit Ratio (%) [Lower is Better]")
    ax2.set_title("(b) Trajectory Oscillation (Revisit Ratio)")
    ax2.grid(True, axis="y")

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_ablation_choice_vs_probs")


def plot_fig4_outcome_breakdown(data_map: Dict[str, dict], out_dir: Path) -> None:
    """Fig 4: Stacked bar rincian WIN / LOSE / STAL pada originalClassic."""
    order = [
        ("TB-FSM", "original_mixed_tb_fsm"),
        ("TB-LAYA\n(probs)", "original_mixed_tb_laya_probs"),
        ("TB-LAYA\n(choice)", "original_mixed_tb_laya_choice"),
        ("TB-GD1\n(choice)", "original_mixed_tb_gd1_choice"),
        ("TB-GD1\n(probs)", "original_mixed_tb_gd1_probs"),
        ("TB-JEV\n(choice)", "original_mixed_tb_jev_choice"),
    ]
    present = [(lbl, data_map[k]) for lbl, k in order if k in data_map]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(3.55, 2.45))  # Single-column IEEE
    x = np.arange(len(present))
    wins = np.array([d["win_pct"] for _, d in present])
    loses = np.array([d["lose_pct"] for _, d in present])
    stals = np.array([d["stal_pct"] for _, d in present])

    ax.bar(x, wins, width=0.58, label="WIN", color="#009E73", edgecolor="black", linewidth=0.5)
    ax.bar(x, loses, width=0.58, bottom=wins, label="LOSE (Caught)", color="#D55E00", edgecolor="black", linewidth=0.5)
    ax.bar(x, stals, width=0.58, bottom=wins + loses, label="STAL (No Progress)", color="#F0E442", edgecolor="black", linewidth=0.5)

    for i in range(len(present)):
        if wins[i] >= 10:
            ax.text(x[i], wins[i] / 2, f"{wins[i]:.0f}%", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
        if loses[i] >= 10:
            ax.text(x[i], wins[i] + loses[i] / 2, f"{loses[i]:.0f}%", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
        if stals[i] >= 6:
            ax.text(x[i], wins[i] + loses[i] + stals[i] / 2, f"{stals[i]:.0f}%", ha="center", va="center", fontsize=6.5, color="black")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in present], fontsize=7.0)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Episode Outcome (%)")
    ax.set_title("Outcome Breakdown (originalClassic, N=100)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=6.8)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_outcome_breakdown")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Paper 2 diagnostics and IEEE figures.")
    parser.add_argument("--in-dir", default="results/paper2", help="Direktori file .jsonl")
    parser.add_argument("--out-dir", default="results/paper2/figures", help="Direktori output grafik & CSV")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_ieee_style()

    jsonl_files = sorted(in_dir.glob("*_mixed_*.jsonl"))
    if not jsonl_files:
        raise SystemExit(f"Tidak ditemukan file '*_mixed_*.jsonl' di {in_dir}")

    rows: List[dict] = []
    data_map: Dict[str, dict] = {}
    for p in jsonl_files:
        recs = load_jsonl(p)
        diag = extract_diagnostics(p.stem, recs)
        if diag:
            rows.append(diag)
            data_map[p.stem] = diag

    print_and_save_diagnostics(rows, out_dir)
    plot_fig1_pareto(data_map, out_dir)
    plot_fig2_realtime_dt(data_map, out_dir)
    plot_fig3_ablation_choice_vs_probs(data_map, out_dir)
    plot_fig4_outcome_breakdown(data_map, out_dir)


if __name__ == "__main__":
    main()