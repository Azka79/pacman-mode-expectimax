"""
Ekstraksi diagnostik lengkap (Win/Lose/Stalled, Belief Accuracy, Mean Depth, Mode Share)
dan pembuat grafik vektor standar publikasi IEEEtran (.pdf vektor + .png 600 DPI)
dari results/paper2/*.jsonl menggunakan palet warna Viridis yang seragam.

Standar IEEEtran & gaya visual yang diterapkan:
- Lebar 1 kolom IEEEtran = 3.5 inci (88.9 mm)
- Resolusi PNG = 600 DPI + PDF vektor TrueType (pdf.fonttype=42)
- Font serif Times New Roman (7.2-8.5 pt skala 1:1)
- Subplot disusun vertikal dengan label (a), (b), (c)
- Seluruh legend diletakkan di bagian bawah di luar plot secara konsisten
- Palet warna seragam Viridis 4-stop (lime, emerald teal, deep teal-blue, deep purple)
- Pemisahan ketat: Fig. 1, 2, 4 khusus 4 metode utama (choice); Fig. 3 khusus ablasi (choice vs probs)

Cara pakai:
  python benchmarks/generate_paper_assets.py --in-dir results/paper2 --out-dir results/paper2/figures
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


# Konstanta standar IEEEtran (single-column = 3.5 in, line/combo art = 600 DPI)
IEEE_COL_W = 3.5
IEEE_DPI = 600

# Palet Viridis 4-stop (konsisten dengan grafik referensi: lime -> teal -> blue -> purple)
VIRIDIS_LIME = "#95D840"
VIRIDIS_TEAL = "#20A387"
VIRIDIS_BLUE = "#287D8E"
VIRIDIS_PURPLE = "#453781"
VIRIDIS_DARK = "#2B2B2B"

# Urutan dan gaya router seragam di seluruh figur
ROUTER_ORDER = ("fsm", "laya", "jev", "gd1")
ROUTER_STYLE = {
    "fsm": {
        "short": "TB-FSM",
        "label": "TB-FSM (Ref.)",
        "color": VIRIDIS_PURPLE,
        "marker": "o",
    },
    "laya": {
        "short": "TB-LAYA",
        "label": "TB-LAYA (On-Device)",
        "color": VIRIDIS_BLUE,
        "marker": "s",
    },
    "jev": {
        "short": "TB-JEV",
        "label": "TB-JEV (Cloud)",
        "color": VIRIDIS_TEAL,
        "marker": "^",
    },
    "gd1": {
        "short": "TB-GD1",
        "label": "TB-GD1 (Cloud)",
        "color": VIRIDIS_LIME,
        "marker": "D",
    },
}

LAYOUT_PANELS = [
    ("small", "(a) smallClassic (2 Ghosts)"),
    ("medium", "(b) mediumClassic (2 Ghosts)"),
    ("original", "(c) originalClassic (4 Ghosts)"),
]


def setup_ieee_style() -> None:
    """Mengatur tipografi, bingkai, dan gaya visual bersih berstandar IEEEtran."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#222222",
            "axes.axisbelow": True,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "grid.color": "#BDBDBD",
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.30,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,  # TrueType embedding (IEEE PDF eXpress compliant)
            "ps.fonttype": 42,
        }
    )


def add_bottom_legend(
    ax: plt.Axes,
    handles: Sequence,
    ncol: int,
    y_offset: float,
    labels: Optional[Sequence[str]] = None,
) -> None:
    """Menempatkan legend seragam di bagian bawah di luar area plot."""
    kwargs = dict(
        loc="upper center",
        bbox_to_anchor=(0.5, y_offset),
        ncol=ncol,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        edgecolor="#CCCCCC",
        fancybox=False,
        borderpad=0.38,
        labelspacing=0.35,
        columnspacing=0.95,
        handlelength=1.45,
        handletextpad=0.45,
    )
    if labels is not None:
        leg = ax.legend(handles, labels, **kwargs)
    else:
        leg = ax.legend(handles=handles, **kwargs)
    leg.get_frame().set_linewidth(0.6)


def load_jsonl(path: Path) -> List[dict]:
    """Membaca file .jsonl dan mengambil entri terakhir per seed."""
    if not path.exists():
        return []
    by_seed: Dict[int, dict] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        print(f"[WARN] Gagal membaca {path}: {exc}")
        return []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "seed" in rec:
                by_seed[int(rec["seed"])] = rec
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
    return [by_seed[s] for s in sorted(by_seed.keys())]


def extract_diagnostics(label: str, records: List[dict]) -> Optional[dict]:
    """Mengekstrak seluruh metrik kinerja, outcome, dan proporsi mode dari satu run."""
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

    # Latensi panggilan router murni dari panggilan yang berhasil (ok=True)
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

    # Proporsi mode taktis dari seluruh langkah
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
        "raw_dt_means": dt_means,
        "raw_dt_p95s": dt_p95s,
        "raw_dt_maxs": dt_maxs,
    }


def print_and_save_diagnostics(rows: List[dict], out_dir: Path) -> None:
    """Mencetak ringkasan diagnostik ke terminal serta menyimpan CSV dan LaTeX."""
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

    csv_path = out_dir / "diagnostics_summary.csv"
    scalar_keys = [k for k in rows[0].keys() if not k.startswith("raw_")]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scalar_keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {k: round(r[k], 3) if isinstance(r[k], float) else r[k] for k in scalar_keys}
            )

    tex_path = out_dir / "diagnostics_table.tex"
    lines = [
        "% Auto-generated diagnostic table (Win/Lose/Stalled, Belief Accuracy, Depth)",
        "\\begin{tabular}{lccccccc}",
        "\\hline",
        "Configuration & Win (\\%) & Lose (\\%) & Stalled (\\%) & Steps & Depth & Belief (\\%) & Emerg./Ep \\\\",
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
    """Menyimpan figur dalam format PDF vektor dan PNG 600 DPI."""
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=IEEE_DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[OK] Grafik tersimpan ({IEEE_DPI} DPI + vektor PDF): {pdf_path} & {png_path}")


def plot_fig1_pareto(data_map: Dict[str, dict], out_dir: Path) -> None:
    """Fig. 1: Win Rate vs. Router Latency (log scale), 3 subplot vertikal (a), (b), (c).
    Khusus 4 metode utama (discrete choice)."""
    fig, axes = plt.subplots(3, 1, figsize=(IEEE_COL_W, 5.15), sharex=True, sharey=True)

    # Offset anotasi per (layout, router) agar label angka tidak saling bertumpuk
    label_offsets = {
        ("small", "fsm"): (4, -13),
        ("small", "jev"): (-12, -13),
        ("small", "gd1"): (-2, 8),
        ("small", "laya"): (0, -13),
        ("medium", "fsm"): (4, -13),
        ("medium", "jev"): (-12, 8),
        ("medium", "gd1"): (-6, -14),  # ke kiri-bawah diamond (menjauh dari TB-LAYA)
        ("medium", "laya"): (0, 9),    # tepat di atas kotak biru TB-LAYA
        ("original", "fsm"): (4, 8),
        ("original", "jev"): (-10, -13),
        ("original", "gd1"): (-8, 8),
        ("original", "laya"): (0, 8),
    }

    for idx, (lay, panel_title) in enumerate(LAYOUT_PANELS):
        ax = axes[idx]
        points = [
            ("fsm", f"{lay}_mixed_tb_fsm"),
            ("laya", f"{lay}_mixed_tb_laya_choice"),
            ("jev", f"{lay}_mixed_tb_jev_choice"),
            ("gd1", f"{lay}_mixed_tb_gd1_choice"),
        ]

        for rkey, file_key in points:
            d = data_map.get(file_key)
            if not d:
                continue
            st = ROUTER_STYLE[rkey]
            x_val = 0.1 if rkey == "fsm" else max(0.1, d["api_mean_ms"])
            y_val = d["win_pct"]
            ax.scatter(
                x_val,
                y_val,
                color=st["color"],
                marker=st["marker"],
                s=46,
                edgecolors="#222222",
                linewidths=0.55,
                zorder=4,
            )
            ox, oy = label_offsets.get((lay, rkey), (0, 6))
            ax.annotate(
                f"{y_val:.0f}%",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(ox, oy),
                ha="center",
                fontsize=7.2,
                color="#1A1A1A",
                bbox={"boxstyle": "square,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.75},
            )

        ax.axvline(40.0, color=VIRIDIS_DARK, linestyle=":", linewidth=0.9, zorder=2)
        if idx == 0:
            ax.text(48.0, 22.0, "40 ms\n(25 Hz)", fontsize=6.8, color="#333333")

        ax.set_xscale("log")
        ax.set_xlim(0.04, 6500)
        ax.set_ylim(10, 98)
        ax.set_yticks([20, 40, 60, 80])
        ax.set_title(panel_title, pad=4.0)
        ax.set_ylabel("Win Rate (%)")
        ax.grid(True, which="major", axis="y")

    axes[-1].set_xticks([0.1, 1, 10, 100, 1000, 3000])
    axes[-1].set_xticklabels(["<0.1\n(FSM)", "1", "10", "100", "1000", "3000"])
    axes[-1].set_xlabel("Policy Router Latency (ms, log scale)")

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=ROUTER_STYLE[rk]["marker"],
            color="none",
            markerfacecolor=ROUTER_STYLE[rk]["color"],
            markeredgecolor="#222222",
            markeredgewidth=0.55,
            markersize=5.6,
            label=ROUTER_STYLE[rk]["label"],
        )
        for rk in ROUTER_ORDER
    ]

    fig.tight_layout(h_pad=0.65)
    add_bottom_legend(axes[-1], legend_handles, ncol=2, y_offset=-0.38)
    save_fig(fig, out_dir, "fig1_pareto_latency_winrate")


def plot_fig2_realtime_dt(data_map: Dict[str, dict], out_dir: Path) -> None:
    """Fig. 2: Distribusi per-episode Mean, P95, dan Max Local DT vs batas 40 ms (originalClassic)."""
    keys = [
        ("TB-FSM", "original_mixed_tb_fsm"),
        ("TB-LAYA", "original_mixed_tb_laya_choice"),
        ("TB-JEV", "original_mixed_tb_jev_choice"),
        ("TB-GD1", "original_mixed_tb_gd1_choice"),
    ]
    present = [(lbl, data_map[k]) for lbl, k in keys if k in data_map]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.50))
    x = np.arange(len(present))
    width = 0.25

    mean_data = [d["raw_dt_means"] for _, d in present]
    p95_data = [d["raw_dt_p95s"] for _, d in present]
    max_data = [d["raw_dt_maxs"] for _, d in present]

    bp_common = {
        "widths": width * 0.84,
        "patch_artist": True,
        "medianprops": {"color": "#111111", "linewidth": 0.9},
        "whiskerprops": {"linewidth": 0.65, "color": "#333333"},
        "capprops": {"linewidth": 0.65, "color": "#333333"},
    }

    # Progresi Viridis dari Mean (terang) -> P95 (sedang) -> Max (gelap)
    ax.boxplot(
        mean_data,
        positions=x - width,
        showfliers=False,
        boxprops={"facecolor": VIRIDIS_LIME, "edgecolor": "#222222", "linewidth": 0.55},
        **bp_common,
    )
    ax.boxplot(
        p95_data,
        positions=x,
        showfliers=False,
        boxprops={"facecolor": VIRIDIS_TEAL, "edgecolor": "#222222", "linewidth": 0.55},
        **bp_common,
    )
    ax.boxplot(
        max_data,
        positions=x + width,
        showfliers=True,
        flierprops={
            "marker": ".",
            "markersize": 2.8,
            "alpha": 0.60,
            "markerfacecolor": VIRIDIS_PURPLE,
            "markeredgecolor": "none",
        },
        boxprops={"facecolor": VIRIDIS_BLUE, "edgecolor": "#222222", "linewidth": 0.55},
        **bp_common,
    )

    ax.axhline(40.0, color=VIRIDIS_PURPLE, linestyle="--", linewidth=1.1)
    ax.axhline(10.0, color="#666666", linestyle=":", linewidth=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in present])
    ax.set_ylim(0, 44)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("Local Decision Time (ms)")
    ax.set_title("Real-Time Isolation on Pi 5 (originalClassic)", pad=4.0)
    ax.grid(True, axis="y")

    legend_handles = [
        Patch(facecolor=VIRIDIS_LIME, edgecolor="#222222", linewidth=0.55, label="Episode Mean"),
        Patch(facecolor=VIRIDIS_TEAL, edgecolor="#222222", linewidth=0.55, label="Episode P95"),
        Patch(facecolor=VIRIDIS_BLUE, edgecolor="#222222", linewidth=0.55, label="Episode Max"),
        Line2D([0], [0], color=VIRIDIS_PURPLE, linestyle="--", linewidth=1.1, label="40 ms Deadline"),
        Line2D([0], [0], color="#666666", linestyle=":", linewidth=0.85, label="10 ms Budget"),
    ]

    fig.tight_layout()
    add_bottom_legend(ax, legend_handles, ncol=3, y_offset=-0.18)
    save_fig(fig, out_dir, "fig2_realtime_dt_distribution")


def plot_fig3_ablation_choice_vs_probs(data_map: Dict[str, dict], out_dir: Path) -> None:
    """Fig. 3: Ablasi choice vs probs pada originalClassic, 2 subplot vertikal (a) dan (b)."""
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

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(IEEE_COL_W, 4.15), sharex=True)

    # Panel (a): Win Rate (flat Viridis bars seperti contoh referensi)
    b1 = ax1.bar(x - w / 2, choice_wins, w, color=VIRIDIS_BLUE, edgecolor="none")
    b2 = ax1.bar(x + w / 2, probs_wins, w, color=VIRIDIS_LIME, edgecolor="none")
    if fsm:
        ax1.axhline(fsm["win_pct"], color=VIRIDIS_PURPLE, linestyle="--", linewidth=1.0)
        ax1.text(
            x[-1] + w + 0.04,
            fsm["win_pct"] + 1.0,
            f"{fsm['win_pct']:.0f}%",
            ha="right",
            va="bottom",
            fontsize=7.0,
            color=VIRIDIS_PURPLE,
        )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1A1A1A",
            )
    ax1.set_ylim(0, 58)
    ax1.set_yticks([0, 15, 30, 45])
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_title("(a) Win Rate: Discrete vs. Blended Weights", pad=4.0)
    ax1.grid(True, axis="y")

    # Panel (b): Revisit Ratio
    b3 = ax2.bar(x - w / 2, choice_revs, w, color=VIRIDIS_BLUE, edgecolor="none")
    b4 = ax2.bar(x + w / 2, probs_revs, w, color=VIRIDIS_LIME, edgecolor="none")
    if fsm:
        ax2.axhline(fsm["revisit_mean"], color=VIRIDIS_PURPLE, linestyle="--", linewidth=1.0)
        ax2.text(
            x[-1] + w + 0.04,
            fsm["revisit_mean"] - 0.35,
            f"{fsm['revisit_mean']:.2f}%",
            ha="right",
            va="top",
            fontsize=7.0,
            color=VIRIDIS_PURPLE,
        )
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.16,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.1,
                color="#1A1A1A",
            )

    ax2.annotate(
        "p = 0.0003***",
        xy=(x[0] + w / 2, probs_revs[0] + 0.65),
        xytext=(x[0], max(choice_revs[0], probs_revs[0]) + 1.25),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color=VIRIDIS_PURPLE,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 10.6)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_ylabel("Revisit Ratio (%)")
    ax2.set_title("(b) Trajectory Oscillation (Lower is Better)", pad=4.0)
    ax2.grid(True, axis="y")

    legend_handles = [
        Patch(facecolor=VIRIDIS_BLUE, edgecolor="none", label="Discrete (choice)"),
        Patch(facecolor=VIRIDIS_LIME, edgecolor="none", label="Blended (probs)"),
    ]
    if fsm:
        legend_handles.append(
            Line2D([0], [0], color=VIRIDIS_PURPLE, linestyle="--", linewidth=1.0, label="TB-FSM (Ref.)")
        )

    fig.tight_layout(h_pad=0.75)
    add_bottom_legend(ax2, legend_handles, ncol=3, y_offset=-0.28)
    save_fig(fig, out_dir, "fig3_ablation_choice_vs_probs")


def plot_fig4_outcome_breakdown(data_map: Dict[str, dict], out_dir: Path) -> None:
    """Fig. 4: Stacked bar rincian Win / Lose / Stalled pada originalClassic (4 metode utama)."""
    order = [
        ("TB-FSM", "original_mixed_tb_fsm"),
        ("TB-LAYA", "original_mixed_tb_laya_choice"),
        ("TB-JEV", "original_mixed_tb_jev_choice"),
        ("TB-GD1", "original_mixed_tb_gd1_choice"),
    ]
    present = [(lbl, data_map[k]) for lbl, k in order if k in data_map]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.50))
    x = np.arange(len(present))
    wins = np.array([d["win_pct"] for _, d in present])
    loses = np.array([d["lose_pct"] for _, d in present])
    stals = np.array([d["stal_pct"] for _, d in present])

    # Warna Viridis bersih tanpa hatching berat (kontras tinggi baik warna maupun grayscale)
    ax.bar(x, wins, width=0.54, color=VIRIDIS_TEAL, edgecolor="white", linewidth=0.5)
    ax.bar(x, loses, width=0.54, bottom=wins, color=VIRIDIS_PURPLE, edgecolor="white", linewidth=0.5)
    ax.bar(x, stals, width=0.54, bottom=wins + loses, color=VIRIDIS_LIME, edgecolor="white", linewidth=0.5)

    for i in range(len(present)):
        if wins[i] >= 10:
            ax.text(
                x[i],
                wins[i] / 2,
                f"{wins[i]:.0f}%",
                ha="center",
                va="center",
                fontsize=7.0,
                color="white",
                fontweight="bold",
            )
        if loses[i] >= 10:
            ax.text(
                x[i],
                wins[i] + loses[i] / 2,
                f"{loses[i]:.0f}%",
                ha="center",
                va="center",
                fontsize=7.0,
                color="white",
                fontweight="bold",
            )
        if stals[i] >= 6:
            ax.text(
                x[i],
                wins[i] + loses[i] + stals[i] / 2,
                f"{stals[i]:.0f}%",
                ha="center",
                va="center",
                fontsize=7.0,
                color="#1A1A1A",
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in present])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Episode Outcome (%)")
    ax.set_title("Outcome Breakdown (originalClassic, N=100)", pad=4.0)
    ax.grid(True, axis="y")

    legend_handles = [
        Patch(facecolor=VIRIDIS_TEAL, edgecolor="none", label="Win"),
        Patch(facecolor=VIRIDIS_PURPLE, edgecolor="none", label="Lose (Caught)"),
        Patch(facecolor=VIRIDIS_LIME, edgecolor="none", label="Stalled"),
    ]

    fig.tight_layout()
    add_bottom_legend(ax, legend_handles, ncol=3, y_offset=-0.18)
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

    if not rows:
        raise SystemExit(f"Tidak ada data valid yang dapat diekstrak dari {in_dir}")

    print_and_save_diagnostics(rows, out_dir)
    plot_fig1_pareto(data_map, out_dir)
    plot_fig2_realtime_dt(data_map, out_dir)
    plot_fig3_ablation_choice_vs_probs(data_map, out_dir)
    plot_fig4_outcome_breakdown(data_map, out_dir)


if __name__ == "__main__":
    main()