"""
Analisis hasil eksperimen Paper 2 dari file .jsonl (results/paper2/*.jsonl).
Menghitung metrik wajib, uji signifikansi berpasangan (McNemar & Wilcoxon + Holm-Bonferroni),
dan mencetak tabel terminal serta tabel LaTeX siap pakai.

Contoh pemakaian:
  python benchmarks/analyze_results.py results/paper2/original_mixed_*.jsonl
  python benchmarks/analyze_results.py results/paper2/original_mixed_*.jsonl --baseline original_mixed_tb_jev_choice
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon
except ImportError:
    scipy_wilcoxon = None


def load_jsonl(path: Path) -> List[dict]:
    """Membaca .jsonl dan mengambil entri terakhir per seed bila ada duplikat."""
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


def exact_mcnemar_p(wins_a: List[bool], wins_b: List[bool]) -> float:
    """Exact two-sided McNemar test tanpa dependensi eksternal."""
    b = sum(1 for a, bb in zip(wins_a, wins_b) if a and not bb)
    c = sum(1 for a, bb in zip(wins_a, wins_b) if (not a) and bb)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / float(1 << n))


def wilcoxon_p(vals_a: List[float], vals_b: List[float]) -> Optional[float]:
    """Paired Wilcoxon signed-rank test (membutuhkan scipy; return None bila belum terinstal)."""
    if scipy_wilcoxon is None:
        return None
    diffs = np.array(vals_a, dtype=np.float64) - np.array(vals_b, dtype=np.float64)
    if np.allclose(diffs, 0.0):
        return 1.0
    try:
        res = scipy_wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        return float(res.pvalue)
    except Exception:
        return None


def holm_bonferroni(pvals: List[Optional[float]]) -> List[Optional[float]]:
    """Koreksi Holm-Bonferroni step-down untuk daftar p-value."""
    valid = [(i, p) for i, p in enumerate(pvals) if p is not None]
    if not valid:
        return [None] * len(pvals)
    valid.sort(key=lambda x: x[1])
    m = len(valid)
    adjusted: Dict[int, float] = {}
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(valid):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return [adjusted.get(i, None) for i in range(len(pvals))]


def summarize_run(label: str, records: List[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"label": label, "n": 0}

    wins = [bool(r["win"]) for r in records]
    scores = [float(r["score"]) for r in records]
    revisits = [float(r["revisit_pct"]) for r in records]
    dt_means = [float(r["mean_dt_ms"]) for r in records]
    dt_p95s = [float(r["p95_dt_ms"]) for r in records]
    dt_maxs = [float(r["max_dt_ms"]) for r in records]
    viols = [float(r["violation_pct"]) for r in records]
    beliefs = [float(r.get("belief_acc_pct", 0.0)) for r in records]
    depths = [float(r.get("mean_depth", 0.0)) for r in records]
    calls = [int(r.get("api_calls", 0)) for r in records]
    errors = [int(r.get("api_errors", 0)) for r in records]
    costs = [float(r.get("cost_usd", 0.0)) for r in records]

    # Latensi API murni dari seluruh panggilan yang berhasil (ok=True)
    ok_call_latencies: List[float] = []
    for r in records:
        for c in r.get("router_calls", []):
            if c.get("ok"):
                ok_call_latencies.append(float(c.get("latency_ms", 0.0)))

    if ok_call_latencies:
        api_mean_ms = float(np.mean(ok_call_latencies))
        api_p95_ms = float(np.percentile(ok_call_latencies, 95))
    else:
        nonzero = [float(r["mean_api_ms"]) for r in records if int(r.get("api_calls", 0)) > 0]
        api_mean_ms = float(np.mean(nonzero)) if nonzero else 0.0
        api_p95_ms = float(np.percentile(nonzero, 95)) if nonzero else 0.0

    first = records[0]
    return {
        "label": label,
        "router": first.get("router", label),
        "use_probs": first.get("use_probabilities", None),
        "n": n,
        "win_rate": 100.0 * sum(wins) / n,
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "revisit_mean": float(np.mean(revisits)),
        "dt_mean": float(np.mean(dt_means)),
        "dt_p95": float(np.mean(dt_p95s)),
        "dt_max": float(np.max(dt_maxs)),
        "viol_mean": float(np.mean(viols)),
        "depth_mean": float(np.mean(depths)),
        "belief_mean": float(np.mean(beliefs)),
        "calls_mean": float(np.mean(calls)),
        "errors_total": sum(errors),
        "api_mean_ms": api_mean_ms,
        "api_p95_ms": api_p95_ms,
        "cost_total": sum(costs),
        "by_seed": {int(r["seed"]): r for r in records},
    }


def print_summary_table(summaries: List[dict]) -> None:
    print("\n" + "=" * 124)
    print(
        f"{'Run Label':<34} | {'N':>3} | {'Win%':>6} | {'Reward (Mean+-SD)':>18} | "
        f"{'Rev%':>5} | {'DT Mean/P95':>13} | {'Viol%':>5} | {'Calls':>5} | {'API ms':>7} | {'Err':>3} | {'Cost$':>7}"
    )
    print("-" * 124)
    for s in summaries:
        if s["n"] == 0:
            continue
        rew = f"{s['score_mean']:6.1f}+-{s['score_std']:5.1f}"
        dt = f"{s['dt_mean']:5.2f}/{s['dt_p95']:5.2f}"
        print(
            f"{s['label']:<34} | {s['n']:3d} | {s['win_rate']:5.1f}% | {rew:>18} | "
            f"{s['revisit_mean']:5.2f} | {dt:>13} | {s['viol_mean']:5.2f} | "
            f"{s['calls_mean']:5.1f} | {s['api_mean_ms']:7.1f} | {s['errors_total']:3d} | "
            f"{s['cost_total']:7.4f}"
        )
    print("=" * 124)


def print_pairwise_tests(summaries: List[dict], baseline_label: Optional[str]) -> None:
    valid = [s for s in summaries if s["n"] > 0]
    if len(valid) < 2:
        return

    base = None
    if baseline_label:
        for s in valid:
            if s["label"] == baseline_label or baseline_label in s["label"]:
                base = s
                break
    if base is None:
        base = valid[0]

    others = [s for s in valid if s["label"] != base["label"]]
    rows = []
    p_win_raw: List[Optional[float]] = []
    p_rew_raw: List[Optional[float]] = []
    p_rev_raw: List[Optional[float]] = []

    for other in others:
        common_seeds = sorted(set(base["by_seed"].keys()) & set(other["by_seed"].keys()))
        if not common_seeds:
            continue
        wa = [bool(base["by_seed"][k]["win"]) for k in common_seeds]
        wb = [bool(other["by_seed"][k]["win"]) for k in common_seeds]
        ra = [float(base["by_seed"][k]["score"]) for k in common_seeds]
        rb = [float(other["by_seed"][k]["score"]) for k in common_seeds]
        va = [float(base["by_seed"][k]["revisit_pct"]) for k in common_seeds]
        vb = [float(other["by_seed"][k]["revisit_pct"]) for k in common_seeds]

        pw = exact_mcnemar_p(wa, wb)
        pr = wilcoxon_p(ra, rb)
        pv = wilcoxon_p(va, vb)
        p_win_raw.append(pw)
        p_rew_raw.append(pr)
        p_rev_raw.append(pv)
        rows.append(
            {
                "other": other["label"],
                "n_common": len(common_seeds),
                "d_win": other["win_rate"] - base["win_rate"],
                "d_rew": other["score_mean"] - base["score_mean"],
                "d_rev": other["revisit_mean"] - base["revisit_mean"],
                "pw_raw": pw,
                "pr_raw": pr,
                "pv_raw": pv,
            }
        )

    if not rows:
        return

    pw_holm = holm_bonferroni(p_win_raw)
    pr_holm = holm_bonferroni(p_rew_raw)
    pv_holm = holm_bonferroni(p_rev_raw)

    print(f"\nUJI BERPASANGAN vs BASELINE: {base['label']} (Holm-Bonferroni)")
    print("-" * 114)
    print(
        f"{'Target Run':<32} | {'N':>3} | {'dWin%':>6} | {'p_Win(Holm)':>11} | "
        f"{'dRew':>7} | {'p_Rew(Holm)':>11} | {'dRev%':>6} | {'p_Rev(Holm)':>11}"
    )
    print("-" * 114)
    for i, r in enumerate(rows):
        pw_s = f"{pw_holm[i]:.4f}" if pw_holm[i] is not None else "N/A"
        pr_s = f"{pr_holm[i]:.4f}" if pr_holm[i] is not None else "N/A"
        pv_s = f"{pv_holm[i]:.4f}" if pv_holm[i] is not None else "N/A"
        print(
            f"{r['other']:<32} | {r['n_common']:3d} | {r['d_win']:+6.2f} | {pw_s:>11} | "
            f"{r['d_rew']:+7.1f} | {pr_s:>11} | {r['d_rev']:+6.2f} | {pv_s:>11}"
        )
    print("-" * 114)


def print_latex_table(summaries: List[dict]) -> None:
    print("\n% --- TABEL LATEX IEEE ---")
    print("\\begin{tabular}{lccccccc}")
    print("\\hline")
    print(
        "Method & Win (\\%) & Reward & Revisit (\\%) & DT Mean/P95 (ms) & "
        "Viol. (\\%) & Calls/Ep & API (ms) \\\\"
    )
    print("\\hline")
    for s in summaries:
        if s["n"] == 0:
            continue
        name = s["label"].replace("_", "\\_")
        print(
            f"{name} & {s['win_rate']:.1f} & {s['score_mean']:.1f} $\\pm$ {s['score_std']:.1f} & "
            f"{s['revisit_mean']:.2f} & {s['dt_mean']:.2f} / {s['dt_p95']:.2f} & "
            f"{s['viol_mean']:.2f} & {s['calls_mean']:.1f} & {s['api_mean_ms']:.0f} \\\\"
        )
    print("\\hline")
    print("\\end{tabular}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analisis hasil .jsonl Paper 2.")
    parser.add_argument("files", nargs="+", help="Daftar file .jsonl hasil run_eval.py")
    parser.add_argument("--baseline", default="", help="Label/substring file yang dijadikan baseline uji statistik.")
    parser.add_argument("--latex", action="store_true", help="Cetak juga tabel LaTeX IEEE.")
    args = parser.parse_args()

    summaries: List[dict] = []
    for f in args.files:
        p = Path(f)
        if not p.exists():
            print(f"[WARN] File tidak ditemukan: {p}")
            continue
        recs = load_jsonl(p)
        summaries.append(summarize_run(p.stem, recs))

    print_summary_table(summaries)
    print_pairwise_tests(summaries, args.baseline or None)
    if args.latex:
        print_latex_table(summaries)


if __name__ == "__main__":
    main()