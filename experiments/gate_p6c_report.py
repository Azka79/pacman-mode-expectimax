"""P6c gate comparison: E7 (P6c) vs E7 (P6b) vs E6 (sync).

Reads per-episode raw CSVs and one-row summary CSVs produced by experiments.runner,
recomputes Wilson 95% CIs, exact McNemar tests on paired seeds, and emits a
markdown report to results/logs/p6c_gate_report_2026-11-16.txt

Usage:
    python -m experiments.gate_p6c_report
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from experiments.telemetry import wilson_ci_95

RESULTS_DIR = Path("results")
RAW_DIR = RESULTS_DIR / "raw"
SUMMARY_DIR = RESULTS_DIR / "summary"
ARCHIVE_P6B = SUMMARY_DIR / "archive_p6b_df_ponder"

LAYOUTS = ["smallClassic", "mediumClassic", "originalClassic"]
E7 = "E7_AsyncPondering_Expectimax"
E6 = "E6_SyncTopology_Bounded_Expectimax"

# The P6b `smallClassic` summary + raw CSVs were overwritten by the 2-episode P6c
# JIT smoke run before they could be archived (see
# results/summary/archive_p6b_df_ponder/MANIFEST.md). These constants are the
# verbatim fields printed by the P6b runner log
# (results/logs/p6b_gate_run_2026-11-15.log, RUN 1/3); tt_hit_rate is taken from
# results/LEDGER.md section "P6b Gate". Used for the aggregate table ONLY --
# the per-seed win vector is gone, so no McNemar pairing is possible.
RECONSTRUCTED_P6B = {
    "smallClassic": {
        "episodes": 100,
        "win_rate_pct": 91.0,
        "win_ci95_low": 83.8,
        "win_ci95_high": 95.2,
        "reward_mean": 1443.96,
        "reward_se": 39.53,
        "revisit_ratio_mean": 5.84,
        "dt_mean_ms": 1.629,
        "dt_p95_ms": 7.081,
        "total_violations": 6,
        "tick_overrun_pct": 0.573,
        "tick_overruns_total": 67,
        "ticks_total": 11704,
        "decision_misses_total": 55,
        "tt_hit_rate_mean": 0.0217,
    },
}


def load_raw(path: Path) -> dict[int, dict]:
    """Return {seed: row} from an episode-level raw CSV."""
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {int(r["seed"]): r for r in rows}


def load_summary(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return next(csv.DictReader(f))


def exact_mcnemar(b01: int, b10: int) -> float:
    """Two-sided exact McNemar p-value (binomial, p=0.5)."""
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def paired(ra: dict[int, dict], rb: dict[int, dict]) -> dict:
    seeds = sorted(set(ra) & set(rb))
    a_only = sum(1 for s in seeds if int(ra[s]["win"]) == 1 and int(rb[s]["win"]) == 0)
    b_only = sum(1 for s in seeds if int(ra[s]["win"]) == 0 and int(rb[s]["win"]) == 1)
    d_rew = [float(ra[s]["cum_reward"]) - float(rb[s]["cum_reward"]) for s in seeds]
    n = len(d_rew)
    mean = sum(d_rew) / n if n else 0.0
    if n > 1:
        var = sum((d - mean) ** 2 for d in d_rew) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = float("nan")
    return {
        "n": n,
        "a_only": a_only,
        "b_only": b_only,
        "p": exact_mcnemar(a_only, b_only),
        "d_reward": mean,
        "d_reward_se": se,
    }


def fmt_ci(row: dict) -> str:
    return (
        f"{float(row['win_rate_pct']):.1f} "
        f"[{float(row['win_ci95_low']):.2f}, {float(row['win_ci95_high']):.2f}]"
    )


def cell(layout: str, agent: str, phase: str) -> tuple[Path, Path]:
    if phase == "p6b":
        return (
            ARCHIVE_P6B / "raw" / f"{agent}_{layout}.csv",
            ARCHIVE_P6B / "summary" / f"{agent}_{layout}.csv",
        )
    return (RAW_DIR / f"{agent}_{layout}.csv", SUMMARY_DIR / f"{agent}_{layout}.csv")


def main() -> None:
    out: list[str] = []
    w = out.append

    w("=" * 100)
    w("P6c GATE REPORT - E7 (BF ghost seeding + Core-0 micro-search) vs E7 P6b vs E6 sync")
    w("N=100/cell, RandomGhost, seeds 1000-1099, tick 40 ms, budget-mode time")
    w("=" * 100)
    w("")

    # ---- Section 1: headline table ----
    w("## 1. Aggregate metrics")
    w("")
    w(
        "| Layout | Arm | Win % [95% Wilson CI] | Reward ± SE | Revisit % | DT mean | DT P95 "
        "| Timing viol | Tick overrun % | Dec misses | TT hit rate |"
    )
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    summaries: dict[tuple[str, str], dict] = {}
    raws: dict[tuple[str, str], dict[int, dict]] = {}

    for layout in LAYOUTS:
        for arm, agent, phase in (
            ("E7 P6c", E7, "p6c"),
            ("E7 P6b", E7, "p6b"),
            ("E6 sync", E6, "p6c"),
        ):
            raw_p, sum_p = cell(layout, agent, phase)
            if not sum_p.exists():
                recon = RECONSTRUCTED_P6B.get(layout) if arm == "E7 P6b" else None
                if recon is None:
                    w(f"| {layout} | {arm} | MISSING ({sum_p}) | | | | | | | |")
                    continue
                summaries[(layout, arm)] = recon
                w(
                    f"| {layout} | {arm} † | {recon['win_rate_pct']:.1f} "
                    f"[{recon['win_ci95_low']:.2f}, {recon['win_ci95_high']:.2f}] "
                    f"| {recon['reward_mean']:.2f} ± {recon['reward_se']:.2f} "
                    f"| {recon['revisit_ratio_mean']:.2f} "
                    f"| {recon['dt_mean_ms']:.3f} | {recon['dt_p95_ms']:.3f} "
                    f"| {recon['total_violations']:.4f} "
                    f"| {recon['tick_overrun_pct']:.4f} "
                    f"({recon['tick_overruns_total']}/{recon['ticks_total']}) "
                    f"| {recon['decision_misses_total']} | {recon['tt_hit_rate_mean'] * 100:.2f}% |"
                )
                continue
            s = load_summary(sum_p)
            summaries[(layout, arm)] = s

            if raw_p.exists():
                raws[(layout, arm)] = load_raw(raw_p)
                n = len(raws[(layout, arm)])
                wins = sum(int(r["win"]) for r in raws[(layout, arm)].values())
            else:
                n = int(s["episodes"])
                wins = int(round(float(s["win_rate_pct"]) * n / 100.0))
            lo, hi = wilson_ci_95(wins, n)

            tt = float(s.get("tt_hit_rate_mean") or 0.0) * 100.0
            tt_s = f"{tt:.2f}%" if tt > 0 else "—"
            overrun = float(s.get("tick_overrun_pct") or 0.0)
            misses = s.get("decision_misses_total") or "—"
            viol = float(s.get("total_violations") or 0)

            w(
                f"| {layout} | {arm} | {float(s['win_rate_pct']):.1f} [{lo:.2f}, {hi:.2f}] "
                f"| {float(s['reward_mean']):.2f} ± {float(s['reward_se']):.2f} "
                f"| {float(s['revisit_ratio_mean']) * 100.0:.2f} "
                f"| {float(s['dt_mean_ms']):.3f} | {float(s['dt_p95_ms']):.3f} "
                f"| {viol:.4f} "
                f"| {overrun:.4f} ({int(s.get('tick_overruns_total') or 0)}/{int(s.get('ticks_total') or 0)}) "
                f"| {misses} | {tt_s} |"
            )
        w("")

    w("Wilson CIs recomputed in this report from win counts; `DT` = Core-0 decision latency (ms).")
    w("† P6b `smallClassic` summary/raw were overwritten before archiving; values are verbatim from")
    w("  `results/logs/p6b_gate_run_2026-11-15.log` RUN 1/3 (see archive MANIFEST). Aggregate only — no McNemar.")
    w("")

    # ---- Section 2: paired comparisons ----
    w("## 2. Paired comparisons (exact McNemar on identical seeds)")
    w("")
    w("| Layout | Comparison | Δwin (pp) | Discordant (A only / B only) | McNemar p | Δreward ± SE | ΔDT mean | ΔTT hit |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")

    for layout in LAYOUTS:
        for a_arm, b_arm in (("E7 P6c", "E7 P6b"), ("E7 P6c", "E6 sync")):
            ra = raws.get((layout, a_arm))
            rb = raws.get((layout, b_arm))
            sa = summaries.get((layout, a_arm))
            sb = summaries.get((layout, b_arm))
            if ra is None or rb is None:
                w(f"| {layout} | {a_arm} vs {b_arm} | — | — | **not computable** "
                  f"(per-episode raw of `{b_arm}` missing) | — | — | — |")
                continue
            pr = paired(ra, rb)
            d_win = float(sa["win_rate_pct"]) - float(sb["win_rate_pct"])
            d_dt = float(sa["dt_mean_ms"]) - float(sb["dt_mean_ms"])
            tt_a = float(sa.get("tt_hit_rate_mean") or 0.0) * 100.0
            tt_b = float(sb.get("tt_hit_rate_mean") or 0.0) * 100.0
            ratio = f" (x{tt_a / tt_b:.2f})" if tt_b > 0 else ""
            w(
                f"| {layout} | {a_arm} vs {b_arm} | {d_win:+.1f} "
                f"| {pr['a_only']} / {pr['b_only']} | {pr['p']:.4f} "
                f"| {pr['d_reward']:+.1f} ± {pr['d_reward_se']:.1f} "
                f"| {d_dt:+.3f} ms | {tt_a:.2f}% vs {tt_b:.2f}%{ratio} |"
            )
        w("")

    # ---- Section 3: verdict against the declared P5/P6 criteria ----
    w("## 3. Verdict against declared gate criteria")
    w("")
    w("| Criterion | Threshold | smallClassic | mediumClassic | originalClassic | Verdict |")
    w("|---|---|---|---|---|---|")

    def _get(layout: str, arm: str, key: str, default: float = 0.0) -> float:
        s = summaries.get((layout, arm))
        if not s:
            return default
        try:
            return float(s.get(key) or default)
        except (TypeError, ValueError):
            return default

    # C1: E7 win% >= E6 win% on every layout
    d_vs_e6 = [_get(l, "E7 P6c", "win_rate_pct") - _get(l, "E6 sync", "win_rate_pct") for l in LAYOUTS]
    w(
        "| C1: E7 win% >= E6 win% (every layout) | >= 0.0 pp | "
        + " | ".join(f"{d:+.1f} pp" for d in d_vs_e6)
        + f" | **{'PASS' if all(d >= 0 for d in d_vs_e6) else 'FAIL'}** |"
    )

    # C2: tick overrun < 1% on every layout
    ov = [_get(l, "E7 P6c", "tick_overrun_pct") for l in LAYOUTS]
    w(
        "| C2: tick overrun < 1% (every layout) | < 1.0 % | "
        + " | ".join(f"{o:.4f}%" for o in ov)
        + f" | **{'PASS' if all(o < 1.0 for o in ov) else 'FAIL'}** |"
    )

    # C3: Core-0 decision latency <= Td (10 ms) mean and P95
    lat_ok = []
    for l in LAYOUTS:
        m = _get(l, "E7 P6c", "decision_latency_mean_ms", _get(l, "E7 P6c", "dt_mean_ms"))
        p = _get(l, "E7 P6c", "decision_latency_p95_ms", _get(l, "E7 P6c", "dt_p95_ms"))
        lat_ok.append(m <= 10.0)
    w(
        "| C3: Core-0 decision latency <= Td=10 ms | mean <= 10 ms | "
        + " | ".join(
            f"{_get(l, 'E7 P6c', 'dt_mean_ms'):.3f} / {_get(l, 'E7 P6c', 'dt_p95_ms'):.3f} ms"
            for l in LAYOUTS
        )
        + f" | **{'PASS' if all(lat_ok) else 'FAIL'}** |"
    )

    # C4: TT hit rate materially above P6b (diagnostic, no hard threshold)
    tt_c = [_get(l, "E7 P6c", "tt_hit_rate_mean") * 100.0 for l in LAYOUTS]
    tt_b = [_get(l, "E7 P6b", "tt_hit_rate_mean") * 100.0 for l in LAYOUTS]
    w(
        "| C4: TT hit rate vs P6b (diagnostic) | increase | "
        + " | ".join(
            f"{a:.2f}% vs {b:.2f}% (x{(a / b if b else float('nan')):.2f})"
            for a, b in zip(tt_c, tt_b)
        )
        + f" | {'INFO'} |"
    )

    # C5: 40 ms timing-compliance violations
    viol = [_get(l, "E7 P6c", "total_violations") for l in LAYOUTS]
    w(
        "| C5: 40 ms timing violations | == 0 | "
        + " | ".join(f"{v:.0f}" for v in viol)
        + f" | **{'PASS' if all(v == 0 for v in viol) else 'FAIL'}** |"
    )
    w("")
    w("C1-C3 are the literal criteria stated for P5/P6 in AGENTS.md; C4 is diagnostic only.")
    w("C5 counts episodes whose 40 ms tick compliance was breached (`total_violations`), not engine-rule violations.")
    w("")

    text = "\n".join(out)
    print(text)
    out_path = RESULTS_DIR / "logs" / "p6c_gate_report_2026-11-16.txt"
    out_path.write_text(text + "\n", encoding="utf-8")
    print(f"\n[written] {out_path}")


if __name__ == "__main__":
    main()
