"""P8 gate comparison: E6 with CMA-ES-tuned weights vs identity weights.

Reads the tuned-weight record (JSON) plus per-episode raw CSVs and one-row
summary CSVs produced by `experiments.runner`, recomputes Wilson 95% CIs and
exact McNemar tests on paired seeds, and emits a markdown report to
`results/logs/p8_gate_report_<date>.txt`.

Three arms are compared, per layout:

    identity   E6_SyncTopology_Bounded_Expectimax_<layout>.csv
               (shipped `config/tuned_weights.json`, still the identity vector)
    tuned      E6_SyncTopology_Bounded_Expectimax_tuned_<layout>.csv
               (`--weights-path results/logs/p8_tuned_*.json`)
    no_tuning  E6_SyncTopology_Bounded_Expectimax_ablate_no_tuning_<layout>.csv
               (`--ablate no_tuning`; must reproduce `identity` exactly)

Arms whose CSV is absent are reported as `not run` rather than faked, so this
report is safe to run before the sweep/gate has been executed.

Usage:
    python -m experiments.gate_p8_report
    python -m experiments.gate_p8_report --record results/logs/p8_tuned_originalClassic.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from experiments.telemetry import wilson_ci_95

RESULTS_DIR = Path("results")
RAW_DIR = RESULTS_DIR / "raw"
SUMMARY_DIR = RESULTS_DIR / "summary"
DEFAULT_RECORD = RESULTS_DIR / "logs" / "p8_tuned_originalClassic.json"

LAYOUTS = ["smallClassic", "mediumClassic", "originalClassic"]
BASE_ID = "E6_SyncTopology_Bounded_Expectimax"

# Held-out floor: seeds >= this value must never appear in a tuning record.
TEST_SEED_FLOOR = 1000
TRAIN_SEED_MAX = 199

ARMS = {
    "identity": BASE_ID,
    "tuned": f"{BASE_ID}_tuned",
    "no_tuning": f"{BASE_ID}_ablate_no_tuning",
}

# A latency regression beyond this fraction counts as a P8 failure: the
# objective already penalises `dt_mean_ms`, so a tuned vector that plays slower
# has traded away the very quantity it was optimising.
DT_TOLERANCE = 0.10


# ---------------------------------------------------------------------------
# Small helpers (kept local so the report has no runner/engine dependency)
# ---------------------------------------------------------------------------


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


def _f(row: dict | None, key: str, default: float = 0.0) -> float:
    """Float cell that tolerates missing keys and 'N/A' placeholders."""
    if not row:
        return default
    try:
        return float(row.get(key) or default)
    except (TypeError, ValueError):
        return default


def _suffix_note(record: dict) -> list[str]:
    """Provenance lines describing exactly what the tuned record is."""
    lines: list[str] = []
    layout = record.get("layout") or "?"
    ghosts = record.get("ghost_type") or "?"
    seeds = record.get("train_seeds") or []
    n = record.get("train_seed_count") or len(seeds) or 0
    lines.append(f"Tuned on layout `{layout}`, ghosts `{ghosts}`, budget-mode `{record.get('budget_mode', '?')}`.")
    if len(seeds) == 2:
        lo, hi = int(seeds[0]), int(seeds[1])
        lines.append(f"Training seeds `{lo}..{hi}` ({n} seeds) — contiguous block, count {n}.")
    else:
        lines.append(f"Training seeds `{seeds}` ({n} seeds).")
    lines.append(f"Objective at the shipped vector: `J = {_f(record, 'score'):.4f}` (reported evals: {record.get('evals', '?')}).")
    note = record.get("note")
    if note:
        lines.append(f"Record note: {note}")
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="P8 gate report (tuned vs identity weights).")
    ap.add_argument(
        "--record",
        default=str(DEFAULT_RECORD),
        help=f"tuned-weight JSON record to describe (default: {DEFAULT_RECORD})",
    )
    ap.add_argument(
        "--date",
        default="2026-11-16",
        help="suffix used in the report filename",
    )
    args = ap.parse_args()

    record_path = Path(args.record)
    record: dict = {}
    if record_path.exists():
        blob = json.loads(record_path.read_text(encoding="utf-8"))
        # Checkpoints wrap the record under "record"; a plain --out file is the record.
        record = blob.get("record", blob)
    record_weights = record.get("vector") or list(record.get("weights", {}).values())

    out: list[str] = []
    w = out.append

    w("=" * 100)
    w("P8 GATE REPORT - E6 with CMA-ES-tuned UnifiedEvaluator weights vs identity weights")
    w("=" * 100)
    w("")

    # ---- Section 0: what was actually tuned ----
    w("## 0. Tuning record provenance")
    w("")
    if not record:
        w(f"**RECORD MISSING**: `{record_path}` does not exist. Tuning has not produced a record yet.")
    else:
        w(f"Record file: `{record_path}`")
        w("")
        for line in _suffix_note(record):
            w(f"- {line}")
        if record_weights:
            w("")
            w("| " + " | ".join(record.get("weights", {}).keys() or [f"v{i}" for i in range(len(record_weights))]) + " |")
            w("|" + "---:|" * len(record_weights))
            w("| " + " | ".join(f"{float(v):.4g}" for v in record_weights) + " |")
    w("")

    # ---- Section 1: seed-leakage audit (hard requirement, independent of runs) ----
    w("## 1. Seed-leakage audit (hard requirement)")
    w("")
    seeds = record.get("train_seeds") or []
    if not record:
        w("| Check | Result | Verdict |")
        w("|---|---|---|")
        w(f"| Record present | no | **N/A** |")
        leaked: list[int] = []
    else:
        lo = int(seeds[0]) if len(seeds) == 2 else None
        hi = int(seeds[1]) if len(seeds) == 2 else None
        # `train_seeds` is stored as an inclusive [lo, hi] pair; anything else is
        # treated as an explicit list.
        candidate = list(range(lo, hi + 1)) if lo is not None and hi is not None else [int(s) for s in seeds]
        leaked = [s for s in candidate if s >= TEST_SEED_FLOOR or s > TRAIN_SEED_MAX]
        w("| Check | Result | Verdict |")
        w("|---|---|---|")
        w(f"| Training seeds declared | `{seeds}` ({len(candidate)} seeds) | {'✅' if candidate else '❌'} |")
        w(
            f"| No seed >= {TEST_SEED_FLOOR} (held-out floor) | "
            f"{'none' if not leaked else leaked} | **{'PASS' if not leaked else 'FAIL'}** |"
        )
        w(
            f"| No seed > {TRAIN_SEED_MAX} (`TRAIN_SEED_MAX`) | "
            f"{'none' if not leaked else leaked} | **{'PASS' if not leaked else 'FAIL'}** |"
        )
        w(f"| Record declares layout/ghost/budget | `{record.get('layout')}` / `{record.get('ghost_type')}` / `{record.get('budget_mode')}` | {'✅' if record.get('layout') else '❌'} |")
    w("")
    w("The tuner rejects out-of-range seeds with `SeedLeakageError` (a `ValueError`); this table")
    w("re-verifies the *record*, because a hand-edited JSON bypasses the CLI guard.")
    w("")

    # ---- Section 2: headline metrics ----
    w("## 2. Aggregate metrics")
    w("")
    w("| Layout | Arm | Win % [95% Wilson CI] | Reward ± SE | Revisit % | DT mean | DT P95 | Viol |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")

    summaries: dict[tuple[str, str], dict] = {}
    raws: dict[tuple[str, str], dict[int, dict]] = {}
    missing: list[tuple[str, str]] = []

    for layout in LAYOUTS:
        for arm, agent_id in ARMS.items():
            sum_p = SUMMARY_DIR / f"{agent_id}_{layout}.csv"
            raw_p = RAW_DIR / f"{agent_id}_{layout}.csv"
            if not sum_p.exists():
                missing.append((layout, arm))
                w(f"| {layout} | {arm} | *not run* | | | | | |")
                continue
            s = load_summary(sum_p)
            summaries[(layout, arm)] = s
            if raw_p.exists():
                raws[(layout, arm)] = load_raw(raw_p)
                n = len(raws[(layout, arm)])
                wins = sum(int(r["win"]) for r in raws[(layout, arm)].values())
            else:
                n = int(s["episodes"])
                wins = int(round(_f(s, "win_rate_pct") * n / 100.0))
            lo_ci, hi_ci = wilson_ci_95(wins, n)
            revis = _f(s, "revisit_ratio_mean") * 100.0
            w(
                f"| {layout} | {arm} | {_f(s, 'win_rate_pct'):.1f} [{lo_ci:.2f}, {hi_ci:.2f}] "
                f"| {_f(s, 'reward_mean'):.2f} ± {_f(s, 'reward_se'):.2f} "
                f"| {revis:.2f} "
                f"| {_f(s, 'dt_mean_ms'):.3f} | {_f(s, 'dt_p95_ms'):.3f} "
                f"| {_f(s, 'total_violations'):.0f} |"
            )
        w("")
    w("Wilson CIs recomputed here from win counts. `DT` = per-move decision latency (ms).")
    if missing:
        w("")
        w("Not run yet: " + ", ".join(f"`{a}/{l}`" for l, a in missing) + ".")
    w("")

    # ---- Section 3: paired comparisons ----
    w("## 3. Paired comparisons (exact McNemar on identical seeds)")
    w("")
    w("| Layout | Comparison | Δwin (pp) | Discordant (A only / B only) | McNemar p | Δreward ± SE | ΔDT mean |")
    w("|---|---|---:|---:|---:|---:|---:|")

    for layout in LAYOUTS:
        for a_arm, b_arm in (("tuned", "no_tuning"), ("tuned", "identity"), ("no_tuning", "identity")):
            sa = summaries.get((layout, a_arm))
            sb = summaries.get((layout, b_arm))
            if sa is None or sb is None:
                w(f"| {layout} | {a_arm} vs {b_arm} | — | — | *not run* | — | — |")
                continue
            ra, rb = raws.get((layout, a_arm)), raws.get((layout, b_arm))
            if ra is not None and rb is not None:
                pr = paired(ra, rb)
                disc = f"{pr['a_only']} / {pr['b_only']}"
                p = f"{pr['p']:.4f}"
                d_rew = f"{pr['d_reward']:+.1f} ± {pr['d_reward_se']:.1f}"
            else:
                disc, p, d_rew = "—", "*unpaired*", "—"
            d_win = _f(sa, "win_rate_pct") - _f(sb, "win_rate_pct")
            d_dt = _f(sa, "dt_mean_ms") - _f(sb, "dt_mean_ms")
            w(f"| {layout} | {a_arm} vs {b_arm} | {d_win:+.1f} | {disc} | {p} | {d_rew} | {d_dt:+.3f} ms |")
        w("")
    w("`no_tuning vs identity` is a **self-consistency check**: `no_tuning` short-circuits to the")
    w("frozen defaults, so any nonzero Δ there is run-to-run variance (or a broken ablation), not a")
    w("tuning effect. Read the tuned-vs-`no_tuning` rows as the real comparison.")
    w("")

    # ---- Section 4: verdict ----
    w("## 4. Verdict against declared P8 criteria")
    w("")
    w("| Criterion | Threshold | smallClassic | mediumClassic | originalClassic | Verdict |")
    w("|---|---|---|---|---|---|")

    trained_layout = record.get("layout") if record else None

    def _delta(layout: str, a: str, b: str, key: str, scale: float = 1.0) -> float | None:
        sa, sb = summaries.get((layout, a)), summaries.get((layout, b))
        if sa is None or sb is None:
            return None
        return (_f(sa, key) - _f(sb, key)) * scale

    # C1: tuned win% >= no_tuning win% on the layout it was trained on (primary),
    # plus a per-layout transfer read-out.
    c1_vals = [_delta(l, "tuned", "no_tuning", "win_rate_pct") for l in LAYOUTS]
    c1_cells = []
    for layout, d in zip(LAYOUTS, c1_vals):
        if d is None:
            c1_cells.append("*not run*")
        else:
            mark = "" if layout != trained_layout else " (trained)"
            c1_cells.append(f"{d:+.1f} pp{mark}")
    primary = _delta(trained_layout, "tuned", "no_tuning", "win_rate_pct") if trained_layout in LAYOUTS else None
    c1_verdict = "N/A" if primary is None else ("PASS" if primary >= 0 else "FAIL")
    w(f"| C1: tuned win% >= no_tuning win% | >= 0.0 pp | " + " | ".join(c1_cells) + f" | **{c1_verdict}** |")

    # C2: no latency regression on the trained layout (the objective penalises dt,
    # so a slower tuned vector is a self-inflicted loss).
    c2_cells = []
    c2_ok = []
    for layout in LAYOUTS:
        d = _delta(layout, "tuned", "no_tuning", "dt_mean_ms")
        sb = summaries.get((layout, "no_tuning"))
        if d is None or sb is None:
            c2_cells.append("*not run*")
            continue
        base = _f(sb, "dt_mean_ms")
        frac = (d / base) if base else 0.0
        c2_cells.append(f"{d:+.3f} ms ({frac * 100:+.1f}%)")
        c2_ok.append(frac <= DT_TOLERANCE)
    c2_verdict = "N/A" if not c2_ok else ("PASS" if all(c2_ok) else "FAIL")
    w(
        f"| C2: tuned DT mean within +{DT_TOLERANCE * 100:.0f}% of no_tuning | <= +{DT_TOLERANCE * 100:.0f}% | "
        + " | ".join(c2_cells)
        + f" | **{c2_verdict}** |"
    )

    # C3: ablation must reproduce the identity arm (bit-identical weights).
    c3_cells = []
    c3_ok = []
    for layout in LAYOUTS:
        d = _delta(layout, "no_tuning", "identity", "win_rate_pct")
        if d is None:
            c3_cells.append("*not run*")
            continue
        c3_cells.append(f"{d:+.1f} pp")
        c3_ok.append(abs(d) < 1e-9)
    c3_verdict = "N/A" if not c3_ok else ("PASS" if all(c3_ok) else "FAIL")
    w(
        "| C3: `no_tuning` reproduces `identity` (Δwin = 0) | == 0.0 pp | "
        + " | ".join(c3_cells)
        + f" | **{c3_verdict}** |"
    )

    # C4: seed hygiene.
    leak_cell = "none" if not leaked else str(leaked)
    w(
        f"| C4: no held-out seed in the tuning record | none | {leak_cell} | {leak_cell} | {leak_cell} "
        f"| **{'PASS' if (record and not leaked) else ('N/A' if not record else 'FAIL')}** |"
    )

    # C5: evidence bar — a paired McNemar below 0.05 somewhere.
    evid = []
    for layout in LAYOUTS:
        ra, rb = raws.get((layout, "tuned")), raws.get((layout, "no_tuning"))
        if ra is None or rb is None:
            evid.append("*not run*")
        else:
            evid.append(f"p={paired(ra, rb)['p']:.4f}")
    any_sig = any(not e.startswith("*") and float(e.split("=")[1]) < 0.05 for e in evid)
    w(
        "| C5: statistical evidence of a gain (McNemar p < 0.05) | any layout | "
        + " | ".join(evid)
        + f" | {'INFO: significant' if any_sig else 'INFO: no significant gain'} |"
    )
    w("")
    w("C1 is evaluated on the layout the vector was **trained** on; the other columns are")
    w("transfer read-outs and are reported for honesty, not as criteria. C5 is informational:")
    w("a tuning run over 5 seeds can easily produce a vector whose held-out effect is noise.")
    w("")

    text = "\n".join(out)
    # The report contains Unicode tick/cross marks, so it cannot be printed
    # through the Windows console's cp1252 default.  Re-encode stdout to UTF-8
    # where the platform supports it, and fall back to ASCII-safe output.
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, errors="replace").decode(enc, errors="replace"))
    out_path = RESULTS_DIR / "logs" / f"p8_gate_report_{args.date}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text + "\n", encoding="utf-8")
    print(f"\n[written] {out_path}")


if __name__ == "__main__":
    main()
