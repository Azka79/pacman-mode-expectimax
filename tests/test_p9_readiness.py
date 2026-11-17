"""P9 readiness: ablation wiring, ablation flags, and LaTeX table generation.

These tests guard the things that would silently corrupt a final benchmark:

* `--ablate no_tt` / `no_pondering` must actually change E7's behaviour (they used
  to be accepted and ignored, which would have produced a meaningless table row).
* the runner must refuse an ablation flag that none of the selected agents honour.
* the LaTeX generator must know about E7 and emit a separate ablation table,
  skipping arms that have not been benchmarked instead of inventing numbers.
* paired statistics must align on the seed, not on file order.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import runner as runner_mod
from experiments import stat_analysis as sa


# ---------------------------------------------------------------------------
# 1. Ablation support matrix
# ---------------------------------------------------------------------------


def test_ablation_matrix_covers_every_cli_choice():
    """Every flag the CLI advertises must appear in the support matrix."""
    cli_choices = {
        "no_hysteresis", "no_guard", "no_pocket", "no_horizon",
        "no_tt", "no_pondering", "no_inference", "no_tuning",
    }
    assert set(runner_mod.ABLATION_SUPPORT) == cli_choices


def test_no_tt_and_no_pondering_are_e7_only():
    assert runner_mod.ABLATION_SUPPORT["no_tt"] == frozenset({"E7"})
    assert runner_mod.ABLATION_SUPPORT["no_pondering"] == frozenset({"E7"})
    # E6 is synchronous: it has neither a TT nor pondering workers.
    assert "E6" not in runner_mod.ABLATION_SUPPORT["no_tt"]
    assert "E6" not in runner_mod.ABLATION_SUPPORT["no_pondering"]


def test_validate_ablation_support_accepts_supported_flag():
    runner_mod.validate_ablation_support(["E7"], ["no_tt"])
    runner_mod.validate_ablation_support(["E1", "E6"], ["no_horizon"])


def test_validate_ablation_support_rejects_silent_no_op():
    with pytest.raises(ValueError, match="hanya berlaku untuk"):
        runner_mod.validate_ablation_support(["E6"], ["no_tt"])
    with pytest.raises(ValueError, match="tidak dikenal"):
        runner_mod.validate_ablation_support(["E7"], ["not_a_real_flag"])


# ---------------------------------------------------------------------------
# 2. E7 actually honours no_tt / no_pondering
# ---------------------------------------------------------------------------


def _e7(**kwargs):
    from agents.async_pondering_expectimax import E7AsyncPonderingExpectimaxAgent

    return E7AsyncPonderingExpectimaxAgent(num_workers=1, **kwargs)


def test_e7_defaults_enable_tt_and_pondering():
    agent = _e7()
    assert agent.use_tt is True
    assert agent.use_pondering is True


def test_e7_no_tt_disables_probe_only():
    agent = _e7(ablate=("no_tt",))
    assert agent.use_tt is False
    # Producing entries is still allowed; only *using* them is ablated.
    assert agent.use_pondering is True


def test_e7_no_pondering_disables_worker_feed():
    agent = _e7(ablate=("no_pondering",))
    assert agent.use_tt is True
    assert agent.use_pondering is False


def test_e7_ablation_flags_are_orthogonal():
    both = _e7(ablate=("no_tt", "no_pondering"))
    assert both.use_tt is False and both.use_pondering is False
    assert both.use_horizon_pruning is True


# ---------------------------------------------------------------------------
# 3. LaTeX tables
# ---------------------------------------------------------------------------


def test_agent_order_includes_e7():
    ids = [aid for aid, _ in sa.AGENT_ORDER]
    assert "E7_AsyncPondering_Expectimax" in ids
    assert "E6_SyncTopology_Bounded_Expectimax" in ids


def _write_raw(path: Path, seeds, wins, rewards, dt=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "seed", "cum_reward", "win", "steps", "revisit_ratio", "stall_steps",
            "dt_mean_ms", "dt_p95_ms", "dt_max_ms", "violations",
        ])
        for s, win, rew in zip(seeds, wins, rewards):
            w.writerow([s, rew, int(win), 100, 0.02, 0, dt, dt * 2, dt * 3, 0])


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "RAW_DIR", tmp_path)
    monkeypatch.setattr(sa, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_ablation_table_emits_only_measured_rows(raw_dir, tmp_path):
    seeds = [1000, 1001, 1002]
    # Full E7 arm: always wins.
    _write_raw(raw_dir / f"{sa.E7_ID}_smallClassic.csv", seeds, [1, 1, 1], [1500, 1500, 1500])
    # no_tt arm: loses one episode -> one discordant pair.
    _write_raw(
        raw_dir / f"{sa.E7_ID}_ablate_no_tt_smallClassic.csv",
        seeds,
        [1, 0, 1],
        [1400, 900, 1400],
    )
    # no_pondering parent exists but the arm does not: must NOT appear.
    assert not (raw_dir / f"{sa.E7_ID}_ablate_no_pondering_smallClassic.csv").exists()

    out = tmp_path / "ablation.tex"
    rows = sa.generate_ablation_table("E4_FSM_FastBounded_Expectimax", out)
    assert rows == 1
    text = out.read_text(encoding="utf-8")
    assert "tab:ablation_study" in text
    assert "smallClassic" in text
    assert "E7 $-$ TT probe" in text
    assert "no_pondering" not in text
    # Provenance block must name the source CSV so a stale P4-era row cannot be
    # cited as a fresh P9 result by accident.
    assert "% ---- row provenance" in text
    assert f"{sa.E7_ID}_ablate_no_tt_smallClassic.csv" in text


def test_stat_analysis_survives_legacy_cp1252_console(raw_dir, tmp_path, monkeypatch):
    """The table uses `±`/`Δ`; a cp1252 console used to abort before writing the .tex."""
    import io

    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252", errors="strict", newline="")
    monkeypatch.setattr(sys, "stdout", stream)

    out = tmp_path / "cp1252.tex"
    sa.generate_analysis("E4_FSM_FastBounded_Expectimax", out)
    stream.flush()
    assert out.exists()
    assert "\\begin{table*}" in out.read_text(encoding="utf-8")


def test_table_labels_are_ghost_suffixed(raw_dir, tmp_path):
    """RandomGhost and DirectionalGhost tables must not share a LaTeX label.

    Both runs write into `results/`, so identical `\\label{}` values would make
    Overleaf silently drop one table and cross-reference the wrong one.  The
    RandomGhost labels stay frozen for backwards compatibility with the tables
    already quoted in the paper; only the non-default ghosts gain a suffix.
    """
    seeds = [1000, 1001]
    _write_raw(raw_dir / f"{sa.E6_ID}_smallClassic.csv", seeds, [1, 1], [1500, 1510])
    _write_raw(
        raw_dir / f"{sa.E6_ID}_smallClassic_directional.csv", seeds, [1, 0], [1200, 900]
    )

    random_tex = tmp_path / "main_random.tex"
    sa.generate_analysis("E4_FSM_FastBounded_Expectimax", random_tex)
    assert "\\label{tab:main_benchmark_results}" in random_tex.read_text(encoding="utf-8")

    directional_tex = tmp_path / "main_directional.tex"
    sa.generate_analysis(
        "E4_FSM_FastBounded_Expectimax", directional_tex, ghost_type="directional"
    )
    directional_text = directional_tex.read_text(encoding="utf-8")
    assert "\\label{tab:main_benchmark_results_directional}" in directional_text
    # The suffixed table must still be a real table with the directional data.
    assert "E6" in directional_text

    random_abl = tmp_path / "abl_random.tex"
    sa.generate_ablation_table("E4_FSM_FastBounded_Expectimax", random_abl)
    assert "\\label{tab:ablation_study}" in random_abl.read_text(encoding="utf-8")

    directional_abl = tmp_path / "abl_directional.tex"
    sa.generate_ablation_table(
        "E4_FSM_FastBounded_Expectimax", directional_abl, ghost_type="directional"
    )
    assert "\\label{tab:ablation_study_directional}" in directional_abl.read_text(
        encoding="utf-8"
    )


def test_ablation_table_empty_when_nothing_measured(raw_dir, tmp_path):
    out = tmp_path / "empty.tex"
    assert sa.generate_ablation_table("E4_FSM_FastBounded_Expectimax", out) == 0
    text = out.read_text(encoding="utf-8")
    # Still valid LaTeX, and no layout header slipped in.
    assert "\\begin{table*}" in text
    assert "\\end{table*}" in text
    assert "no ablation arm has been benchmarked" in text
    assert "multirow" not in text


# ---------------------------------------------------------------------------
# 4. Seed-aligned pairing
# ---------------------------------------------------------------------------


def test_paired_tests_align_on_seed_not_file_order():
    rewards_a = np.array([100.0, 200.0, 300.0])
    wins_a = np.array([1, 1, 1])
    seeds_a = np.array([1000, 1001, 1002])
    # Same games, deliberately reversed file order and one shifted reward.
    rewards_b = np.array([310.0, 210.0, 110.0])
    wins_b = np.array([1, 1, 1])
    seeds_b = np.array([1002, 1001, 1000])

    st = sa.compute_paired_tests(rewards_a, wins_a, rewards_b, wins_b, seeds_a, seeds_b)
    # After seed alignment, (a - b) is -10 for every seed.
    assert st["n"] == 3
    assert st["mean_diff"] == pytest.approx(-10.0)


def test_paired_tests_fall_back_to_positional_without_seeds():
    a = np.array([10.0, 20.0])
    b = np.array([1.0, 2.0])
    one = np.ones(2, dtype=int)
    st = sa.compute_paired_tests(a, one, b, one)
    assert st["n"] == 2
    assert st["mean_diff"] == pytest.approx(13.5)


def test_paired_tests_ignore_non_matching_seeds():
    a = np.array([100.0, 200.0])
    b = np.array([50.0])
    one_a = np.ones(2, dtype=int)
    one_b = np.ones(1, dtype=int)
    st = sa.compute_paired_tests(a, one_a, b, one_b, np.array([1000, 1001]), np.array([1002]))
    # No shared seed -> falls back to min-length comparison rather than erroring.
    assert st["n"] == 1


# ---------------------------------------------------------------------------
# 4b. Noise-floor statistics
# ---------------------------------------------------------------------------


def test_paired_stats_does_not_call_zero_variance_significant():
    """A deterministic constant difference has no sampling error to test."""
    from experiments.p8_noise_study import paired_stats

    st = paired_stats([-0.0008] * 10)  # e.g. revisit, constant per seed
    assert st["degenerate"] is True
    assert st["significant"] is False
    assert st["p_ttest"] == 1.0


def test_paired_stats_reports_a_real_shift():
    from experiments.p8_noise_study import paired_stats

    deltas = [0.001, -0.0004, 0.0012, 0.0002, 0.0009, -0.0001, 0.0011, 0.0006, 0.0008, 0.0003]
    st = paired_stats(deltas)
    assert st["degenerate"] is False
    assert st["delta_mean"] == pytest.approx(0.00056, abs=1e-6)
    assert st["ci95_low"] < st["delta_mean"] < st["ci95_high"]


def test_paired_stats_null_effect_is_not_significant():
    from experiments.p8_noise_study import paired_stats

    deltas = [0.0017, 0.0007, 0.0024, -0.0005, -0.0011, -0.0038, 0.0028, 0.0014, -0.0041, 0.0051]
    st = paired_stats(deltas)
    # The P8 clean re-check: mean is positive but the CI straddles zero.
    assert st["ci95_low"] < 0.0 < st["ci95_high"]
    assert st["significant"] is False



# ---------------------------------------------------------------------------
# 5. P9 plan: held-out guard, matrix coverage, catalog validation
# ---------------------------------------------------------------------------


def test_p9_refuses_training_seeds():
    from experiments.p9_plan import HeldOutSeedError, validate_heldout_seeds

    for bad in (0, 5, 199, 999):
        with pytest.raises(HeldOutSeedError):
            validate_heldout_seeds(bad, 10)
    validate_heldout_seeds(1000, 500)


def test_p9_plan_covers_requested_ablations():
    from experiments.p9_plan import build_plan

    plan = build_plan(groups=("ablations",), episodes=5)
    flags = {tuple(r["ablate"]) for r in plan}
    for required in ("no_horizon", "no_tt", "no_pondering", "no_inference"):
        assert (required,) in flags
    # Each ablation arm must hit all three paper layouts.
    assert all(r["layouts"] == ["smallClassic", "mediumClassic", "originalClassic"] for r in plan)


def test_p9_plan_commands_are_held_out_and_well_formed():
    from experiments.p9_plan import build_plan, command_for

    plan = build_plan(groups=("main",), agents=["E1", "E6", "E7"], episodes=500, include_baselines=False)
    assert len(plan) == 1
    cmd = command_for(plan[0])
    assert "--base-seed 1000" in cmd
    assert "--episodes 500" in cmd
    for code in ("E1", "E6", "E7"):
        assert code in cmd


def test_p9_plan_validates_against_real_catalog():
    from experiments.p9_plan import build_plan, validate_plan

    plan = build_plan(groups=("main", "ablations"), episodes=5, include_baselines=False)
    # instantiate=False keeps this a pure metadata check (no agent construction).
    assert validate_plan(plan, instantiate=False) == []


def test_p9_plan_instantiates_every_factory():
    from experiments.p9_plan import build_plan, validate_plan

    plan = build_plan(groups=("main",), agents=["E6", "E7"], episodes=5, include_baselines=False)
    assert validate_plan(plan, instantiate=True) == []


def test_p9_plan_rejects_unknown_agent_code():
    from experiments.p9_plan import build_plan, validate_plan

    plan = build_plan(groups=("main",), agents=["E6"], episodes=5, include_baselines=False)
    plan[0]["agents"] = ["E6", "E99"]
    problems = validate_plan(plan, instantiate=False)
    assert any("E99" in p for p in problems)


# ---------------------------------------------------------------------------
# 6. Compact two-table manuscript summary (E1/E4/E6/E7 only)
# ---------------------------------------------------------------------------


def _assert_tabular_arity(text: str) -> None:
    """Every row must have exactly as many cells as its column spec declares.

    This is not pedantry: the first draft of the compact generator declared nine
    columns for an eight-cell ablation table, which compiles without error only by
    silently shifting every value one column to the right.
    """
    import re

    for match in re.finditer(r"\\begin\{tabular\}\{([a-z]+)\}(.*?)\\end\{tabular\}", text, re.S):
        spec, body = match.group(1), match.group(2)
        cols = len(spec)
        body = re.sub(r"\\(top|mid|bottom)rule", "", body)
        for row in [r.strip() for r in body.split("\\\\") if r.strip()]:
            span = re.match(r"\\multicolumn\{(\d+)\}", row)
            cells = row.count("&") + 1
            if span and int(span.group(1)) == cols and cells == 1:
                continue
            assert cells == cols, f"row has {cells} cells, spec {spec}:\n{row}"


def test_compact_tables_render_two_floats_without_baselines(raw_dir, tmp_path):
    """The compact file must stay small: four core agents, two table floats."""
    from experiments import compact_tables as ct

    ct.MISSING.clear()
    seeds = [1000, 1001, 1002]
    for i, agent_id in enumerate([aid for aid, _ in ct.CORE_AGENTS]):
        _write_raw(
            raw_dir / f"{agent_id}_smallClassic.csv",
            seeds,
            [1, 1, 0],
            [1000.0 + i, 1100.0 + i, 900.0 + i],
            dt=1.0 + i,
        )
    out = tmp_path / "compact.tex"
    n_main, n_abl, n_dir = ct.build(out)
    assert n_main == 1  # one layout survived
    assert n_abl == 0 and n_dir == 0
    text = out.read_text(encoding="utf-8")

    assert text.count("\\begin{table*}") == 2
    assert text.count("\\end{table*}") == 2
    assert "\\label{tab:compact_main_results}" in text
    assert "\\label{tab:compact_ablation_generalisation}" in text
    # No baselines and no non-core agents leaked into the compact summary.
    for banned in ("B1: Random", "B3: Reflex", "E2:", "E3:", "E5:"):
        assert banned not in text
    for label in ("E1: Expectimax", "E4: Fast", "E6: Sync", "E7: Async"):
        assert label in text
    _assert_tabular_arity(text)


def test_compact_tables_derive_numbers_from_csv_and_skip_absent_arms(raw_dir, tmp_path):
    """Rows come from the raw CSVs; a missing arm is skipped, never invented."""
    from experiments import compact_tables as ct

    ct.MISSING.clear()
    seeds = [1000, 1001]
    _write_raw(raw_dir / f"{ct.REF_ID}_smallClassic.csv", seeds, [1, 1], [1500.0, 1500.0])
    _write_raw(
        raw_dir / f"{sa.E6_ID}_smallClassic.csv", seeds, [1, 0], [1900.0, 1700.0], dt=2.0
    )
    # One ablation arm, so panel (a) is populated too (headline: whole-model row).
    _write_raw(
        raw_dir / f"{sa.E6_ID}_ablate_no_horizon_smallClassic.csv",
        seeds,
        [1, 0],
        [1800.0, 1500.0],
        dt=1.5,
    )
    # E1 and E7 CSVs deliberately absent.

    out = tmp_path / "compact_partial.tex"
    n_main, n_abl, _ = ct.build(out)
    assert n_abl == 1
    text = out.read_text(encoding="utf-8")

    assert "1800.0 $\\pm$ 100.0" in text  # E6 mean/SE straight from the CSV
    assert "$-$ horizon pruning" in text
    assert "E1: Expectimax" not in text
    assert "E7: Async" not in text
    # The reference row must not claim a fake delta.
    assert "Ref." in text
    assert ct.MISSING  # reported, not silently dropped
    _assert_tabular_arity(text)

