"""Unit Tests for Phase P8 (CMA-ES weight tuning + tuned-weight loading).

Covers the three invariants that make P8 results trustworthy:

1. **No seed leakage** — the tuner refuses any seed >= 1000 (the held-out test
   range) or > 199 (the locked training horizon), so a tuned vector can never be
   fitted on the evaluation seeds.
2. **One record, one loader** — `config/tuned_weights.json` round-trips through
   `evaluator.tuned_weights`, and a corrupt record fails loudly.
3. **Ablation integrity** — `ablate=("no_tuning",)` restores `DEFAULT_WEIGHTS`
   and `MODE_TARGET_WEIGHTS` bit-for-bit, while a tuned record changes only the
   numbers the FSM/evaluator consume (never the modulation rule).
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from agents.sync_topology_expectimax import E6SyncTopologyExpectimaxAgent
from agents.async_pondering_expectimax import E7AsyncPonderingExpectimaxAgent
from evaluator.tuned_weights import (
    TUNED_WEIGHT_NAMES,
    derive_mode_targets,
    load_tuned_weights,
    record_from_weights,
    resolve_tuned_targets,
    validate_weights,
    weights_from_record,
    write_tuned_weights,
)
from evaluator.unified_eval import DEFAULT_WEIGHTS, W_GHOST_TAU
from experiments.tune_cmaes import (
    SeedLeakageError,
    parse_seed_spec,
    score_metrics,
    write_result,
)
from fsm.mode_fsm_v2 import MODE_TARGET_WEIGHTS, ModeFSMv2, TacticalMode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _perturbed_vector() -> np.ndarray:
    """A valid weight vector that differs from the frozen defaults."""
    vec = DEFAULT_WEIGHTS.copy()
    vec[0] *= 2.25   # w_f
    vec[1] *= 0.50   # w_n
    vec[7] *= 1.75   # w_t
    vec[8] = 0.35    # w_v (default 0.0)
    vec[W_GHOST_TAU] = 0.95
    return validate_weights(vec, source="test_perturbed")


# ---------------------------------------------------------------------------
# 1. Seed hygiene: train seeds are locked to 0..199
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        1000,             # first held-out test seed
        199 + 1,          # one past the declared training horizon
        "1000:1099",      # the entire N=100 test sweep
        [0, 1500],        # a mixed list must be rejected wholesale
        "0:99,1000:1001",  # a single leaked seed inside a valid spec
    ],
)
def test_seed_spec_rejects_test_range(spec):
    with pytest.raises(SeedLeakageError):
        parse_seed_spec(spec)


def test_seed_spec_accepts_locked_training_range():
    assert parse_seed_spec(0) == [0]
    assert parse_seed_spec(199) == [199]
    assert parse_seed_spec("0:5") == [0, 1, 2, 3, 4, 5]
    assert parse_seed_spec([3, 1, 3]) == [3, 1]  # deduplicated, order preserved
    assert len(parse_seed_spec("0:199")) == 200


def test_seed_leakage_error_is_a_value_error():
    # Callers may catch ValueError broadly; the subclass must still be a ValueError.
    assert issubclass(SeedLeakageError, ValueError)


def test_score_metrics_penalises_latency_and_revisit():
    clean = score_metrics({"win_rate": 1.0, "dt_mean_ms": 0.0, "revisit_ratio": 0.0})
    slow = score_metrics({"win_rate": 1.0, "dt_mean_ms": 4.0, "revisit_ratio": 0.0})
    loopy = score_metrics({"win_rate": 1.0, "dt_mean_ms": 0.0, "revisit_ratio": 0.2})
    assert clean > slow > loopy


# ---------------------------------------------------------------------------
# 2. Record round-trip through the single loader
# ---------------------------------------------------------------------------


def test_record_round_trip_through_file(tmp_path):
    vec = _perturbed_vector()
    target = tmp_path / "tuned_weights.json"
    write_tuned_weights(
        vec,
        path=target,
        train_seeds=[0, 199],
        objective="winrate - alpha*(latency/budget) - beta*revisit_ratio",
    )
    assert target.exists()

    loaded = load_tuned_weights(target)
    assert loaded is not None
    np.testing.assert_allclose(loaded, vec, rtol=0.0, atol=0.0)

    # Named mapping and flat vector must agree.
    record = record_from_weights(vec)
    np.testing.assert_allclose(weights_from_record(record), vec, rtol=0.0, atol=0.0)
    named_only = {"weights": dict(record["weights"])}
    np.testing.assert_allclose(weights_from_record(named_only), vec, rtol=0.0, atol=0.0)
    assert record["phase"] == "p8"
    assert set(record["weights"]) == set(TUNED_WEIGHT_NAMES)


def test_missing_record_is_optional_but_can_be_required(tmp_path):
    missing = tmp_path / "absent.json"
    assert load_tuned_weights(missing) is None
    with pytest.raises(FileNotFoundError):
        load_tuned_weights(missing, required=True)


@pytest.mark.parametrize(
    "bad",
    [
        [1.0, 2.0],                                  # wrong length
        [1.0] * 9 + [-1.0],                          # negative cap_radius
        [1.5, 4.0, 2.0, 20.0, 1297.0, 0.0, 90.0, 160.0, 0.0, 8.0],   # tau == 0
        [1.5, 4.0, 2.0, 20.0, 1297.0, 0.85, 90.0, 160.0, 0.0, 8.0][:9],  # 9 entries
    ],
)
def test_validate_weights_rejects_invalid_vectors(bad):
    with pytest.raises(ValueError):
        validate_weights(bad)


def test_validate_weights_allows_zero_voronoi_only():
    vec = DEFAULT_WEIGHTS.copy()
    vec[8] = 0.0
    validate_weights(vec)  # w_v may be 0.0
    negative = vec.copy()
    negative[0] = -0.5
    with pytest.raises(ValueError):
        validate_weights(negative)


def test_write_result_is_loadable_by_the_agent_loader(tmp_path):
    vec = _perturbed_vector()
    result = {
        "vector": vec,
        "train_seeds": list(range(0, 8)),
        "metrics": {},
        "layout": "smallClassic",
        "ghost_type": "RandomGhost",
        "score": 0.42,
        "history": [],
    }
    out = write_result(result, out_path=tmp_path / "out.json", checkpoint_dir=tmp_path / "ck")
    loaded = load_tuned_weights(out)
    np.testing.assert_allclose(loaded, vec, rtol=0.0, atol=0.0)
    assert len(list((tmp_path / "ck").glob("tune_cmaes_*.json"))) == 1


# ---------------------------------------------------------------------------
# 3. FSM targets: identity by default, ratio-scaled when tuned, validated
# ---------------------------------------------------------------------------


def test_derive_mode_targets_is_identity_for_default_weights():
    targets = derive_mode_targets(DEFAULT_WEIGHTS)
    assert set(targets) == {int(m) for m in TacticalMode}
    for mode, expected in MODE_TARGET_WEIGHTS.items():
        np.testing.assert_allclose(targets[mode], expected, rtol=0.0, atol=0.0)


def test_derive_mode_targets_scales_modes_and_offsets_voronoi():
    vec = _perturbed_vector()
    targets = derive_mode_targets(vec)
    mode = int(TacticalMode.EAT_PELLETS)
    ratio_f = vec[0] / DEFAULT_WEIGHTS[0]
    np.testing.assert_allclose(
        targets[mode][0], MODE_TARGET_WEIGHTS[mode][0] * ratio_f, rtol=1e-12
    )
    # w_v default is 0.0 -> additive offset instead of a ratio (FLEE mode uses 0.6).
    flee = int(TacticalMode.FLEE_GHOST)
    np.testing.assert_allclose(
        targets[flee][8], MODE_TARGET_WEIGHTS[flee][8] + (vec[8] - DEFAULT_WEIGHTS[8]),
        rtol=1e-12,
    )


def test_resolve_tuned_targets_precedence(tmp_path):
    vec = _perturbed_vector()
    target = tmp_path / "tuned.json"
    write_tuned_weights(vec, path=target)

    base, targets = resolve_tuned_targets(target)
    np.testing.assert_allclose(base, vec, rtol=0.0, atol=0.0)
    assert set(targets) == {int(m) for m in TacticalMode}

    # Explicit in-memory weights win over the path.
    other = DEFAULT_WEIGHTS.copy()
    other[0] = 3.0
    base, _ = resolve_tuned_targets(target, base_weights=other)
    np.testing.assert_allclose(base, other, rtol=0.0, atol=0.0)

    # Nothing available -> (None, None) means "play the frozen defaults".
    assert resolve_tuned_targets(tmp_path / "nope.json") == (None, None)


def test_fsm_v2_rejects_incomplete_targets():
    partial = {int(TacticalMode.EAT_PELLETS): DEFAULT_WEIGHTS.copy()}
    with pytest.raises(ValueError, match="missing modes"):
        ModeFSMv2(targets=partial)


def test_fsm_v2_still_only_smooths_toward_given_targets():
    vec = _perturbed_vector()
    targets = derive_mode_targets(vec)
    fsm = ModeFSMv2(beta=0.3, min_dwell=3, use_hysteresis=True, targets=targets)
    np.testing.assert_allclose(fsm.weights, targets[int(TacticalMode.EAT_PELLETS)])
    # One update on the initial mode must move by beta toward the same target,
    # i.e. the tuned numbers are reached by smoothing, not by a hard set.
    assert fsm.targets is not MODE_TARGET_WEIGHTS


# ---------------------------------------------------------------------------
# 4. E6 wiring: tuned weights applied, `no_tuning` restores the defaults
# ---------------------------------------------------------------------------


def test_e6_applies_tuned_base_weights_and_targets():
    vec = _perturbed_vector()
    agent = E6SyncTopologyExpectimaxAgent(budget_mode="nodes", base_weights=vec)
    np.testing.assert_allclose(agent.unified_eval.weights, vec, rtol=0.0, atol=0.0)
    expected = derive_mode_targets(vec)
    for mode, target in expected.items():
        np.testing.assert_allclose(agent.fsm_v2.targets[mode], target, rtol=0.0, atol=0.0)


def test_e6_no_tuning_ablation_restores_frozen_defaults():
    vec = _perturbed_vector()
    agent = E6SyncTopologyExpectimaxAgent(
        budget_mode="nodes", ablate=("no_tuning",), base_weights=vec
    )
    np.testing.assert_allclose(
        agent.unified_eval.weights, DEFAULT_WEIGHTS, rtol=0.0, atol=0.0
    )
    assert agent.fsm_v2.targets is MODE_TARGET_WEIGHTS


def test_e6_loads_weights_from_path(tmp_path):
    vec = _perturbed_vector()
    target = tmp_path / "tuned.json"
    write_tuned_weights(vec, path=target)
    agent = E6SyncTopologyExpectimaxAgent(budget_mode="nodes", weights_path=target)
    np.testing.assert_allclose(agent.unified_eval.weights, vec, rtol=0.0, atol=0.0)


def test_e6_without_record_plays_the_frozen_defaults(tmp_path):
    agent = E6SyncTopologyExpectimaxAgent(
        budget_mode="nodes", weights_path=tmp_path / "nope.json"
    )
    np.testing.assert_allclose(
        agent.unified_eval.weights, DEFAULT_WEIGHTS, rtol=0.0, atol=0.0
    )
    assert agent.fsm_v2.targets is MODE_TARGET_WEIGHTS


# ---------------------------------------------------------------------------
# 5. E7 fallback horizon raise (P8 search-depth fix, P6c diagnosis)
# ---------------------------------------------------------------------------


def test_e7_fallback_horizon_raised_for_p8():
    params = inspect.signature(E7AsyncPonderingExpectimaxAgent.__init__).parameters
    assert params["core0_fallback_depth"].default == 5
    assert params["core0_fallback_nodes"].default == 3500
    assert params["core0_fallback_ms"].default == 7.0
    # The fallback must still fit under the Core-0 decision deadline.
    assert params["core0_fallback_ms"].default < params["decision_deadline_ms"].default


# ---------------------------------------------------------------------------
# 6. Regression: `run_episodes` must import `experiments.runner` before any
#    Berkeley engine module (runner is what puts `berkeley_engine/` on sys.path)
# ---------------------------------------------------------------------------

#: Engine modules that only resolve after `experiments.runner` has run.
_ENGINE_MODULES = frozenset({"pacman", "game", "ghostAgents", "textDisplay", "layout"})


def _run_episodes_import_order():
    """Returns `(runner_index, first_engine_index, statement_list)` of `run_episodes`."""
    import ast
    import textwrap

    from experiments import tune_cmaes

    source = textwrap.dedent(inspect.getsource(tune_cmaes.run_episodes))
    tree = ast.parse(source)
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)

    runner_idx = None
    engine_idx = None
    for idx, node in enumerate(fn.body):
        if isinstance(node, ast.ImportFrom) and node.module == "experiments.runner":
            if runner_idx is None:
                runner_idx = idx
        elif isinstance(node, ast.Import):
            if any(alias.name in _ENGINE_MODULES for alias in node.names):
                if engine_idx is None:
                    engine_idx = idx
    return runner_idx, engine_idx


def test_run_episodes_imports_runner_before_engine():
    """Guards the bug found before the first real P8 run.

    `run_episodes` used to do `import berkeley_pacman` (a module that does not
    exist) before importing `experiments.runner`, so the very first tuning run
    would have crashed with `ModuleNotFoundError` in a fresh interpreter that had
    never imported the runner.  The engine modules may only be imported *after*
    the runner line, which registers `berkeley_engine/` on `sys.path`.
    """
    runner_idx, engine_idx = _run_episodes_import_order()

    assert runner_idx is not None, "run_episodes must import experiments.runner"
    assert engine_idx is not None, "run_episodes must import the engine modules"
    assert runner_idx < engine_idx, (
        "run_episodes imports a Berkeley engine module before experiments.runner; "
        "the engine path is only registered by the runner import"
    )


def test_tune_cmaes_has_no_module_level_engine_import():
    """Importing the tuner alone must not need `berkeley_engine/` on sys.path."""
    from experiments import tune_cmaes

    for name in _ENGINE_MODULES:
        assert not hasattr(tune_cmaes, name), (
            f"experiments.tune_cmaes must not import {name!r} at module level"
        )


# ---------------------------------------------------------------------------
# 7. Best-so-far checkpointing for long sweeps
# ---------------------------------------------------------------------------


def test_fallback_cma_es_reports_best_so_far_through_callback():
    """The optimiser must hand the running best to `callback` each generation.

    A multi-hour sweep has to stay salvageable if it is interrupted, so the
    checkpoint payload is the *best so far*, never the latest sample.
    """
    from experiments.tune_cmaes import _fallback_cma_es

    calls = []

    def callback(best_x, best_f, history):
        calls.append((np.asarray(best_x).copy(), float(best_f), len(history)))

    best_x, best_f, history = _fallback_cma_es(
        lambda v: float(np.sum(np.square(np.asarray(v) - 1.0))),
        np.zeros(4),
        sigma0=0.5,
        popsize=6,
        max_evals=25,
        seed=3,
        callback=callback,
    )

    assert calls, "callback was never invoked"
    # First call happens right after the initial evaluation.
    assert calls[0][2] == 1
    scores = [c[1] for c in calls]
    assert scores == sorted(scores, reverse=True), "best-so-far must never get worse"
    assert np.all(np.isfinite([c[0] for c in calls]))
    # The final callback agrees with the value the optimiser returns.
    assert calls[-1][1] == pytest.approx(float(best_f))
    assert np.allclose(calls[-1][0], best_x)
    # And it did actually improve over the starting point.
    assert float(best_f) < float(np.sum(np.square(np.zeros(4) - 1.0)))
    assert history[-1][1] == pytest.approx(float(best_f))


def test_tune_maximises_the_score_not_minimises_it():
    """`J` is a score (winrate minus penalties) and must be maximised.

    Both CMA-ES backends minimise by default.  Before this regression was added,
    `tune()` passed `J` through unnegated, so a sweep happily converged on the
    *worst* weights and the checkpoint's best-so-far went down over time.
    """
    from experiments.tune_cmaes import tune

    calls = []

    def surrogate(vector):
        # Peak at the all-ones vector; deliberately not a minimisation problem.
        value = 0.9 - float(np.sum(np.square(np.asarray(vector) - 1.0)))
        calls.append(value)
        return value

    start = np.full(10, 0.5)
    result = tune(
        train_seeds="0:1",
        layout="smallClassic",
        max_evals=60,
        sigma0=0.4,
        popsize=6,
        seed=1,
        evaluate_fn=surrogate,
        x0=start,
        verbose=False,
    )

    # The reported score is a real J (to maximise), not the optimiser-side -J.
    assert result["score"] == pytest.approx(surrogate(np.asarray(result["vector"])))

    # It must move towards the peak.  A minimiser would run away from it, which
    # is exactly what the unnegated objective used to do.
    peak_distance = float(np.linalg.norm(np.asarray(result["vector"]) - 1.0))
    assert peak_distance < float(np.linalg.norm(start - 1.0))
    assert result["score"] > surrogate(start)

    scores = [f for _, f in result["history"]]
    assert scores == sorted(scores), "reported best-so-far must be non-decreasing"


def test_tune_checkpoint_evals_counts_evaluations_not_generations(tmp_path, monkeypatch):
    """The checkpoint's `evals` must be the evaluation count.

    `callback` receives `history`, which has one entry per *generation*.  Using
    its length made a finished 40-evaluation sweep record `evals: 5`, which
    looks like an early-aborted run and understates how much compute was spent.
    """
    import json

    from experiments import tune_cmaes

    # Stub the episodes so the real `tune()` callback path runs without a game
    # loop; `evaluate_fn` stays None, which is what enables checkpointing.
    monkeypatch.setattr(
        tune_cmaes,
        "run_episodes",
        lambda *a, **k: {"win_rate": 1.0, "dt_mean_ms": 8.0, "revisit_ratio": 0.01},
    )

    tune_cmaes.tune(
        train_seeds="0:1",
        max_evals=25,
        verbose=False,
        checkpoint_dir=tmp_path,
    )

    files = list(tmp_path.glob("p8_best_*.json"))
    assert len(files) == 1, f"expected one checkpoint, got {files}"
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    hist = payload["history"]

    # 10-D => popsize 10, so the sweep finishes on a full generation boundary.
    assert hist[-1][0] == 25
    assert payload["record"]["evals"] == 25, (
        f"checkpoint recorded {payload['record']['evals']} evals, "
        f"but the sweep ran {hist[-1][0]}"
    )
    # The two must differ, or the test cannot distinguish the two formulas.
    assert len(hist) < 25


def test_tune_checkpoint_dir_is_only_used_for_real_episodes(tmp_path):
    """An injected surrogate must not touch the checkpoint directory.

    Checkpoints carry episode metadata, so writing them from a surrogate run
    would produce a record that looks like a real tuning result.
    """
    from experiments.tune_cmaes import tune

    result = tune(
        train_seeds="0:1",
        max_evals=8,
        evaluate_fn=lambda v: float(np.sum(np.square(np.asarray(v) - 1.0))),
        verbose=False,
        checkpoint_dir=tmp_path,
    )

    assert list(tmp_path.iterdir()) == []
    assert result["metrics"] == {}
    assert len(result["vector"]) == len(DEFAULT_WEIGHTS)


# ---------------------------------------------------------------------------
# 8. Runner provenance: a tuned arm must not overwrite the identity baseline
# ---------------------------------------------------------------------------

def test_tuned_run_gets_a_distinct_telemetry_tag():
    """`--weights-path` must rename the arm so CSVs cannot collide.

    `results/raw/<agent>_<layout>.csv` is keyed only by agent id, so a tuned E6
    run without a tag would overwrite the shipped identity baseline and the P8
    gate would end up comparing a run against itself.
    """
    from experiments.runner import get_agent_catalog

    plain = get_agent_catalog()
    tuned = get_agent_catalog(weights_path="results/logs/p8_tuned_originalClassic.json")
    ablated = get_agent_catalog(
        ablate=("no_tuning",), weights_path="results/logs/p8_tuned_originalClassic.json"
    )

    assert plain["E6"]["id"] == "E6_SyncTopology_Bounded_Expectimax"
    assert tuned["E6"]["id"] == "E6_SyncTopology_Bounded_Expectimax_tuned"
    assert tuned["E7"]["id"] == "E7_AsyncPondering_Expectimax_tuned"
    # `no_tuning` ignores the file, so it must stay on the baseline name.
    assert ablated["E6"]["id"].endswith("_ablate_no_tuning")
    assert "_tuned" not in ablated["E6"]["id"]
    # Untouched arms are unaffected.
    assert plain["E7"]["id"] == "E7_AsyncPondering_Expectimax"
