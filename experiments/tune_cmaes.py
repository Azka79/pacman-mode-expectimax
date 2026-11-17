"""Phase P8: CMA-ES tuning of the single unified evaluator `E(s; w)`.

`IMPROVEMENT_PLAN` P8 asks for a CMA-ES sweep over the 10-element weight vector of
`evaluator/unified_eval.py`, scored by the objective

    J(w) = winrate(w) - alpha * (latency(w) / budget) - beta * revisit_ratio(w)

evaluated on **training seeds 0..199**, while the held-out test seeds `1000+` stay
untouched.  This module enforces that split at the parser level: asking for a seed
`>= 1000` (the test range) or `> 199` raises `SeedLeakageError` instead of silently
training on the test set.

Design notes
------------
* The *search* side of the pipeline is untouched.  Tuning only moves the weight
  vector `w`; the FSM still modulates `w_t` smoothly and no per-action bonus is
  introduced (AGENTS.md rule 4).
* The objective is injectable (`evaluate_fn`) so the optimiser can be unit-tested
  without running real games, and so a cheaper surrogate can be swapped in later.
* `cma` is used when installed; otherwise a compact full-covariance CMA-ES written
  in NumPy takes over.  Both share the same `ask`/`tell` surface.
* The winning vector is written with `evaluator.tuned_weights.write_tuned_weights`,
  the exact format E6/E7 already load, so `config/tuned_weights.json` needs no
  bespoke handling.

Usage
-----
    python -m experiments.tune_cmaes --train-seeds 0:199 --layout smallClassic \\
        --max-evals 200 --out config/tuned_weights.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python experiments/tune_cmaes.py`
    sys.path.insert(0, str(ROOT))

from config import TIME_BUDGET_MS  # noqa: E402
from evaluator.tuned_weights import (  # noqa: E402
    TUNED_WEIGHT_NAMES,
    record_from_weights,
    validate_weights,
    write_tuned_weights,
)
from evaluator.unified_eval import (  # noqa: E402
    DEFAULT_WEIGHTS,
    W_CAP_RADIUS,
    W_GHOST_TAU,
)

#: Held-out evaluation seeds start here (IMPROVEMENT_PLAN P9 uses 1000..1249).
TEST_SEED_FLOOR = 1000

#: Training seeds are locked to the first half-open range of the plan.
TRAIN_SEED_MAX = 199

#: Objective coefficients (documented in the written record).
ALPHA_LATENCY = 0.25
BETA_REVISIT = 0.50

#: Keys of (layout, ghost, budget-mode, factory) whose JIT warm-up already ran.
_WARMED: set = set()

#: Hard bound on |w| so a runaway sample cannot produce absurd potentials.
WEIGHT_CLIP = 1.0e5


class SeedLeakageError(ValueError):
    """Raised when a train-seed request would mix in held-out test seeds."""


# ---------------------------------------------------------------------------
# Seed handling
# ---------------------------------------------------------------------------


def parse_seed_spec(spec) -> list[int]:
    """Parses a seed specification into an explicit list, refusing test seeds.

    Accepts an int, an iterable of ints, or a string using comma separated
    singletons and `a:b` (inclusive) ranges, e.g. `"0:99,150:199"`.

    Raises `SeedLeakageError` when any seed falls in the held-out test range
    (`>= TEST_SEED_FLOOR`) or beyond the declared training horizon
    (`> TRAIN_SEED_MAX`), and `ValueError` on malformed input.
    """
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        seeds = [int(spec)]
    elif isinstance(spec, str):
        seeds = []
        for chunk in spec.replace(" ", "").split(","):
            if not chunk:
                continue
            if ":" in chunk:
                lo_s, _, hi_s = chunk.partition(":")
                try:
                    lo, hi = int(lo_s), int(hi_s)
                except ValueError as exc:
                    raise ValueError(f"invalid seed range {chunk!r}") from exc
                if hi < lo:
                    raise ValueError(f"descending seed range {chunk!r}")
                seeds.extend(range(lo, hi + 1))
            else:
                try:
                    seeds.append(int(chunk))
                except ValueError as exc:
                    raise ValueError(f"invalid seed {chunk!r}") from exc
    else:
        try:
            seeds = [int(s) for s in spec]
        except TypeError as exc:
            raise ValueError(f"unsupported seed spec {spec!r}") from exc

    if not seeds:
        raise ValueError("seed spec is empty")
    for seed in seeds:
        if seed < 0:
            raise ValueError(f"seeds must be >= 0, got {seed}")
        if seed >= TEST_SEED_FLOOR:
            raise SeedLeakageError(
                f"seed {seed} is in the held-out test range (>= {TEST_SEED_FLOOR}); "
                "P8 must train on seeds 0..199 only"
            )
        if seed > TRAIN_SEED_MAX:
            raise SeedLeakageError(
                f"seed {seed} exceeds the locked training horizon "
                f"(0..{TRAIN_SEED_MAX}); declare a new split before using it"
            )
    # Deduplicate while preserving order so paired comparisons stay stable.
    return list(dict.fromkeys(seeds))


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


def _clip_weights(vector) -> np.ndarray:
    """Projects a sample back into the feasible box and revalidates it.

    CMA-ES is unconstrained; a sampled component may go negative or drive
    `ghost_tau`/`cap_radius` through zero, which `validate_weights` rejects.
    Clamping keeps the optimiser alive without ever handing an invalid vector to
    the evaluator.
    """
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    arr = np.clip(arr, 0.0, WEIGHT_CLIP)  # negative potentials are meaningless
    # Strictly positive decay constant / capsule radius.
    arr[W_GHOST_TAU] = max(float(arr[W_GHOST_TAU]), 1.0e-3)
    arr[W_CAP_RADIUS] = max(float(arr[W_CAP_RADIUS]), 1.0e-3)
    return validate_weights(arr)


def score_metrics(metrics: dict, *, alpha: float = ALPHA_LATENCY, beta: float = BETA_REVISIT) -> float:
    """Turns aggregate episode metrics into the scalar P8 objective `J`.

    `metrics` must provide `win_rate` (0..1), `dt_mean_ms`, `revisit_ratio`
    (0..1).  Latency is normalised by the 40 ms real-time budget so the penalty is
    on the same scale as the win rate.
    """
    win = float(metrics["win_rate"])
    latency = float(metrics.get("dt_mean_ms", 0.0))
    revisit = float(metrics.get("revisit_ratio", 0.0))

    lat_norm = latency / float(TIME_BUDGET_MS) if TIME_BUDGET_MS > 0 else 0.0
    return win - alpha * lat_norm - beta * revisit


def run_episodes(
    weights,
    *,
    layout: str = "smallClassic",
    seeds=(0, 1),
    ghost_type: str = "random",
    max_steps: int = 3000,
    budget_mode: str = "time",
    agent_factory=None,
) -> dict:
    """Plays one seeded episode per seed and returns aggregate metrics.

    Deliberately lean: no telemetry CSVs, no progress bar, no GUI.  The rules,
    ghost construction and decision timing all come from `experiments.runner` so
    the numbers stay comparable with the benchmark suite.
    """
    # Import the runner first: it puts `berkeley_engine/` on `sys.path`, so the
    # engine modules below only resolve after this line has run.
    from experiments.runner import (
        TimedAgentWrapper,
        _make_ghosts,
        load_berkeley_layout,
    )

    import ghostAgents
    import pacman as berkeley_pacman
    import textDisplay

    w = _clip_weights(weights)
    lay = load_berkeley_layout(layout)
    if lay is None:
        raise ValueError(f"layout {layout!r} not found")

    if agent_factory is None:
        from agents.sync_topology_expectimax import E6SyncTopologyExpectimaxAgent

        # `base_weights` takes precedence over the shipped JSON, so every candidate
        # is played with exactly the vector under evaluation.
        factory = lambda: E6SyncTopologyExpectimaxAgent(  # noqa: E731
            base_weights=w, budget_mode=budget_mode
        )
    else:
        factory = lambda: agent_factory(w)  # noqa: E731

    rules = berkeley_pacman.ClassicGameRules(timeout=30)

    # One full JIT/BFS warm-up so compilation never lands inside a measured
    # decision.  Capping it with a max-step wrapper was tried and rejected: the
    # still-cold kernels then compiled *inside* the first measured episode
    # (dt_mean 47 ms vs 20 ms, 200 s vs 72 s wall clock).  It runs at most once
    # per (layout, ghost, budget-mode, agent) instead of once per candidate.
    warm_key = (
        layout,
        ghost_type,
        budget_mode,
        "default" if agent_factory is None else id(agent_factory),
    )
    if warm_key not in _WARMED:
        warm = rules.newGame(
            lay,
            factory(),
            _make_ghosts(lay.getNumGhosts(), ghost_type),
            textDisplay.NullGraphics(),
            quiet=True,
            catchExceptions=False,
        )
        warm.run()
        _WARMED.add(warm_key)

    wins = 0
    dt_means: list[float] = []
    revisits: list[float] = []
    steps_all: list[int] = []
    scores: list[float] = []

    for seed in seeds:
        seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        agent = factory()
        pac = TimedAgentWrapper(agent, max_steps=max_steps)
        ghosts = _make_ghosts(lay.getNumGhosts(), ghost_type)
        game = rules.newGame(lay, pac, ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False)
        pac.game = game
        game.run()

        wins += int(bool(game.state.isWin()) and not pac.stalled)
        dt_means.append(float(np.mean(pac.dt_ms_list)) if pac.dt_ms_list else 0.0)
        revisits.append(float(pac.compute_trajectory_metrics(game.state)["revisit_ratio"]))
        steps_all.append(len(pac.dt_ms_list))
        scores.append(float(game.state.getScore()))

    return {
        "episodes": len(seeds),
        "win_rate": wins / len(seeds) if seeds else 0.0,
        "dt_mean_ms": float(np.mean(dt_means)) if dt_means else 0.0,
        "revisit_ratio": float(np.mean(revisits)) if revisits else 0.0,
        "steps_mean": float(np.mean(steps_all)) if steps_all else 0.0,
        "score_mean": float(np.mean(scores)) if scores else 0.0,
    }


# ---------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------


def _fallback_cma_es(
    objective,
    x0,
    *,
    sigma0=0.3,
    popsize=None,
    max_evals=200,
    seed=0,
    verbose=False,
    callback=None,
):
    """Compact full-covariance CMA-ES (Hansen's (mu/mu_w, lambda) formulation).

    Used when the `cma` package is unavailable.  Implements the standard rank-mu
    update with cumulative step-size adaptation; it is not bit-identical to the
    reference implementation but converges on smooth 10-D problems like this one.
    Returns `(best_x, best_f, history)`.
    """
    n = len(x0)
    xmean = np.asarray(x0, dtype=np.float64).copy()
    if popsize is None:
        popsize = 4 + int(3 * math.log(n))
    mu = popsize // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mueff = 1.0 / np.sum(weights**2)

    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))

    pc = np.zeros(n)
    ps = np.zeros(n)
    C = np.eye(n)
    sigma = float(sigma0)
    rng = np.random.default_rng(seed)
    evals = 0
    history: list[tuple[int, float]] = []
    best_x, best_f = xmean.copy(), objective(xmean)
    evals += 1
    history.append((evals, best_f))
    if callback is not None:
        callback(np.asarray(best_x, dtype=np.float64), float(best_f), list(history))

    gen = 0
    while evals < max_evals:
        gen += 1
        try:
            D2, B = np.linalg.eigh(C)
            D2 = np.maximum(D2, 1e-20)
            D = np.sqrt(D2)
        except np.linalg.LinAlgError:  # pragma: no cover - defensive
            C, D, B = np.eye(n), np.ones(n), np.eye(n)

        arz = rng.standard_normal((popsize, n))
        ary = arz @ np.diag(D) @ B.T
        arx = xmean + sigma * ary

        fit = np.empty(popsize)
        for k in range(popsize):
            if evals >= max_evals:
                fit[k] = np.inf
                continue
            fit[k] = objective(arx[k])
            evals += 1
        order = np.argsort(fit)
        if np.isfinite(fit[order[0]]) and fit[order[0]] < best_f:
            best_f = float(fit[order[0]])
            best_x = arx[order[0]].copy()

        sel = order[:mu]
        y_w = np.sum(weights[:, None] * (ary[sel] / sigma), axis=0)
        xmean = xmean + sigma * y_w

        invsqrtC = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ y_w)
        hsig = float(
            np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * gen)) / chi_n < (1.4 + 2 / (n + 1))
        )
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y_w

        rank_mu = np.zeros((n, n))
        for k, idx in enumerate(sel):
            yk = ary[idx] / sigma
            rank_mu += weights[k] * np.outer(yk, yk)
        C = (
            (1 - c1 - cmu) * C
            + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
            + cmu * rank_mu
        )
        C = 0.5 * (C + C.T)  # keep it symmetric against round-off
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1))
        sigma = min(max(sigma, 1e-8), 10.0)
        history.append((evals, best_f))
        if verbose:
            print(f"  gen {gen:>3}  evals {evals:>4}  best J {best_f:+.4f}  sigma {sigma:.4f}")
        if callback is not None:
            callback(np.asarray(best_x, dtype=np.float64), float(best_f), list(history))

    return best_x, best_f, history


def _run_cma(objective, x0, *, sigma0, popsize, max_evals, seed, verbose, callback=None):
    """Prefers the `cma` package, falling back to the NumPy implementation."""
    try:
        import cma  # type: ignore
    except ImportError:
        return _fallback_cma_es(
            objective,
            x0,
            sigma0=sigma0,
            popsize=popsize,
            max_evals=max_evals,
            seed=seed,
            verbose=verbose,
            callback=callback,
        )

    opts = {
        "seed": int(seed),
        "maxfevals": int(max_evals),
        "verbose": -9 if not verbose else -1,
        "bounds": [0.0, WEIGHT_CLIP],
    }
    if popsize:
        opts["popsize"] = int(popsize)
    es = cma.CMAEvolutionStrategy(list(map(float, x0)), float(sigma0), opts)
    history: list[tuple[int, float]] = []
    best = {"x": np.asarray(x0, dtype=np.float64).copy(), "f": math.inf}

    def wrapped(vec):
        val = objective(np.asarray(vec, dtype=np.float64))
        history.append((len(history) + 1, float(val)))
        if callback is not None and float(val) < best["f"]:
            best["f"] = float(val)
            best["x"] = np.asarray(vec, dtype=np.float64).copy()
            callback(best["x"], best["f"], list(history))
        return float(val)

    es.optimize(wrapped, iterations=max(1, int(max_evals)), verb_disp=0)
    best_x = np.asarray(es.result.xbest, dtype=np.float64)
    return best_x, float(es.result.fbest), history


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def tune(
    *,
    train_seeds="0:199",
    layout: str = "smallClassic",
    ghost_type: str = "random",
    max_evals: int = 200,
    sigma0: float = 0.3,
    popsize=None,
    seed: int = 0,
    budget_mode: str = "time",
    evaluate_fn=None,
    x0=None,
    verbose: bool = True,
    checkpoint_dir=None,
    checkpoint_name=None,
) -> dict:
    """Runs the CMA-ES sweep and returns `{"vector", "score", "metrics", "history"}`.

    `evaluate_fn(vector) -> float` may be supplied to bypass real episodes; it is
    what makes the optimiser testable without a game loop.

    When `checkpoint_dir` is given, the best-so-far vector is rewritten there
    after every generation so an interrupted multi-hour sweep stays salvageable.
    """
    seeds = parse_seed_spec(train_seeds)
    start = x0 if x0 is not None else DEFAULT_WEIGHTS
    injected = evaluate_fn is not None
    cache: dict[tuple, dict] = {}

    if not injected:

        def evaluate_fn(vector):  # noqa: F811 - intentional local definition
            key = tuple(np.round(_clip_weights(vector), 9).tolist())
            if key not in cache:
                cache[key] = run_episodes(
                    vector,
                    layout=layout,
                    seeds=seeds,
                    ghost_type=ghost_type,
                    budget_mode=budget_mode,
                )
            return score_metrics(cache[key])

    callback = None
    if checkpoint_dir is not None and not injected:
        cdir = Path(checkpoint_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        name = checkpoint_name or (
            f"p8_best_{layout}_{ghost_type}_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
        )
        ckpt = cdir / name

        def callback(best_x, neg_f, hist):  # noqa: F811 - intentional local definition
            # The optimiser minimises, so every value it reports is -J.
            best_f = -float(neg_f)
            record = record_from_weights(
                _clip_weights(best_x),
                train_seeds=[seeds[0], seeds[-1]],
                train_seed_count=len(seeds),
                layout=layout,
                ghost_type=ghost_type,
                budget_mode=budget_mode,
                score=best_f,
                # `hist` holds one entry per generation, so its length is the
                # generation count, not the evaluation count.  Each entry is
                # `(evals_so_far, best_f)`, so take the counter from the last.
                evals=int(hist[-1][0]),
                timestamp=datetime.now().isoformat(timespec="seconds"),
                note="P8 best-so-far checkpoint (may be superseded by the final run).",
            )
            ckpt.write_text(
                json.dumps(
                    _jsonable(
                        {"record": record, "history": _negate_history(hist)}
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )
            if verbose:
                print(f"  [checkpoint] evals {int(hist[-1][0]):>4}  best J {best_f:+.4f} -> {ckpt.name}")

    # `J` is a score to *maximise* (winrate minus penalties), while CMA-ES both in
    # the `cma` package and in `_fallback_cma_es` minimises.  Handing `J` in
    # directly would make the sweep hunt for the worst weights, so negate on the
    # way in and flip the reported values back on the way out.
    best_x, neg_best, history = _run_cma(
        lambda v: -float(evaluate_fn(v)),
        start,
        sigma0=sigma0,
        popsize=popsize,
        max_evals=max_evals,
        seed=seed,
        verbose=verbose,
        callback=callback,
    )
    best_f = -float(neg_best)
    history = _negate_history(history)

    # Re-measure the winner so the record carries real metrics, not just a score.
    # With an injected surrogate there are no episode metrics to report.
    vector = _clip_weights(best_x)
    metrics = (
        {}
        if injected
        else run_episodes(
            vector,
            layout=layout,
            seeds=seeds,
            ghost_type=ghost_type,
            budget_mode=budget_mode,
        )
    )
    # Report the score of the vector we actually ship.  Clamping can move the
    # sample out of the optimiser's feasible box, so reusing `best_f` verbatim
    # would describe a vector that is not the one written to disk.
    score = score_metrics(metrics) if metrics else float(evaluate_fn(vector))
    return {
        "vector": vector,
        "score": score,
        "metrics": metrics,
        "history": history,
        "train_seeds": seeds,
        "layout": layout,
        "ghost_type": ghost_type,
    }


def _negate_history(history) -> list[tuple[int, float]]:
    """Flips optimiser-side (minimised) values back into maximised `J`."""
    return [(int(n), -float(f)) for n, f in history]


def _jsonable(value):
    """Converts numpy scalars/arrays inside metadata to plain JSON types."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def write_result(result: dict, out_path=None, *, checkpoint_dir=None) -> Path:
    """Persists the tuned vector (and a sidecar run record) via the shared loader."""
    meta = _jsonable(
        {
            "train_seeds": [min(result["train_seeds"]), max(result["train_seeds"])],
            "train_seed_count": len(result["train_seeds"]),
            "objective": (
                f"winrate - {ALPHA_LATENCY}*(dt_mean_ms/{TIME_BUDGET_MS})"
                f" - {BETA_REVISIT}*revisit_ratio"
            ),
            "metrics": result.get("metrics", {}),
            "layout": result.get("layout"),
            "ghost_type": result.get("ghost_type"),
            "score": result.get("score"),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "note": "P8 CMA-ES tuned weights. Tuned on train seeds only; see train_seeds.",
        }
    )
    path = write_tuned_weights(result["vector"], path=out_path, **meta)
    if checkpoint_dir is not None:
        cdir = Path(checkpoint_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        (cdir / f"tune_cmaes_{stamp}.json").write_text(
            json.dumps(
                {
                    "record": record_from_weights(result["vector"], **meta),
                    "history": _jsonable(result.get("history", [])),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tune_cmaes",
        description="P8: CMA-ES tuning of the unified evaluator weights (train seeds only).",
    )
    p.add_argument("--train-seeds", default="0:199", help="seed spec, e.g. 0:199 (default)")
    p.add_argument("--layout", default="smallClassic")
    p.add_argument("--ghosts", default="random", choices=["random", "directional"])
    p.add_argument("--max-evals", type=int, default=200)
    p.add_argument("--sigma0", type=float, default=0.3)
    p.add_argument("--popsize", type=int, default=None)
    p.add_argument("--seed", type=int, default=0, help="CMA-ES RNG seed (not an episode seed)")
    p.add_argument("--budget-mode", default="time", choices=["time", "nodes"])
    p.add_argument("--out", default=None, help="output JSON (default config/tuned_weights.json)")
    p.add_argument("--checkpoint-dir", default="results/logs")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = tune(
            train_seeds=args.train_seeds,
            layout=args.layout,
            ghost_type=args.ghosts,
            max_evals=args.max_evals,
            sigma0=args.sigma0,
            popsize=args.popsize,
            seed=args.seed,
            budget_mode=args.budget_mode,
            verbose=not args.quiet,
            checkpoint_dir=args.checkpoint_dir,
        )
    except SeedLeakageError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    path = write_result(result, args.out, checkpoint_dir=args.checkpoint_dir)
    print(f"\nWrote {path}")
    print(f"best J = {result['score']:+.4f}  metrics = {result['metrics']}")
    print("weights = " + ", ".join(
        f"{n}={v:.4g}" for n, v in zip(TUNED_WEIGHT_NAMES, result["vector"])
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
