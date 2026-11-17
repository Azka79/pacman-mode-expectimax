"""Phase P9 run plan: the complete final-benchmark matrix, validated before it runs.

P9 needs one thing the earlier phases never had in one place: an explicit,
machine-checked list of every arm that goes into the paper tables.  Getting that
wrong is expensive (a 500-episode arm on a Pi 5 is hours) and, worse, invisible
afterwards, because a silently-unablated arm still produces a plausible-looking
CSV.

This module is a *planner*, not a second runner.  It builds the matrix, validates
it against the real agent catalog (`experiments.runner.get_agent_catalog`) and the
ablation support matrix (`experiments.runner.validate_ablation_support`), enforces
the held-out seed floor (`base_seed >= 1000`) and prints the exact commands to
execute.  Running those commands is `experiments.runner`'s job, so there is only
one benchmark path.

Usage:
    python -m experiments.p9_plan                        # print the plan
    python -m experiments.p9_plan --check                # validate + instantiate
    python -m experiments.p9_plan --episodes 500 --check
    python -m experiments.p9_plan --only main ablations  # subset

Exit code is non-zero when any arm fails validation, so it can gate a CI step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python experiments/p9_plan.py`
    sys.path.insert(0, str(ROOT))

from experiments.runner import (  # noqa: E402
    ABLATION_SUPPORT,
    get_agent_catalog,
    validate_ablation_support,
    validate_budget_mode,
)

#: Held-out evaluation seeds start here; the tuner refuses to train above 199.
TEST_SEED_FLOOR = 1000
TRAIN_SEED_MAX = 199

LAYOUTS = ["smallClassic", "mediumClassic", "originalClassic"]

#: Main comparison table: the expectimax line-up used in the paper.
MAIN_AGENTS = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]

#: Optional classical baselines (B1 random .. B4 behaviour tree).
BASELINE_AGENTS = ["B1", "B2", "B3", "B4"]

#: Ablation arms required by P9.  `(agent, flag)` pairs.
ABLATIONS = [
    ("E6", "no_horizon"),
    ("E6", "no_inference"),
    ("E7", "no_horizon"),
    ("E7", "no_inference"),
    ("E7", "no_tt"),
    ("E7", "no_pondering"),
    ("E6", "no_tuning"),
    ("E7", "no_tuning"),
]

#: Generalisation arms: the same architectures against a deterministic ghost.
DIRECTIONAL_AGENTS = ["E4", "E6", "E7"]

GROUPS = ("main", "ablations", "directional")


class HeldOutSeedError(ValueError):
    """Raised when a P9 plan would evaluate on training seeds."""


def validate_heldout_seeds(base_seed: int, episodes: int) -> None:
    """Refuses a benchmark that would run on the P8 training seeds.

    P8 tuned on seeds 0..199.  Any overlap makes the final numbers in-sample, and
    the mistake is silent: the run still finishes and still writes CSVs.
    """
    if episodes <= 0:
        raise ValueError(f"episodes must be positive, got {episodes}")
    if base_seed < TEST_SEED_FLOOR:
        raise HeldOutSeedError(
            f"base_seed {base_seed} is below the held-out floor {TEST_SEED_FLOOR}; "
            f"seeds 0..{TRAIN_SEED_MAX} are the P8 training split"
        )
    if base_seed <= TRAIN_SEED_MAX:
        raise HeldOutSeedError(f"base_seed {base_seed} overlaps training seeds")
    if base_seed + episodes - 1 < TEST_SEED_FLOOR:  # pragma: no cover - defensive
        raise HeldOutSeedError("episode window ends below the held-out floor")


def _runs_for(group: str, agents: list[str], base_seed: int, episodes: int, ghost: str):
    """Yields run specs: dicts with agents/ablate/layouts/ghost/base_seed/episodes."""
    if group == "main":
        yield {
            "name": "main",
            "agents": agents,
            "ablate": [],
            "layouts": LAYOUTS,
            "ghost": "random",
            "base_seed": base_seed,
            "episodes": episodes,
        }
    elif group == "ablations":
        for agent, flag in ABLATIONS:
            yield {
                "name": f"ablation:{flag}",
                "agents": [agent],
                "ablate": [flag],
                "layouts": LAYOUTS,
                "ghost": "random",
                "base_seed": base_seed,
                "episodes": episodes,
            }
    elif group == "directional":
        yield {
            "name": "directional",
            "agents": DIRECTIONAL_AGENTS,
            "ablate": [],
            "layouts": LAYOUTS,
            "ghost": "directional",
            "base_seed": base_seed,
            "episodes": episodes,
        }
    else:  # pragma: no cover - argparse restricts this
        raise ValueError(f"unknown group {group!r}")


def build_plan(
    *,
    groups=GROUPS,
    agents=None,
    base_seed: int = TEST_SEED_FLOOR,
    episodes: int = 500,
    include_baselines: bool = True,
) -> list[dict]:
    """Returns the validated run specs for the requested P9 groups."""
    validate_heldout_seeds(base_seed, episodes)
    agents = list(agents) if agents else list(MAIN_AGENTS)
    if include_baselines:
        agents = list(BASELINE_AGENTS) + agents

    plan = []
    for group in groups:
        plan.extend(_runs_for(group, agents, base_seed, episodes, "random"))
    return plan


def command_for(run: dict) -> str:
    """Renders a run spec as the exact `experiments.runner` command to execute."""
    parts = [
        "python -m experiments.runner",
        "--agents", *run["agents"],
        "--layouts", *run["layouts"],
        "--episodes", str(run["episodes"]),
        "--base-seed", str(run["base_seed"]),
        "--ghost", run["ghost"],
        "--tick-ms", "0",
    ]
    if run["ablate"]:
        parts += ["--ablate", *run["ablate"]]
    return " ".join(parts)


def validate_plan(plan: list[dict], *, instantiate: bool = True) -> list[str]:
    """Checks every arm against the real catalog; returns a list of problems."""
    problems: list[str] = []
    for run in plan:
        label = f"{run['name']} ({','.join(run['agents'])}/{run['ghost']})"
        try:
            validate_budget_mode(run["agents"], "time")
            validate_ablation_support(run["agents"], run["ablate"])
        except ValueError as exc:
            problems.append(f"{label}: {exc}")
            continue
        try:
            catalog = get_agent_catalog(ablate=tuple(run["ablate"]), budget_mode="time")
        except Exception as exc:  # pragma: no cover - import/env failure
            problems.append(f"{label}: catalog build failed: {exc}")
            continue
        for code in run["agents"]:
            if code not in catalog:
                problems.append(f"{label}: agent code {code!r} missing from catalog")
                continue
            if not instantiate:
                continue
            try:
                # Constructing never starts workers (that happens in
                # registerInitialState), so this is a cheap smoke of every factory.
                catalog[code]["factory"]()
            except Exception as exc:
                problems.append(f"{label}: factory {code} raised {type(exc).__name__}: {exc}")
    return problems


def episode_count(plan: list[dict]) -> int:
    return sum(len(r["layouts"]) * len(r["agents"]) * r["episodes"] for r in plan)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P9 final-benchmark plan (held-out seeds only).")
    ap.add_argument("--episodes", type=int, default=500, help="episodes per (agent, layout) arm")
    ap.add_argument("--base-seed", type=int, default=TEST_SEED_FLOOR)
    ap.add_argument("--only", nargs="+", choices=GROUPS, default=list(GROUPS))
    ap.add_argument("--agents", nargs="+", default=None, help="override main agent codes")
    ap.add_argument("--no-baselines", action="store_true", help="drop B1-B4 from the main group")
    ap.add_argument("--check", action="store_true", help="validate + instantiate every factory")
    ap.add_argument("--quiet", action="store_true", help="print only commands")
    args = ap.parse_args(argv)

    try:
        plan = build_plan(
            groups=args.only,
            agents=args.agents,
            base_seed=args.base_seed,
            episodes=args.episodes,
            include_baselines=not args.no_baselines,
        )
    except HeldOutSeedError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    problems = validate_plan(plan, instantiate=args.check)

    if not args.quiet:
        print("=" * 96)
        print("P9 FINAL BENCHMARK PLAN - held-out seeds only (floor 1000)")
        print("=" * 96)
        print(f"episodes/arm: {args.episodes}   base seed: {args.base_seed} "
              f"(window {args.base_seed}..{args.base_seed + args.episodes - 1})")
        print(f"arms: {len(plan)} run commands   episodes total: {episode_count(plan):,}")
        print()

    for run in plan:
        if not args.quiet:
            print(f"# {run['name']}")
        print(command_for(run))

    if not args.quiet:
        print()
        print("=" * 96)
        if problems:
            print(f"VALIDATION FAILED ({len(problems)} problem(s)):")
            for p in problems:
                print(f"  - {p}")
        else:
            print("VALIDATION PASSED: every arm resolves in the catalog"
                  + (" and instantiates." if args.check else "."))
        print("Tables: python -m experiments.stat_analysis [--ghost directional]")
        print("=" * 96)

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
