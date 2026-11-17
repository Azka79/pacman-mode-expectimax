"""P8 tuned weight loading for the single unified evaluator E(s; w).

The CMA-ES tuner (`experiments/tune_cmaes.py`) writes a JSON record into
`config/tuned_weights.json`.  This module is the *only* place that turns that
record into the arrays consumed by `UnifiedEvaluator` and `ModeFSMv2`, so E6/E7
share one loading path (AGENTS.md rule: a single evaluator for Core 0 and workers,
and the FSM may only modulate `w_t` smoothly — never add per-action bonuses).

Record schema (all keys required unless noted):

    {
      "version": 1,
      "phase": "p8",
      "objective": "winrate - alpha*(latency/budget) - beta*revisit_ratio",
      "train_seeds": [0, 199],
      "timestamp": "...",
      "weights": {"w_f": .., "w_n": .., "w_c": .., "w_cap": .., "ghost_k": ..,
                  "ghost_tau": .., "w_s": .., "w_t": .., "w_v": .., "cap_radius": ..},
      "vector": [10 floats]        # optional; takes precedence over "weights"
    }

Either the named `weights` mapping or the flat `vector` may be used, but at
least one must be present.  Values are validated (length, finiteness, sign,
`ghost_tau > 0`) so a corrupt record fails loudly instead of silently
degrading the agent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluator.unified_eval import (
    DEFAULT_WEIGHTS,
    W_CAP_COUNT,
    W_CAP_DIST,
    W_CAP_RADIUS,
    W_FOOD_COUNT,
    W_FOOD_DIST,
    W_GHOST_K,
    W_GHOST_TAU,
    W_SCARED,
    W_TRAP,
    W_VORONOI,
    make_default_weights,
)

#: Index -> JSON key, in exactly the order of the 10-element weight vector.
TUNED_WEIGHT_NAMES: tuple[str, ...] = (
    "w_f",        # W_FOOD_DIST
    "w_n",        # W_FOOD_COUNT
    "w_c",        # W_CAP_DIST
    "w_cap",      # W_CAP_COUNT
    "ghost_k",    # W_GHOST_K
    "ghost_tau",  # W_GHOST_TAU
    "w_s",        # W_SCARED
    "w_t",        # W_TRAP
    "w_v",        # W_VORONOI
    "cap_radius", # W_CAP_RADIUS
)

#: Components that may legitimately be 0.0 (all others must be >= 0).
ZERO_ALLOWED = frozenset({W_VORONOI})


def default_weights_path() -> Path:
    """Returns `<repo root>/config/tuned_weights.json`."""
    return Path(__file__).resolve().parent.parent / "config" / "tuned_weights.json"


def validate_weights(vector, *, source: str = "weights") -> np.ndarray:
    """Validates a candidate weight vector and returns it as float64.

    Raises ValueError on a wrong length, non-finite entries, negative components
    (except `w_v`), or a non-positive ghost decay constant / capsule radius.
    """
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size != len(TUNED_WEIGHT_NAMES):
        raise ValueError(
            f"{source}: expected {len(TUNED_WEIGHT_NAMES)} weights, got {arr.size}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{source}: weights must be finite, got {arr.tolist()}")
    for idx, name in enumerate(TUNED_WEIGHT_NAMES):
        if idx in ZERO_ALLOWED:
            continue
        if arr[idx] < 0.0:
            raise ValueError(f"{source}: '{name}' must be >= 0, got {arr[idx]}")
    if arr[W_GHOST_TAU] <= 0.0:
        raise ValueError(f"{source}: 'ghost_tau' must be > 0, got {arr[W_GHOST_TAU]}")
    if arr[W_CAP_RADIUS] <= 0.0:
        raise ValueError(f"{source}: 'cap_radius' must be > 0, got {arr[W_CAP_RADIUS]}")
    return arr


def weights_from_record(record: dict, *, source: str = "tuned_weights") -> np.ndarray:
    """Extracts and validates the 10-element weight vector from a JSON record."""
    if not isinstance(record, dict):
        raise ValueError(f"{source}: record must be a JSON object, got {type(record).__name__}")
    if "vector" in record and record["vector"] is not None:
        return validate_weights(record["vector"], source=f"{source}:vector")
    if "weights" in record and record["weights"] is not None:
        named = record["weights"]
        if not isinstance(named, dict):
            raise ValueError(f"{source}: 'weights' must be an object")
        missing = [n for n in TUNED_WEIGHT_NAMES if n not in named]
        if missing:
            raise ValueError(f"{source}: missing weight keys {missing}")
        return validate_weights(
            [named[n] for n in TUNED_WEIGHT_NAMES], source=f"{source}:weights"
        )
    raise ValueError(f"{source}: record needs 'vector' or 'weights'")


def record_from_weights(vector, **metadata) -> dict:
    """Builds a JSON-serialisable record for `vector` (used by the tuner)."""
    arr = validate_weights(vector)
    record = {
        "version": 1,
        "phase": "p8",
        "weights": {name: float(arr[i]) for i, name in enumerate(TUNED_WEIGHT_NAMES)},
        "vector": [float(v) for v in arr],
    }
    record.update(metadata)
    return record


def write_tuned_weights(vector, path=None, **metadata) -> Path:
    """Writes a validated record to disk (default: `config/tuned_weights.json`)."""
    target = Path(path) if path is not None else default_weights_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    record = record_from_weights(vector, **metadata)
    target.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return target


def load_tuned_weights(path=None, *, required: bool = False) -> np.ndarray | None:
    """Loads the tuned weight vector, or None when the file is absent.

    `required=True` turns a missing file into a FileNotFoundError.
    """
    target = Path(path) if path is not None else default_weights_path()
    if not target.exists():
        if required:
            raise FileNotFoundError(f"tuned weights not found: {target}")
        return None
    try:
        record = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise ValueError(f"invalid JSON in {target}: {exc}") from exc
    return weights_from_record(record, source=str(target))


def derive_mode_targets(base_vector) -> dict[int, np.ndarray]:
    """Scales the 4 FSM mode targets by the tuned-to-default component ratio.

    The FSM keeps its tactical shape (which weight matters in which mode) and only
    gets re-scaled by the tuned base vector, so `no_tuning` restores the original
    `MODE_TARGET_WEIGHTS` exactly.  Components whose default is 0.0 (`w_v`) cannot
    be ratio-scaled; they receive the tuned additive offset instead.
    """
    from fsm.mode_fsm_v2 import MODE_TARGET_WEIGHTS  # local import: avoid a cycle

    base = validate_weights(base_vector, source="derive_mode_targets")
    ratio = np.ones(len(TUNED_WEIGHT_NAMES), dtype=np.float64)
    nonzero = DEFAULT_WEIGHTS != 0.0
    ratio[nonzero] = base[nonzero] / DEFAULT_WEIGHTS[nonzero]
    zero_idx = np.flatnonzero(~nonzero)
    offset = base - DEFAULT_WEIGHTS

    targets: dict[int, np.ndarray] = {}
    for mode, target in MODE_TARGET_WEIGHTS.items():
        scaled = target.astype(np.float64) * ratio
        for i in zero_idx:
            scaled[i] = target[i] + offset[i]
        targets[int(mode)] = validate_weights(scaled, source=f"mode_{int(mode)}")
    return targets


def resolve_tuned_targets(weights_path=None, base_weights=None):
    """Resolves the tuned base vector and per-mode FSM targets for an agent.

    Precedence: explicit in-memory `base_weights` > `weights_path` > the default
    `config/tuned_weights.json`.  Returns `(None, None)` when nothing is available,
    which callers treat as "play the frozen defaults".
    """
    if base_weights is not None:
        base = validate_weights(base_weights, source="base_weights")
        return base, derive_mode_targets(base)
    base = load_tuned_weights(weights_path)
    if base is None:
        return None, None
    return base, derive_mode_targets(base)


__all__ = [
    "TUNED_WEIGHT_NAMES",
    "default_weights_path",
    "derive_mode_targets",
    "load_tuned_weights",
    "record_from_weights",
    "resolve_tuned_targets",
    "validate_weights",
    "weights_from_record",
    "write_tuned_weights",
    "make_default_weights",
]
