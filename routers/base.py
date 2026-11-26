"""
Kontrak bersama untuk semua tactical router (TB-FSM, TB-LAYA, TB-JEV, TB-GD1).
Seluruh vektor bobot mengikuti urutan 10 elemen di evaluator/unified_eval.py
dan nilai target yang sama dengan fsm/mode_fsm_v2.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Protocol, Tuple, runtime_checkable

import numpy as np

# Urutan mode sejajar dengan TacticalMode di fsm/mode_fsm_v2.py:
# 0=EAT_PELLETS, 1=FLEE_GHOST, 2=RAID_POWER, 3=CHASE_GHOST
MODE_ORDER: Tuple[str, ...] = ("collect", "evade", "capsule", "hunt")
MODE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(MODE_ORDER)}
ID_TO_MODE: Dict[int, str] = {idx: name for idx, name in enumerate(MODE_ORDER)}

# Urutan 10 elemen evaluator/unified_eval.py:
# [W_FOOD_DIST, W_FOOD_COUNT, W_CAP_DIST, W_CAP_COUNT,
#  W_GHOST_K, W_GHOST_TAU, W_SCARED, W_TRAP, W_VORONOI, W_CAP_RADIUS]
DEFAULT_MODE_WEIGHTS: Dict[str, np.ndarray] = {
    "collect": np.array(
        [1.8, 4.5, 2.0, 20.0, 1297.0, 0.85, 90.0, 160.0, 0.0, 8.0],
        dtype=np.float64,
    ),
    "evade": np.array(
        [0.6, 2.0, 4.5, 25.0, 1800.0, 1.15, 50.0, 260.0, 0.6, 10.0],
        dtype=np.float64,
    ),
    "capsule": np.array(
        [0.8, 3.0, 9.0, 45.0, 1400.0, 0.90, 110.0, 180.0, 0.0, 12.0],
        dtype=np.float64,
    ),
    "hunt": np.array(
        [1.2, 3.5, 1.0, 15.0, 1297.0, 0.80, 220.0, 140.0, 0.0, 6.0],
        dtype=np.float64,
    ),
}

TACTICAL_CHOICES: Dict[str, str] = {
    "collect": "Area is safe; prioritize eating food pellets efficiently",
    "evade": "Active ghost is close and threatening; prioritize survival and distance",
    "capsule": "Active ghost is close and a power capsule is nearby to turn ghosts scared",
    "hunt": "Ghosts are scared and edible with timer left; chase scared ghosts for bonus points",
}

TACTICAL_QUESTIONS: Dict[str, dict] = {
    "tactical_mode": {
        "type": "choice",
        "instructions": "Which tactical strategy should Pac-Man prioritize right now?",
        "criteria": TACTICAL_CHOICES,
    }
}


@dataclass(frozen=True, slots=True)
class RouterContext:
    """Snapshot kondisi game per tick (immutable agar aman dikirim ke background thread)."""

    tick: int
    score: float
    food_remaining: int
    nearest_food_dist: float
    capsules_remaining: int
    nearest_capsule_dist: float
    min_active_ghost_dist: float
    min_scared_ghost_dist: float
    max_scared_timer: int
    active_ghost_dists: Tuple[float, ...] = ()
    active_ghost_p_dir: Tuple[float, ...] = ()
    scared_ghost_dists: Tuple[float, ...] = ()
    revisit_ratio: float = 0.0
    in_deadend: bool = False


@dataclass(frozen=True, slots=True)
class RouterOutput:
    """Output standar per tick yang langsung dipakai oleh evaluator/unified_eval.py."""

    weights: np.ndarray  # shape (10,), float64 contiguous
    mode_name: str
    mode_id: int
    probabilities: Dict[str, float] = field(default_factory=dict)
    emergency_triggered: bool = False


def compute_target_weights(
    choice: str,
    probabilities: Mapping[str, float] | None = None,
    mode_weights: Mapping[str, np.ndarray] = DEFAULT_MODE_WEIGHTS,
    use_probabilities: bool = False,
) -> np.ndarray:
    """
    Mengubah hasil keputusan router menjadi vektor 10 bobot target.
    - use_probabilities=False: memakai bobot milik 1 mode pemenang (choice).
    - use_probabilities=True : mencampur bobot berdasarkan probabilitas tiap mode.
    """
    if use_probabilities and probabilities:
        total_p = 0.0
        blended = np.zeros(10, dtype=np.float64)
        for name in MODE_ORDER:
            p = float(probabilities.get(name, 0.0))
            if p > 0.0:
                blended += p * mode_weights[name]
                total_p += p
        if total_p > 1e-9:
            return np.ascontiguousarray(blended / total_p, dtype=np.float64)

    safe_choice = choice if choice in mode_weights else "collect"
    return np.ascontiguousarray(mode_weights[safe_choice].copy(), dtype=np.float64)


def format_state_text(ctx: RouterContext) -> str:
    """
    Mengubah RouterContext numerik menjadi deskripsi singkat dan faktual
    (menghindari kata negasi agar model lokal seperti laya tidak salah menafsirkan).
    """
    parts = []

    n_active = len(ctx.active_ghost_dists)
    if n_active > 0:
        ghost_desc = []
        # Urutkan dari ghost aktif terdekat
        paired = sorted(
            zip(ctx.active_ghost_dists, ctx.active_ghost_p_dir or (0.5,) * n_active),
            key=lambda x: x[0],
        )
        for idx, (dist, p_dir) in enumerate(paired[:2], start=1):
            if p_dir >= 0.65:
                gtype = f"DirectionalGhost prob {p_dir:.2f}"
            elif p_dir <= 0.35:
                gtype = f"RandomGhost prob {1.0 - p_dir:.2f}"
            else:
                gtype = f"uncertain type p_dir {p_dir:.2f}"
            ghost_desc.append(f"active ghost {idx} at distance {dist:.1f} ({gtype})")
        parts.append("Active threats: " + "; ".join(ghost_desc) + ".")
    else:
        parts.append("Active threats: 0. All ghosts are vulnerable and edible.")

    n_scared = len(ctx.scared_ghost_dists)
    if n_scared > 0 and ctx.max_scared_timer > 0:
        parts.append(
            f"Scared edible ghosts: {n_scared}, nearest at distance "
            f"{ctx.min_scared_ghost_dist:.1f} with {ctx.max_scared_timer} ticks left."
        )
    else:
        parts.append("Scared ghosts: 0.")

    if ctx.capsules_remaining > 0 and np.isfinite(ctx.nearest_capsule_dist):
        parts.append(
            f"Power capsules remaining: {ctx.capsules_remaining}, "
            f"nearest at distance {ctx.nearest_capsule_dist:.1f}."
        )
    else:
        parts.append("Power capsules remaining: 0.")

    parts.append(
        f"Food pellets remaining: {ctx.food_remaining}, "
        f"nearest at distance {ctx.nearest_food_dist:.1f}."
    )
    parts.append(f"Revisit ratio: {ctx.revisit_ratio:.2f}.")
    if ctx.in_deadend:
        parts.append("Pac-Man is currently inside a dead-end corridor.")

    return " ".join(parts)


@runtime_checkable
class BaseTacticalRouter(Protocol):
    name: str

    def reset(self) -> None:
        """Dipanggil 1x di awal setiap episode."""
        ...

    def update(self, ctx: RouterContext) -> RouterOutput:
        """Dipanggil setiap tick (25 Hz). Harus non-blocking (< 1 ms)."""
        ...

    def get_episode_stats(self) -> dict:
        """Ringkasan statistik pemanggilan router pada episode terakhir."""
        ...

    def close(self) -> None:
        """Membersihkan resource/thread saat program selesai."""
        ...

@dataclass(frozen=True, slots=True)
class RouterContext:
    """Snapshot kondisi game per tick (immutable agar aman dikirim ke background thread)."""

    tick: int
    score: float
    food_remaining: int
    nearest_food_dist: float
    capsules_remaining: int
    nearest_capsule_dist: float
    min_active_ghost_dist: float
    min_scared_ghost_dist: float
    max_scared_timer: int
    active_ghost_dists: Tuple[float, ...] = ()
    active_ghost_p_dir: Tuple[float, ...] = ()
    scared_ghost_dists: Tuple[float, ...] = ()
    revisit_ratio: float = 0.0
    in_deadend: bool = False
    raw_state: object = None  # Opsional: menyimpan FlatState untuk router lokal seperti TB-FSM