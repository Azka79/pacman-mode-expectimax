"""Unified Weighted Leaf Evaluator with Smooth Ghost Potential Field (Phase P2).

Implements Section 7.P2 of IMPROVEMENT_PLAN.md:
E(s; w) = score + Phi(s; w), where:
  Phi(s; w) = - w_f   * D_food[pac]
              - w_n   * num_food
              - w_c   * D_capsule[pac]   (active when capsule exists & active ghost within radius)
              - w_cap * num_capsules
              - K     * sum_{active g} exp(-d_g / tau)
              + w_s   * sum_{scared g} [d_g < timer_eff] / (d_g + 1)
              - w_t   * trap_penalty(pac, active ghosts)
              + w_v   * |Voronoi_pac|    (optional, ablatable when w_v > 0)
"""

import math
import numpy as np
from engine.layout_compiler import CompiledLayout, get_compiled_layout
from engine.forward_model import FlatState, encode_berkeley_state
from evaluator.food_field import FoodField, query_nearest_food_dist_njit

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator

# Weight vector indices (length = 10)
W_FOOD_DIST = 0     # w_f: distance to nearest food (default 1.5)
W_FOOD_COUNT = 1    # w_n: remaining food count (default 4.0)
W_CAP_DIST = 2      # w_c: distance to nearest capsule (default 2.0)
W_CAP_COUNT = 3     # w_cap: remaining capsule count (default 20.0)
W_GHOST_K = 4       # K: active ghost exponential amplitude (default 1297.0 -> ~400 at d=1)
W_GHOST_TAU = 5     # tau: active ghost decay constant (default 0.85)
W_SCARED = 6        # w_s: scared ghost attraction weight (default 90.0)
W_TRAP = 7          # w_t: dead-end pocket trap penalty (default 160.0)
W_VORONOI = 8       # w_v: Voronoi safe territory bonus (default 0.0, ablatable)
W_CAP_RADIUS = 9    # threat radius to activate capsule distance pull (default 8.0)


def make_default_weights(
    w_f: float = 1.5,
    w_n: float = 4.0,
    w_c: float = 2.0,
    w_cap: float = 20.0,
    ghost_k: float = 1297.0,
    ghost_tau: float = 0.85,
    w_s: float = 90.0,
    w_t: float = 160.0,
    w_v: float = 0.0,
    cap_radius: float = 8.0,
) -> np.ndarray:
    """Returns a 1D float64 weight vector for UnifiedEvaluator / Numba search."""
    return np.array(
        [w_f, w_n, w_c, w_cap, ghost_k, ghost_tau, w_s, w_t, w_v, cap_radius],
        dtype=np.float64,
    )


DEFAULT_WEIGHTS = make_default_weights()


@njit(cache=True)
def evaluate_phi_njit(
    pac_cell: int,
    num_food: int,
    win: int,
    lose: int,
    food_mask: np.ndarray,
    num_capsules_total: int,
    capsules_cell: np.ndarray,
    capsules_active: np.ndarray,
    num_ghosts: int,
    ghost_x2: np.ndarray,
    ghost_y2: np.ndarray,
    ghost_scared: np.ndarray,
    nearest_foods: np.ndarray,
    nearest_dists: np.ndarray,
    cell_to_idx: np.ndarray,
    idx_to_coord: np.ndarray,
    dist_cell: np.ndarray,
    pocket_entrance_cell: np.ndarray,
    pocket_depth: np.ndarray,
    pocket_max_len: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Computes path-independent potential Phi(s; w) in O(1) time (excludes cumulative score)."""
    if win == 1 or num_food == 0:
        return 500.0
    if lose == 1:
        return -500.0

    w_f = weights[W_FOOD_DIST]
    w_n = weights[W_FOOD_COUNT]
    w_c = weights[W_CAP_DIST]
    w_cap = weights[W_CAP_COUNT]
    ghost_k = weights[W_GHOST_K]
    ghost_tau = max(0.1, weights[W_GHOST_TAU])
    w_s = weights[W_SCARED]
    w_t = weights[W_TRAP]
    w_v = weights[W_VORONOI]
    cap_radius = weights[W_CAP_RADIUS]

    phi = 0.0

    # 1. O(1) Food distance & remaining food count
    if num_food > 0:
        d_food = query_nearest_food_dist_njit(
            pac_cell, food_mask, nearest_foods, nearest_dists, dist_cell
        )
        phi -= w_f * float(d_food)
        phi -= w_n * float(num_food)

    # 2. Smooth Ghost Potential Field & Scared Ghost Attraction
    px2 = int(idx_to_coord[pac_cell, 0]) << 1
    py2 = int(idx_to_coord[pac_cell, 1]) << 1
    dist_row = dist_cell[pac_cell]

    min_active_dist = 999.0
    ghost_cells = np.empty(num_ghosts, dtype=np.int16)

    for g_i in range(num_ghosts):
        gx2 = int(ghost_x2[g_i])
        gy2 = int(ghost_y2[g_i])
        gc = int(cell_to_idx[gx2 >> 1, gy2 >> 1])
        if gc < 0:
            gc = int(cell_to_idx[(gx2 + 1) >> 1, (gy2 + 1) >> 1])
        ghost_cells[g_i] = gc

        grid_d = float(dist_row[gc]) if gc >= 0 else 99.0
        # Use exact fractional Manhattan distance when very close (grid_d <= 2)
        frac_d = (abs(px2 - gx2) + abs(py2 - gy2)) * 0.5
        d_g = frac_d if grid_d <= 2.0 else grid_d

        timer = int(ghost_scared[g_i])
        if timer > 0:
            # Effective reachability: scared ghost moves at 0.5x speed, so closing speed is 0.5..1.5
            if d_g < float(timer):
                phi += w_s / (d_g + 1.0)
        else:
            if d_g < min_active_dist:
                min_active_dist = d_g
            phi -= ghost_k * math.exp(-d_g / ghost_tau)

    # 3. Capsule attraction & remaining capsule penalty
    active_cap_count = 0
    min_cap_dist = 999
    for c_i in range(num_capsules_total):
        if capsules_active[c_i] == 1:
            active_cap_count += 1
            c_cell = int(capsules_cell[c_i])
            cd = int(dist_row[c_cell])
            if cd < min_cap_dist:
                min_cap_dist = cd

    if active_cap_count > 0:
        phi -= w_cap * float(active_cap_count)
        # Pull toward capsule when an active ghost is within threat radius (or always with base weight)
        if min_active_dist <= cap_radius:
            urgency = 1.0 + (cap_radius - min_active_dist) * 0.5
            phi -= (w_c * urgency) * float(min_cap_dist)
        else:
            phi -= (0.5 * w_c) * float(min_cap_dist)

    # 4. Dead-end Pocket Trap Penalty (from 2-core peeling tables)
    if w_t > 0.0:
        entrance = int(pocket_entrance_cell[pac_cell])
        if entrance >= 0:
            p_depth = int(pocket_depth[pac_cell])
            p_max_l = int(pocket_max_len[pac_cell])
            # Escape margin needed to enter/remain in pocket safely
            safe_margin = 2 * p_max_l + 1
            for g_i in range(num_ghosts):
                if ghost_scared[g_i] <= p_depth + 2:
                    gc = int(ghost_cells[g_i])
                    if gc >= 0:
                        d_g_throat = int(dist_cell[gc, entrance])
                        if d_g_throat <= safe_margin:
                            # Ghost can seal the pocket throat before Pac-Man exits!
                            deficit = float(safe_margin - d_g_throat + p_depth)
                            phi -= w_t * (deficit / float(safe_margin))

    # 5. Optional Voronoi Territory Bonus (active only when w_v > 0)
    if w_v > 0.0 and min_active_dist < 99.0:
        num_cells = dist_cell.shape[0]
        voronoi_count = 0
        for c in range(num_cells):
            dp = int(dist_row[c])
            safe_cell = True
            for g_i in range(num_ghosts):
                if ghost_scared[g_i] == 0:
                    gc = int(ghost_cells[g_i])
                    if gc >= 0 and int(dist_cell[gc, c]) <= dp:
                        safe_cell = False
                        break
            if safe_cell:
                voronoi_count += 1
        phi += w_v * float(voronoi_count)

    return phi


@njit(cache=True)
def evaluate_state_njit(
    score: int,
    pac_cell: int,
    num_food: int,
    win: int,
    lose: int,
    food_mask: np.ndarray,
    num_capsules_total: int,
    capsules_cell: np.ndarray,
    capsules_active: np.ndarray,
    num_ghosts: int,
    ghost_x2: np.ndarray,
    ghost_y2: np.ndarray,
    ghost_scared: np.ndarray,
    nearest_foods: np.ndarray,
    nearest_dists: np.ndarray,
    cell_to_idx: np.ndarray,
    idx_to_coord: np.ndarray,
    dist_cell: np.ndarray,
    pocket_entrance_cell: np.ndarray,
    pocket_depth: np.ndarray,
    pocket_max_len: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Computes full state evaluation E(s; w) = score + Phi(s; w)."""
    return float(score) + evaluate_phi_njit(
        pac_cell,
        num_food,
        win,
        lose,
        food_mask,
        num_capsules_total,
        capsules_cell,
        capsules_active,
        num_ghosts,
        ghost_x2,
        ghost_y2,
        ghost_scared,
        nearest_foods,
        nearest_dists,
        cell_to_idx,
        idx_to_coord,
        dist_cell,
        pocket_entrance_cell,
        pocket_depth,
        pocket_max_len,
        weights,
    )


class UnifiedEvaluator:
    """Single unified evaluator shared by Core-0 reflex and tree-search workers."""

    __slots__ = ("layout", "food_field", "weights")

    def __init__(self, weights: np.ndarray = None):
        self.layout: CompiledLayout | None = None
        self.food_field: FoodField | None = None
        self.weights = weights.copy() if weights is not None else DEFAULT_WEIGHTS.copy()

    def bind_state(self, state) -> None:
        self.layout = get_compiled_layout(state)
        self.food_field = FoodField(self.layout)
        flat = encode_berkeley_state(state, self.layout)
        self.food_field.update(flat.food)

    def update_root_food(self, flat_state: FlatState) -> None:
        if self.layout is None or self.food_field is None:
            self.layout = flat_state.layout
            self.food_field = FoodField(self.layout)
        self.food_field.update(flat_state.food)

    def evaluate_flat_phi(self, s: FlatState, weights: np.ndarray = None) -> float:
        """Returns path-independent value-to-go Phi(s; w) without cumulative score."""
        w = weights if weights is not None else self.weights
        lay = s.layout
        return float(
            evaluate_phi_njit(
                s.pac_cell,
                s.num_food,
                s.win,
                s.lose,
                s.food,
                s.num_capsules_total,
                s.capsules_cell,
                s.capsules_active,
                s.num_ghosts,
                s.ghost_x2,
                s.ghost_y2,
                s.ghost_scared,
                self.food_field.nearest_foods,
                self.food_field.nearest_dists,
                lay.cell_to_idx,
                lay.idx_to_coord,
                lay.dist_cell,
                lay.pocket_entrance_cell,
                lay.pocket_depth,
                lay.pocket_max_len,
                w,
            )
        )

    def evaluate_flat(self, s: FlatState, weights: np.ndarray = None) -> float:
        """Returns total evaluation E(s; w) = s.score + Phi(s; w)."""
        return float(s.score) + self.evaluate_flat_phi(s, weights=weights)

    def evaluate(self, berkeley_state, weights: np.ndarray = None) -> float:
        """Drop-in compatibility method for evaluating a Berkeley GameState directly."""
        if self.layout is None or self.food_field is None:
            self.bind_state(berkeley_state)
        flat = encode_berkeley_state(berkeley_state, self.layout)
        self.food_field.update(flat.food)
        return self.evaluate_flat(flat, weights=weights)