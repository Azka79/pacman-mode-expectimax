"""E6: Synchronous Topology-Bounded Expectimax Agent with Numba @njit & Value-Aware Interaction-Horizon Pruning (Phase P4).

Implements Contributions 1 & 2 (Section 4.2 & 7.P4 of IMPROVEMENT_PLAN.md):
1. Native Numba @njit recursive Expectimax operating on flat C-contiguous arrays.
2. Value-Aware Interaction-Horizon Pruning (Theorem N1 + P4 gate fix): At remaining depth
   r plies, any ghost g with maze distance d(p, g) > 2r cannot *collide* with Pac-Man within
   r plies. Theorem N1 alone therefore only guarantees collision-exactness, not value
   exactness: UnifiedEvaluator also scores ghost proximity through the smooth potential
   K * exp(-d / tau), so freezing a far ghost silently assumes it never approaches. The
   P4 gate showed this bias costs 7-8 pp of win rate on the short-horizon maps.
   A ghost is now frozen only when BOTH hold:
     (a) collision-free within the horizon:  d(p, g) > 2r, and
     (b) the residual potential drift is negligible:
         K * exp(-(d(p, g) - 2r) / tau) < horizon_epsilon,
     where (d - 2r) is the maximum distance the ghost can still close inside the horizon
     and (K, tau) are read from the active UnifiedEvaluator weight vector.
   With K = 1297, tau = 0.85 and horizon_epsilon = 1.0 this requires d >= 2r + 7, so on
   compact mazes shallow nodes are searched exactly and pruning only kicks in where it is
   provably value-neutral.
3. Strict Full-Depth Iterative Deepening (d = 1..d_max, d_max = 16) with previous-iteration
   move ordering; the static `height <= 8 -> d <= 3` cap is gone, so the real-time deadline
   (and the node budget) is the only limiter.
4. Integrated ModeFSMv2 (Schmitt-trigger hysteresis + smooth weights), UnifiedEvaluator,
   OscillationGuard, and 2-core dead-end pocket safety filter.
"""

import math
import time
import numpy as np
from engine.layout_compiler import ACTION_NAMES, get_compiled_layout
from engine.forward_model import (
    encode_berkeley_state,
    legal_pacman_actions,
    _njit_legal_pacman,
    _njit_legal_ghost,
    _njit_step_pacman,
    _njit_step_ghost,
)
from evaluator.food_field import FoodField
from evaluator.unified_eval import (
    UnifiedEvaluator,
    evaluate_state_njit,
    W_GHOST_K,
    W_GHOST_TAU,
)
from fsm.mode_fsm_v2 import ModeFSMv2
from agents.oscillation_guard import OscillationGuard
from evaluator.tuned_weights import resolve_tuned_targets
from inference.ghost_belief import (
    GHOST_PROB_ATTACK,
    GHOST_PROB_SCARED_FLEE,
    GhostBeliefTracker,
    direction_name_to_idx,
    make_action_context,
    njit_ghost_best_set,
    njit_ghost_mixture_prob,
)

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


# ---------------------------------------------------------------------------
# Value-aware Theorem N1 interaction horizon (P4 gate fix)
# ---------------------------------------------------------------------------
# Tolerance on the residual smooth-ghost potential drift accepted when freezing a
# ghost outside the collision horizon. 1.0 potential units is ~0.08% of the default
# ghost amplitude K = 1297 and far below the score quantum of a single pellet (10),
# so frozen nodes remain value-equivalent for action ranking purposes.
HORIZON_EPSILON = 1.0

# Static depth ceiling for iterative deepening. The deadline (deadline_s) and the
# node budget (max_nodes_per_move) are the real limiters; d_max only stops the loop
# from running forever on a tiny, already-solved tree.
D_MAX = 16


@njit(cache=True)
def horizon_error_bound(d_pg: float, rem_depth: int, ghost_k: float, ghost_tau: float) -> float:
    """Upper bound on the drift of the smooth ghost potential when a ghost is frozen.

    The ghost is at maze distance `d_pg` with `rem_depth` (= r) plies left. Inside the
    horizon the ghost can close at most `2r` cells (its own r moves plus Pac-Man closing
    r cells), so the worst-case leaf distance is `d_pg - 2r`. The evaluator term
    -K * exp(-d / tau) therefore changes by at most K * exp(-(d_pg - 2r) / tau).

    Single source of truth: called from the @njit search kernel *and* from the unit
    tests, so the tested predicate is exactly the one used at search time.
    """
    margin = float(d_pg) - 2.0 * float(rem_depth)
    if margin < 0.0:
        margin = 0.0
    k = ghost_k if ghost_k > 0.0 else 0.0
    tau = ghost_tau if ghost_tau > 0.1 else 0.1
    return k * math.exp(-margin / tau)


def should_freeze_ghost(
    d_pg: float,
    rem_depth: int,
    ghost_k: float,
    ghost_tau: float,
    horizon_epsilon: float = HORIZON_EPSILON,
) -> bool:
    """Value-aware N1 freeze predicate (Python mirror of the kernel branch).

    Freeze only if the ghost cannot collide within the horizon (d > 2r) AND the
    residual potential drift is below `horizon_epsilon`.
    """
    if d_pg <= 2 * rem_depth:
        return False
    return bool(horizon_error_bound(d_pg, rem_depth, ghost_k, ghost_tau) < horizon_epsilon)



# NOTE (cache=False is intentional): the on-disk Numba artifact of this *self-recursive* kernel
# is not safely reloadable (verified on Numba 0.68.1 / Python 3.14 / Windows). The first process
# compiles and caches it, but the next process that loads the .nbi/.nbc pair dies with a hard
# "Windows fatal exception: access violation" at the dispatcher call site (no Python traceback),
# reproducible with a *fresh* NUMBA_CACHE_DIR on the second run. Compiling this one function
# in-process each run avoids the corrupt reload, and the JIT cost is absorbed by the
# registerInitialState() warm-up. All non-recursive kernels keep @njit(cache=True).
@njit(cache=False)
def _njit_expectimax_node(
    turn_idx: int,
    pac_cell: int,
    pac_dir: int,
    score: int,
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
    ghost_dir: np.ndarray,
    ghost_scared: np.ndarray,
    ghost_start_x2: np.ndarray,
    ghost_start_y2: np.ndarray,
    ghost_start_dir: np.ndarray,
    rem_depth: int,
    use_horizon_pruning: int,
    max_nodes_limit: int,
    nodes_box: np.ndarray,
    nearest_foods: np.ndarray,
    nearest_dists: np.ndarray,
    cell_to_idx: np.ndarray,
    idx_to_coord: np.ndarray,
    nbr: np.ndarray,
    dist_cell: np.ndarray,
    pocket_entrance_cell: np.ndarray,
    pocket_depth: np.ndarray,
    pocket_max_len: np.ndarray,
    weights: np.ndarray,
    horizon_epsilon: float,
    ghost_p_dir: np.ndarray,
    use_mixture: int,
) -> float:
    """Unified self-recursive Numba Expectimax node.
    turn_idx < 0  : Max-node (Pac-Man turn).
    turn_idx >= 0 : Chance-node (Ghost turn_idx turn) with the value-aware Theorem N1
                    interaction horizon (d > 2r AND K*exp(-(d - 2r)/tau) < horizon_epsilon).

    P7 chance model: with `use_mixture == 1`, the chance node is not the uniform
    `1/|L|` but the Bayesian ghost-type mixture
        P(a) = p_dir * P(a | Directional) + (1 - p_dir) * 1/|L|
    where `ghost_p_dir[g_idx]` is that ghost's posterior over {Random, Directional}
    (`inference/ghost_belief.GhostBeliefTracker`). `use_mixture == 0` (or a
    zero-length `ghost_p_dir`) keeps the frozen uniform behaviour bit-for-bit.
    """
    nodes_box[0] += 1
    if nodes_box[0] >= max_nodes_limit:
        nodes_box[1] = 1  # Signal node budget / time cutoff
        return 0.0

    if win == 1 or lose == 1 or num_food <= 0 or (turn_idx < 0 and rem_depth <= 0):
        return evaluate_state_njit(
            score,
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

    if turn_idx < 0:
        legal = _njit_legal_pacman(pac_cell, nbr, False)
        if len(legal) == 0:
            return evaluate_state_njit(
                score,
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

        best_val = -1e18
        for i in range(len(legal)):
            a_idx = int(legal[i])
            f_copy = food_mask.copy()
            c_copy = capsules_active.copy()
            gx_copy = ghost_x2.copy()
            gy_copy = ghost_y2.copy()
            gd_copy = ghost_dir.copy()
            gs_copy = ghost_scared.copy()

            n_pac, n_dir, n_score, n_food, n_win, n_lose = _njit_step_pacman(
                a_idx,
                pac_cell,
                pac_dir,
                score,
                num_food,
                win,
                lose,
                f_copy,
                capsules_cell,
                c_copy,
                num_capsules_total,
                num_ghosts,
                gx_copy,
                gy_copy,
                gd_copy,
                gs_copy,
                ghost_start_x2,
                ghost_start_y2,
                ghost_start_dir,
                nbr,
                idx_to_coord,
            )

            val = _njit_expectimax_node(
                0,
                n_pac,
                n_dir,
                n_score,
                n_food,
                n_win,
                n_lose,
                f_copy,
                num_capsules_total,
                capsules_cell,
                c_copy,
                num_ghosts,
                gx_copy,
                gy_copy,
                gd_copy,
                gs_copy,
                ghost_start_x2,
                ghost_start_y2,
                ghost_start_dir,
                rem_depth,
                use_horizon_pruning,
                max_nodes_limit,
                nodes_box,
                nearest_foods,
                nearest_dists,
                cell_to_idx,
                idx_to_coord,
                nbr,
                dist_cell,
                pocket_entrance_cell,
                pocket_depth,
                pocket_max_len,
                weights,
                horizon_epsilon,
                ghost_p_dir,
                use_mixture,
            )
            if nodes_box[1] == 1:
                return 0.0
            if val > best_val:
                best_val = val

        return best_val

    g_idx = turn_idx
    if g_idx >= num_ghosts:
        return _njit_expectimax_node(
            -1,
            pac_cell,
            pac_dir,
            score,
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
            ghost_dir,
            ghost_scared,
            ghost_start_x2,
            ghost_start_y2,
            ghost_start_dir,
            rem_depth - 1,
            use_horizon_pruning,
            max_nodes_limit,
            nodes_box,
            nearest_foods,
            nearest_dists,
            cell_to_idx,
            idx_to_coord,
            nbr,
            dist_cell,
            pocket_entrance_cell,
            pocket_depth,
            pocket_max_len,
            weights,
            horizon_epsilon,
            ghost_p_dir,
            use_mixture,
        )

    gx2 = int(ghost_x2[g_idx])
    gy2 = int(ghost_y2[g_idx])

    # Value-aware Theorem N1 interaction horizon (P4 gate fix).
    # Freeze only if (a) the ghost cannot collide within the remaining horizon
    # (d > 2r) AND (b) the residual smooth-potential drift of the frozen ghost is
    # below horizon_epsilon, i.e. K * exp(-(d - 2r)/tau) < horizon_epsilon.
    if use_horizon_pruning == 1:
        gc = int(cell_to_idx[gx2 >> 1, gy2 >> 1])
        if gc < 0:
            gc = int(cell_to_idx[(gx2 + 1) >> 1, (gy2 + 1) >> 1])
        if gc >= 0:
            d_pg = int(dist_cell[pac_cell, gc])
            if d_pg > (2 * rem_depth):
                err_bound = horizon_error_bound(
                    float(d_pg),
                    rem_depth,
                    float(weights[W_GHOST_K]),
                    float(weights[W_GHOST_TAU]),
                )
                if err_bound < horizon_epsilon:
                    return _njit_expectimax_node(
                        g_idx + 1,
                        pac_cell,
                        pac_dir,
                        score,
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
                        ghost_dir,
                        ghost_scared,
                        ghost_start_x2,
                        ghost_start_y2,
                        ghost_start_dir,
                        rem_depth,
                        use_horizon_pruning,
                        max_nodes_limit,
                        nodes_box,
                        nearest_foods,
                        nearest_dists,
                        cell_to_idx,
                        idx_to_coord,
                        nbr,
                        dist_cell,
                        pocket_entrance_cell,
                        pocket_depth,
                        pocket_max_len,
                        weights,
                        horizon_epsilon,
                        ghost_p_dir,
                        use_mixture,
                    )

    g_legal = _njit_legal_ghost(gx2, gy2, int(ghost_dir[g_idx]), cell_to_idx, nbr)
    num_acts = len(g_legal)
    if num_acts == 0:
        return _njit_expectimax_node(
            g_idx + 1,
            pac_cell,
            pac_dir,
            score,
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
            ghost_dir,
            ghost_scared,
            ghost_start_x2,
            ghost_start_y2,
            ghost_start_dir,
            rem_depth,
            use_horizon_pruning,
            max_nodes_limit,
            nodes_box,
            nearest_foods,
            nearest_dists,
            cell_to_idx,
            idx_to_coord,
            nbr,
            dist_cell,
            pocket_entrance_cell,
            pocket_depth,
            pocket_max_len,
            weights,
            horizon_epsilon,
            ghost_p_dir,
            use_mixture,
        )

    # ------------------------------------------------------------------
    # P7 Bayesian ghost-type chance model (replaces the uniform 1/|L|)
    #     P(a) = p_dir * P(a | Directional) + (1 - p_dir) * 1/|L|
    # `use_mixture == 0` or a zero-length `ghost_p_dir` keeps the frozen
    # uniform behaviour bit-for-bit (pre-P7 kernel).
    # ------------------------------------------------------------------
    px2 = 0
    py2 = 0
    scared_g = 0
    best_dist = 0
    n_best = 0
    prob_best = 0.0
    p_dir_g = 0.0
    mix = 0
    if use_mixture == 1 and g_idx < len(ghost_p_dir):
        p_dir_g = float(ghost_p_dir[g_idx])
        if p_dir_g > 0.0:
            mix = 1
            px2 = int(idx_to_coord[pac_cell, 0]) << 1
            py2 = int(idx_to_coord[pac_cell, 1]) << 1
            scared_g = int(ghost_scared[g_idx])
            best_dist, n_best = njit_ghost_best_set(
                gx2, gy2, px2, py2, scared_g, g_legal
            )
            if scared_g > 0:
                prob_best = GHOST_PROB_SCARED_FLEE
            else:
                prob_best = GHOST_PROB_ATTACK

    uniform_prob = 1.0 / float(num_acts)
    exp_val = 0.0
    for i in range(num_acts):
        ga_idx = int(g_legal[i])
        if mix == 1:
            prob = njit_ghost_mixture_prob(
                gx2,
                gy2,
                px2,
                py2,
                scared_g,
                g_legal,
                i,
                best_dist,
                n_best,
                p_dir_g,
                prob_best,
            )
        else:
            prob = uniform_prob
        gx_copy = ghost_x2.copy()
        gy_copy = ghost_y2.copy()
        gd_copy = ghost_dir.copy()
        gs_copy = ghost_scared.copy()

        n_score, n_win, n_lose = _njit_step_ghost(
            g_idx,
            ga_idx,
            pac_cell,
            score,
            win,
            lose,
            gx_copy,
            gy_copy,
            gd_copy,
            gs_copy,
            ghost_start_x2,
            ghost_start_y2,
            ghost_start_dir,
            idx_to_coord,
        )

        val = _njit_expectimax_node(
            g_idx + 1,
            pac_cell,
            pac_dir,
            n_score,
            num_food,
            n_win,
            n_lose,
            food_mask,
            num_capsules_total,
            capsules_cell,
            capsules_active,
            num_ghosts,
            gx_copy,
            gy_copy,
            gd_copy,
            gs_copy,
            ghost_start_x2,
            ghost_start_y2,
            ghost_start_dir,
            rem_depth,
            use_horizon_pruning,
            max_nodes_limit,
            nodes_box,
            nearest_foods,
            nearest_dists,
            cell_to_idx,
            idx_to_coord,
            nbr,
            dist_cell,
            pocket_entrance_cell,
            pocket_depth,
            pocket_max_len,
            weights,
            horizon_epsilon,
            ghost_p_dir,
            use_mixture,
        )
        if nodes_box[1] == 1:
            return 0.0
        exp_val += prob * val

    return exp_val


def search_root_depth_njit(
    root_flat,
    ordered_actions: np.ndarray,
    depth: int,
    use_horizon_pruning: bool,
    max_nodes_budget: int,
    food_field: FoodField,
    weights: np.ndarray,
    horizon_epsilon: float = HORIZON_EPSILON,
    ghost_p_dir: np.ndarray | None = None,
    use_mixture: bool = False,
) -> tuple[dict[int, float] | None, int, bool]:
    """Evaluates all candidate root actions at exact `depth`.
    Returns (q_dict, nodes_used, timed_out). If max_nodes_budget is exceeded mid-depth,
    discards partial results and returns (None, nodes_used, True).

    `horizon_epsilon` is the value-aware N1 tolerance: a ghost is frozen only when
    K * exp(-(d - 2r)/tau) < horizon_epsilon (see horizon_error_bound). Passing a very
    large value (e.g. 1e18) recovers the unconditional Theorem N1 freeze (d > 2r only).

    `ghost_p_dir` / `use_mixture` are the P7 Bayesian ghost-type posteriors (P7). When
    `use_mixture` is False (the default) the chance nodes stay uniform `1/|L|` and the
    search is bit-for-bit identical to the pre-P7 kernel.
    """
    lay = root_flat.layout
    nodes_box = np.zeros(2, dtype=np.int64)
    if ghost_p_dir is None:
        ghost_p_dir = np.zeros(0, dtype=np.float64)
    mixture_flag = 1 if (use_mixture and len(ghost_p_dir) > 0) else 0
    q_values: dict[int, float] = {}
    prune_flag = 1 if use_horizon_pruning else 0

    for a_raw in ordered_actions:
        a_idx = int(a_raw)
        f_copy = root_flat.food.copy()
        c_copy = root_flat.capsules_active.copy()
        gx_copy = root_flat.ghost_x2.copy()
        gy_copy = root_flat.ghost_y2.copy()
        gd_copy = root_flat.ghost_dir.copy()
        gs_copy = root_flat.ghost_scared.copy()

        n_pac, n_dir, n_score, n_food, n_win, n_lose = _njit_step_pacman(
            a_idx,
            root_flat.pac_cell,
            root_flat.pac_dir,
            root_flat.score,
            root_flat.num_food,
            root_flat.win,
            root_flat.lose,
            f_copy,
            root_flat.capsules_cell,
            c_copy,
            root_flat.num_capsules_total,
            root_flat.num_ghosts,
            gx_copy,
            gy_copy,
            gd_copy,
            gs_copy,
            root_flat.ghost_start_x2,
            root_flat.ghost_start_y2,
            root_flat.ghost_start_dir,
            lay.nbr,
            lay.idx_to_coord,
        )

        val = _njit_expectimax_node(
            0,
            n_pac,
            n_dir,
            n_score,
            n_food,
            n_win,
            n_lose,
            f_copy,
            root_flat.num_capsules_total,
            root_flat.capsules_cell,
            c_copy,
            root_flat.num_ghosts,
            gx_copy,
            gy_copy,
            gd_copy,
            gs_copy,
            root_flat.ghost_start_x2,
            root_flat.ghost_start_y2,
            root_flat.ghost_start_dir,
            depth,
            prune_flag,
            max_nodes_budget,
            nodes_box,
            food_field.nearest_foods,
            food_field.nearest_dists,
            lay.cell_to_idx,
            lay.idx_to_coord,
            lay.nbr,
            lay.dist_cell,
            lay.pocket_entrance_cell,
            lay.pocket_depth,
            lay.pocket_max_len,
            weights,
            horizon_epsilon,
            ghost_p_dir,
            mixture_flag,
        )

        if nodes_box[1] == 1:
            return None, int(nodes_box[0]), True

        q_values[a_idx] = float(val)

    return q_values, int(nodes_box[0]), False


class E6SyncTopologyExpectimaxAgent:
    """E6 (Main Synchronous Contribution — Phase P4):
    Numba-accelerated Iterative-Deepening Expectimax with Value-Aware Interaction-Horizon
    Pruning (d > 2r AND K*exp(-(d - 2r)/tau) < horizon_epsilon), ModeFSMv2,
    UnifiedEvaluator, and OscillationGuard.
    """

    __slots__ = (
        "max_depth",
        "deadline_s",
        "budget_mode",
        "max_nodes_per_move",
        "horizon_epsilon",
        "ablate_flags",
        "use_horizon_pruning",
        "fsm_v2",
        "guard",
        "unified_eval",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
        "belief",
        "use_inference",
        "p_dir_vec",
    )

    def __init__(
        self,
        max_depth: int = D_MAX,
        deadline_s: float = 0.022,
        max_nodes_per_move: int = 8500,
        horizon_epsilon: float = HORIZON_EPSILON,
        ablate: tuple[str, ...] = (),
        budget_mode: str = "time",
        weights_path=None,
        base_weights=None,
    ):
        """`budget_mode="nodes"` (Phase P5) removes every wall-clock read from the
        decision path: iterative deepening is bounded only by `max_nodes_per_move`,
        so the same seed yields a bit-identical action trace. `"time"` keeps the
        real-time deadline used for edge deployment.

        P8: `weights_path` (default `config/tuned_weights.json`) loads a CMA-ES tuned
        weight vector; `ablate=("no_tuning",)` ignores it and restores the frozen
        defaults, so the tuning gain can be measured end-to-end.
        """
        if budget_mode not in ("time", "nodes"):
            raise ValueError(f"budget_mode must be 'time' or 'nodes', got {budget_mode!r}")
        self.budget_mode = budget_mode
        self.ablate_flags = set(ablate) if ablate else set()
        self.use_horizon_pruning = "no_horizon" not in self.ablate_flags
        use_hyst = "no_hysteresis" not in self.ablate_flags
        use_guard = "no_guard" not in self.ablate_flags
        use_pocket = "no_pocket" not in self.ablate_flags

        self.max_depth = max(1, int(max_depth))
        self.deadline_s = float(deadline_s)
        self.max_nodes_per_move = int(max_nodes_per_move)
        # Value-aware N1 tolerance; <= 0 disables pruning entirely (equivalent to no_horizon).
        self.horizon_epsilon = float(horizon_epsilon)
        # P8: a single loader turns the tuned record into the base evaluator vector and
        # the FSM's per-mode targets (the FSM still only smooths w_t, never adds bonuses).
        if "no_tuning" in self.ablate_flags:
            tuned_base, tuned_targets = None, None
        else:
            tuned_base, tuned_targets = resolve_tuned_targets(
                weights_path, base_weights=base_weights
            )
        self.fsm_v2 = ModeFSMv2(
            beta=0.30, min_dwell=3, use_hysteresis=use_hyst, targets=tuned_targets
        )
        self.guard = OscillationGuard(enabled=use_guard, pocket_filter_enabled=use_pocket)
        self.unified_eval = UnifiedEvaluator(weights=tuned_base)
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False
        # P7 Bayesian ghost-type inference (posterior-driven chance model).
        self.use_inference = "no_inference" not in self.ablate_flags
        self.belief = GhostBeliefTracker(0)
        self.p_dir_vec = np.zeros(0, dtype=np.float64)

    def registerInitialState(self, state):
        self.unified_eval.bind_state(state)
        self.fsm_v2.reset()
        self.guard.reset()
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        # Warm-up Numba JIT on depth 1 and 2 so zero compilation time occurs during gameplay
        flat0 = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(flat0)
        legal0 = legal_pacman_actions(flat0, include_stop=False)

        # P7: size the posterior to this layout (a new layout resets belief).
        self.belief.set_num_ghosts(int(flat0.num_ghosts))
        self.p_dir_vec = self.belief.vector() if self.use_inference else np.zeros(0, dtype=np.float64)

        if len(legal0) > 0:
            search_root_depth_njit(
                flat0,
                legal0,
                1,
                self.use_horizon_pruning,
                500,
                self.unified_eval.food_field,
                self.fsm_v2.weights,
                self.horizon_epsilon,
                self.p_dir_vec,
                self.use_inference,
            )

    def get_action(self, state):
        t_start = time.perf_counter()
        # Node-budget mode must not read the wall clock at all (P5 determinism gate):
        # a single `perf_counter` comparison is enough to make two runs diverge.
        deadline = float("inf") if self.budget_mode == "nodes" else t_start + self.deadline_s
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        if self.unified_eval.layout is None:
            self.registerInitialState(state)

        root_flat = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(root_flat)
        self.guard.record_step(root_flat.pac_cell, root_flat.num_food)

        # P7: Bayes-update the ghost-type posterior from the *previous* tick's decision.
        # The stored context is the post-Pac-Man / pre-ghost-move state of the previous
        # tick; the live ghost positions now reveal where each ghost actually moved.
        self._observe_ghosts(state)

        legal_idx = legal_pacman_actions(root_flat, include_stop=False)
        if len(legal_idx) == 0:
            return "Stop"
        if len(legal_idx) == 1:
            self.last_completed_depth = 1
            self.nodes_expanded = 1
            self._remember_post_decision(root_flat, int(legal_idx[0]))
            return ACTION_NAMES[int(legal_idx[0])]

        # 1. Topological Safety Filter (1-ply survival + 2-core pocket safety check)
        safe_actions, _ = self.guard.filter_safe_actions(root_flat, legal_idx)
        if len(safe_actions) == 1:
            self.last_completed_depth = 1
            self.nodes_expanded = len(legal_idx)
            self._remember_post_decision(root_flat, int(safe_actions[0]))
            return ACTION_NAMES[int(safe_actions[0])]

        # 2. ModeFSM v2 weight update & OscillationGuard adjustments
        _, active_weights = self.fsm_v2.update(root_flat)
        guard_adj = self.guard.compute_action_adjustments(root_flat, safe_actions)

        # 3. Guaranteed Depth-1 evaluation
        ordered_actions = safe_actions.copy()
        committed_q, n_used, _ = search_root_depth_njit(
            root_flat,
            ordered_actions,
            1,
            self.use_horizon_pruning,
            100000,
            self.unified_eval.food_field,
            active_weights,
            self.horizon_epsilon,
            self.p_dir_vec,
            self.use_inference,
        )
        self.nodes_expanded += n_used
        self.last_completed_depth = 1
        d2_anchor_q = committed_q

        # 4. Strict Iterative Deepening (d = 2 .. max_depth) with Move Ordering.
        # No static height cap any more: the wall-clock deadline and the node budget are
        # the only limiters, so leftover budget on compact mazes is spent on depth.
        eff_max_depth = self.max_depth
        for depth in range(2, eff_max_depth + 1):
            if self.budget_mode == "time":
                elapsed = time.perf_counter() - t_start
                if elapsed >= self.deadline_s * 0.75:
                    self.timed_out = True
                    break

            # Order moves by previous completed iteration's score (best-first)
            ordered_actions = np.asarray(
                sorted(ordered_actions, key=lambda a: committed_q[int(a)] + guard_adj[int(a)], reverse=True),
                dtype=np.int8,
            )

            rem_nodes = max(500, self.max_nodes_per_move - self.nodes_expanded)
            q_depth, n_used, cut_off = search_root_depth_njit(
                root_flat,
                ordered_actions,
                depth,
                self.use_horizon_pruning,
                rem_nodes,
                self.unified_eval.food_field,
                active_weights,
                self.horizon_epsilon,
                self.p_dir_vec,
                self.use_inference,
            )
            self.nodes_expanded += n_used

            if cut_off or q_depth is None:
                self.timed_out = True
                break

            committed_q = q_depth
            if depth == 2:
                d2_anchor_q = q_depth
            self.last_completed_depth = depth

            if self.budget_mode == "time" and time.perf_counter() >= deadline:
                self.timed_out = True
                break

        # 5. Select action using uniform completed depth + Multi-Horizon Blending (if d >= 3) + Guard adjustment
        best_action_idx = int(safe_actions[0])
        best_total = float("-inf")
        for a_raw in safe_actions:
            a_idx = int(a_raw)
            if self.last_completed_depth >= 3 and d2_anchor_q is not None:
                search_val = 0.40 * d2_anchor_q[a_idx] + 0.60 * committed_q[a_idx]
            else:
                search_val = committed_q[a_idx]
            total_val = search_val + guard_adj[a_idx]
            if total_val > best_total:
                best_total = total_val
                best_action_idx = a_idx

        self._remember_post_decision(root_flat, best_action_idx)
        return ACTION_NAMES[best_action_idx]

    # ── P7 ghost-type inference plumbing ───────────────────────────────────
    def _observe_ghosts(self, state) -> None:
        """Bayes-update the posterior from the ghosts' actual moves this tick."""
        if not self.use_inference or self.belief.num_ghosts <= 0:
            return
        if self.belief.last_context() is None:
            return
        try:
            ghost_states = state.getGhostStates()
        except Exception:
            return
        n = min(len(ghost_states), self.belief.num_ghosts)
        for g_i in range(n):
            gs = ghost_states[g_i]
            pos = gs.getPosition()
            self.belief.observe(
                g_i,
                int(round(float(pos[0]) * 2.0)),
                int(round(float(pos[1]) * 2.0)),
                direction_name_to_idx(gs.configuration.direction),
            )
        # Keep the kernel's view in sync with the freshly updated posterior.
        self.p_dir_vec = self.belief.vector()

    def _remember_post_decision(self, root_flat, action_idx: int) -> None:
        """Store sigma_a(s_t) so the next tick can score the ghosts' real moves."""
        if not self.use_inference:
            return
        self.belief.remember_context(make_action_context(root_flat, int(action_idx)))

    def getAction(self, state):
        return self.get_action(state)