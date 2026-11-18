"""B6/B7: Classical Real-Time Search Baselines (Alpha-Beta & UCT-MCTS).

Addresses limitation (vi) of the manuscript ("no Alpha-Beta, MCTS, or rule-based
agent was evaluated"). Both agents deliberately share the *same* decision substrate
as E6 so the comparison isolates the search algorithm:

  * the CS188-faithful flat forward model (``engine.forward_model``: integer cell
    indices, doubled ghost coordinates, exact ghost turn order / scared-timer snaps);
  * the single unified leaf evaluator ``E(s; w) = score + Phi(s; w)`` from
    ``evaluator.unified_eval`` with the frozen default weight vector;
  * the same real-time budget: ``deadline_s = 0.022`` (22 ms) and
    ``max_nodes_per_move = 8500``, with strict full-iteration commit;
  * the same P5 budget protocol: ``budget_mode="nodes"`` removes every wall-clock
    read, so the decision trace is reproducible seed-for-seed.

Neither agent uses the ModeFSMv2, the oscillation guard, the interaction horizon or
the ghost-type inference: those are the *contributions* under test in E6/E7, and a
classical baseline must not inherit them.

B6 — Iterative-Deepening Alpha-Beta
    Negamax-style minimax with alpha-beta pruning. Pac-Man turns are max nodes; each
    ghost turn is a min node, so a joint "worst combination of ghost actions" is the
    nested min over the product set (exactly minimax, with standard alpha-beta cuts).
    Iterative deepening 1..max_depth with best-first move ordering and strict
    full-depth commit (a partially searched depth is discarded).

B7 — Real-Time UCT / MCTS
    UCT tree (``c = 1.414``) alternating Pac-Man max nodes and per-ghost min nodes,
    with a fast random rollout seeded from the root state (``step_pacman_in_place`` +
    ``step_ghosts_random``) and the unified evaluator at rollout truncation. The final
    move is the most-visited root child (robust child), tie-broken by mean value and
    then action index, so the choice is deterministic.
"""

import math
import time

import numpy as np

from engine.layout_compiler import ACTION_NAMES
from engine.forward_model import (
    FlatState,
    clone_flat_state,
    encode_berkeley_state,
    legal_pacman_actions,
    njit_rand_below,
    step_ghost_in_place,
    step_pacman_in_place,
    _njit_legal_ghost,
    _njit_legal_pacman,
    _njit_step_ghost,
    _njit_step_ghosts_random,
    _njit_step_pacman,
)
from evaluator.food_field import FoodField
from evaluator.unified_eval import (
    DEFAULT_WEIGHTS,
    UnifiedEvaluator,
    evaluate_state_njit,
)

try:
    from numba import njit
except ImportError:  # pragma: no cover - numba is a hard requirement in practice
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


# Real-time budget shared with E6 (agents/sync_topology_expectimax.py).
B6_DEADLINE_S = 0.022
SHARED_NODE_BUDGET = 8500
D_MAX_ALPHABETA = 8
MCTS_EXPLORATION_C = 1.414
MCTS_MAX_ROLLOUT_STEPS = 6

_GOLDEN64 = np.uint64(0x9E3779B97F4A7C15)
_MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# B6: Alpha-Beta minimax kernel (@njit, flat arrays)
# ---------------------------------------------------------------------------
# cache=False is intentional for the same reason as the E6 expectimax kernel: the
# on-disk Numba artifact of a *self-recursive* dispatcher is not safely reloadable on
# this toolchain (Numba 0.68.1 / Python 3.14 / Windows). JIT cost is absorbed by the
# registerInitialState() warm-up, so it never lands inside a measured decision.
@njit(cache=False)
def _njit_alphabeta_node(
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
    alpha: float,
    beta: float,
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
) -> float:
    """Alpha-beta node. turn_idx < 0 = Pac-Man max node, >= 0 = ghost min node."""
    nodes_box[0] += 1
    if nodes_box[0] >= max_nodes_limit:
        nodes_box[1] = 1  # Signal node-budget cutoff (whole iteration is discarded)
        return 0.0

    if win == 1 or lose == 1 or num_food <= 0:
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
        if rem_depth <= 0:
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

            val = _njit_alphabeta_node(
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
                alpha,
                beta,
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
            )
            if nodes_box[1] == 1:
                return 0.0
            if val > best_val:
                best_val = val
            if best_val > alpha:
                alpha = best_val
            if alpha >= beta:
                break  # beta cut-off
        return best_val

    # ---------------- ghost min node (worst-case joint ghost combination) ------
    if turn_idx >= num_ghosts:
        return _njit_alphabeta_node(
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
            alpha,
            beta,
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
        )

    g_idx = turn_idx
    g_legal = _njit_legal_ghost(
        int(ghost_x2[g_idx]),
        int(ghost_y2[g_idx]),
        int(ghost_dir[g_idx]),
        cell_to_idx,
        nbr,
    )
    if len(g_legal) == 0:
        return _njit_alphabeta_node(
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
            alpha,
            beta,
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
        )

    worst_val = 1e18
    for i in range(len(g_legal)):
        ga_idx = int(g_legal[i])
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

        val = _njit_alphabeta_node(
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
            alpha,
            beta,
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
        )
        if nodes_box[1] == 1:
            return 0.0
        if val < worst_val:
            worst_val = val
        if worst_val < beta:
            beta = worst_val
        if beta <= alpha:
            break  # alpha cut-off
    return worst_val


def search_root_alphabeta(
    root_flat: FlatState,
    ordered_actions: np.ndarray,
    depth: int,
    max_nodes_budget: int,
    food_field: FoodField,
    weights: np.ndarray,
) -> tuple[dict[int, float] | None, int, bool]:
    """Evaluates every candidate root action at exact `depth`.

    Returns ``(q_dict, nodes_used, cut_off)``. If the node budget is exhausted mid-depth
    the partial results are discarded (``q_dict is None``), matching E6's strict
    full-depth commit so a partially searched depth never leaks into the decision.
    """
    lay = root_flat.layout
    nodes_box = np.zeros(2, dtype=np.int64)
    q_values: dict[int, float] = {}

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

        val = _njit_alphabeta_node(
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
            -1e18,
            1e18,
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
        )
        if nodes_box[1] == 1:
            return None, int(nodes_box[0]), True

        q_values[a_idx] = float(val)

    return q_values, int(nodes_box[0]), False


# ---------------------------------------------------------------------------
# B7: fast random rollout kernel (@njit, flat arrays)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _njit_rollout(
    pac_cell: int,
    pac_dir: int,
    score: int,
    num_food: int,
    win: int,
    lose: int,
    food: np.ndarray,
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
    max_steps: int,
    rng_state: np.ndarray,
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
) -> tuple[float, int]:
    """Random rollout: uniformly random legal Pac-Man + ghost moves, then E(s; w).

    Mutates the arrays in place (the caller passes a *clone* of the leaf state).
    Returns ``(leaf_value, rollout_plies_used)`` for node-budget accounting.
    """
    steps = 0
    for _ in range(max_steps):
        if win == 1 or lose == 1 or num_food <= 0:
            break
        legal = _njit_legal_pacman(pac_cell, nbr, False)
        if len(legal) == 0:
            break
        a_idx = int(legal[njit_rand_below(rng_state, len(legal))])
        pac_cell, pac_dir, score, num_food, win, lose = _njit_step_pacman(
            a_idx,
            pac_cell,
            pac_dir,
            score,
            num_food,
            win,
            lose,
            food,
            capsules_cell,
            capsules_active,
            num_capsules_total,
            num_ghosts,
            ghost_x2,
            ghost_y2,
            ghost_dir,
            ghost_scared,
            ghost_start_x2,
            ghost_start_y2,
            ghost_start_dir,
            nbr,
            idx_to_coord,
        )
        steps += 1
        if win == 1 or lose == 1:
            break
        score, win, lose = _njit_step_ghosts_random(
            pac_cell,
            score,
            win,
            lose,
            ghost_x2,
            ghost_y2,
            ghost_dir,
            ghost_scared,
            ghost_start_x2,
            ghost_start_y2,
            ghost_start_dir,
            num_ghosts,
            cell_to_idx,
            nbr,
            idx_to_coord,
            rng_state,
        )
        steps += 1

    val = evaluate_state_njit(
        score,
        pac_cell,
        num_food,
        win,
        lose,
        food,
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
    return val, steps


# ---------------------------------------------------------------------------
# B6 agent
# ---------------------------------------------------------------------------
class B6AlphaBetaAgent:
    """B6 — Iterative-Deepening Alpha-Beta (worst-case ghost min nodes).

    Uses the shared flat forward model + UnifiedEvaluator under the E6 budget
    (22 ms / 8500 nodes). No FSM, guard, horizon pruning or ghost inference.
    """

    __slots__ = (
        "max_depth",
        "deadline_s",
        "max_nodes_per_move",
        "budget_mode",
        "unified_eval",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
    )

    def __init__(
        self,
        max_depth: int = D_MAX_ALPHABETA,
        deadline_s: float = B6_DEADLINE_S,
        max_nodes_per_move: int = SHARED_NODE_BUDGET,
        budget_mode: str = "time",
        weights: np.ndarray | None = None,
    ):
        if budget_mode not in ("time", "nodes"):
            raise ValueError(f"budget_mode must be 'time' or 'nodes', got {budget_mode!r}")
        self.max_depth = max(1, int(max_depth))
        self.deadline_s = float(deadline_s)
        self.max_nodes_per_move = int(max_nodes_per_move)
        self.budget_mode = budget_mode
        self.unified_eval = UnifiedEvaluator(
            weights=weights if weights is not None else DEFAULT_WEIGHTS
        )
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

    def registerInitialState(self, state):
        self.unified_eval.bind_state(state)
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        flat0 = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(flat0)
        legal0 = legal_pacman_actions(flat0, include_stop=False)
        if len(legal0) > 0:
            # Warm up the self-recursive kernel on both depths so JIT compilation
            # never lands inside a measured decision.
            search_root_alphabeta(
                flat0, legal0, 1, 400, self.unified_eval.food_field, self.unified_eval.weights
            )
            search_root_alphabeta(
                flat0, legal0, 2, 2000, self.unified_eval.food_field, self.unified_eval.weights
            )

    def get_action(self, state):
        t_start = time.perf_counter()
        # Node-budget mode must never read the wall clock (P5 determinism gate).
        deadline = float("inf") if self.budget_mode == "nodes" else t_start + self.deadline_s
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        if self.unified_eval.layout is None:
            self.registerInitialState(state)

        root_flat = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(root_flat)
        weights = self.unified_eval.weights

        legal_idx = legal_pacman_actions(root_flat, include_stop=False)
        if len(legal_idx) == 0:
            return "Stop"
        if len(legal_idx) == 1:
            self.last_completed_depth = 1
            self.nodes_expanded = 1
            return ACTION_NAMES[int(legal_idx[0])]

        # 1. Guaranteed depth-1 evaluation (always completes; 4 actions at most).
        q_depth1, n_used, _ = search_root_alphabeta(
            root_flat, legal_idx, 1, 100000, self.unified_eval.food_field, weights
        )
        self.nodes_expanded += n_used
        self.last_completed_depth = 1
        if q_depth1 is None:  # pragma: no cover - 100k budget cannot cut at depth 1
            q_depth1 = {
                int(a): self.unified_eval.evaluate_flat(self._successor(root_flat, int(a)))
                for a in legal_idx
            }
        committed_q = q_depth1

        # 2. Strict iterative deepening with best-first move ordering.
        for depth in range(2, self.max_depth + 1):
            if self.budget_mode == "time" and (time.perf_counter() - t_start) >= self.deadline_s * 0.75:
                self.timed_out = True
                break

            ordered = np.asarray(
                sorted(legal_idx, key=lambda a: committed_q[int(a)], reverse=True), dtype=np.int8
            )
            rem_nodes = max(200, self.max_nodes_per_move - self.nodes_expanded)
            q_depth, n_used, cut_off = search_root_alphabeta(
                root_flat, ordered, depth, rem_nodes, self.unified_eval.food_field, weights
            )
            self.nodes_expanded += n_used
            if cut_off or q_depth is None:
                self.timed_out = True
                break
            committed_q = q_depth
            self.last_completed_depth = depth

            if self.budget_mode == "time" and time.perf_counter() >= deadline:
                self.timed_out = True
                break

        best_action = int(legal_idx[0])
        best_val = float("-inf")
        for a_raw in legal_idx:  # canonical order keeps ties deterministic
            a_idx = int(a_raw)
            val = committed_q[a_idx]
            if val > best_val:
                best_val = val
                best_action = a_idx
        return ACTION_NAMES[best_action]

    @staticmethod
    def _successor(root_flat: FlatState, action_idx: int) -> FlatState:
        child = clone_flat_state(root_flat)
        step_pacman_in_place(child, action_idx)
        return child

    def getAction(self, state):
        return self.get_action(state)


# ---------------------------------------------------------------------------
# B7 agent: UCT / MCTS
# ---------------------------------------------------------------------------
class _MCTSNode:
    """A UCT node: Pac-Man max node or a single-ghost min node."""

    __slots__ = (
        "flat",
        "parent",
        "action",
        "children",
        "untried",
        "visits",
        "value",
        "is_pac",
        "ghost_idx",
        "ply",
        "terminal",
    )

    def __init__(self, flat, parent=None, action=-1, is_pac=True, ghost_idx=0, ply=0):
        self.flat = flat
        self.parent = parent
        self.action = int(action)
        self.children: list["_MCTSNode"] = []
        self.visits = 0
        self.value = 0.0
        self.is_pac = bool(is_pac)
        self.ghost_idx = int(ghost_idx)
        self.ply = int(ply)
        self.terminal = bool(flat.win == 1 or flat.lose == 1 or flat.num_food <= 0)
        self.untried: list[int] = []
        if not self.terminal:
            if self.is_pac:
                self.untried = [int(a) for a in legal_pacman_actions(flat, include_stop=False)]
            else:
                lay = flat.layout
                acts = _njit_legal_ghost(
                    int(flat.ghost_x2[self.ghost_idx]),
                    int(flat.ghost_y2[self.ghost_idx]),
                    int(flat.ghost_dir[self.ghost_idx]),
                    lay.cell_to_idx,
                    lay.nbr,
                )
                self.untried = [int(a) for a in acts]


class _MCTSPlanner:
    """Real-time UCT planner over the shared flat forward model."""

    __slots__ = (
        "layout",
        "food_field",
        "weights",
        "c",
        "max_rollout_steps",
        "max_nodes",
        "nodes",
        "rng_state",
        "deadline",
        "max_ply",
    )

    def __init__(
        self,
        layout,
        food_field: FoodField,
        weights: np.ndarray,
        max_nodes: int,
        deadline: float,
        rng_seed: int,
        c: float = MCTS_EXPLORATION_C,
        max_rollout_steps: int = MCTS_MAX_ROLLOUT_STEPS,
    ):
        self.layout = layout
        self.food_field = food_field
        self.weights = weights
        self.c = float(c)
        self.max_rollout_steps = int(max_rollout_steps)
        self.max_nodes = max(1, int(max_nodes))
        self.nodes = 0
        seed = int(rng_seed) & _MASK64
        if seed == 0:
            seed = int(_GOLDEN64)
        self.rng_state = np.array([np.uint64(seed)], dtype=np.uint64)
        self.deadline = float(deadline)
        self.max_ply = 0

    # -- helpers ----------------------------------------------------------
    def _leaf_value(self, node: _MCTSNode) -> float:
        """Evaluates a leaf: terminal states directly, otherwise a random rollout."""
        if node.terminal or node.parent is None or self.nodes >= self.max_nodes:
            return self._eval(node.flat)

        steps = min(self.max_rollout_steps, self.max_nodes - self.nodes)
        if steps <= 0:
            return self._eval(node.flat)

        s = clone_flat_state(node.flat)
        lay = self.layout
        used = 0

        # A ghost-node leaf stopped mid-turn. Finish the remaining ghosts with the
        # rollout policy first: rolling out from there would otherwise let Pac-Man
        # move *before* the ghosts that still owe a move this ply, biasing the value
        # in Pac-Man's favour.
        if not node.is_pac:
            for g_i in range(node.ghost_idx, s.num_ghosts):
                if used >= steps:
                    break
                acts = _njit_legal_ghost(
                    int(s.ghost_x2[g_i]),
                    int(s.ghost_y2[g_i]),
                    int(s.ghost_dir[g_i]),
                    lay.cell_to_idx,
                    lay.nbr,
                )
                used += 1
                if len(acts) == 0:
                    continue
                act = int(acts[njit_rand_below(self.rng_state, len(acts))])
                step_ghost_in_place(s, g_i, act)
                if s.win == 1 or s.lose == 1:
                    break
            if s.win == 1 or s.lose == 1:
                self.nodes += used
                return self._eval(s)

        steps -= used
        if steps <= 0:
            self.nodes += used
            return self._eval(s)

        val, rollout_used = _njit_rollout(
            s.pac_cell,
            s.pac_dir,
            s.score,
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
            s.ghost_dir,
            s.ghost_scared,
            s.ghost_start_x2,
            s.ghost_start_y2,
            s.ghost_start_dir,
            steps,
            self.rng_state,
            self.food_field.nearest_foods,
            self.food_field.nearest_dists,
            lay.cell_to_idx,
            lay.idx_to_coord,
            lay.nbr,
            lay.dist_cell,
            lay.pocket_entrance_cell,
            lay.pocket_depth,
            lay.pocket_max_len,
            self.weights,
        )
        self.nodes += used + int(rollout_used)
        return float(val)

    def _eval(self, flat: FlatState) -> float:
        lay = self.layout
        return float(
            evaluate_state_njit(
                flat.score,
                flat.pac_cell,
                flat.num_food,
                flat.win,
                flat.lose,
                flat.food,
                flat.num_capsules_total,
                flat.capsules_cell,
                flat.capsules_active,
                flat.num_ghosts,
                flat.ghost_x2,
                flat.ghost_y2,
                flat.ghost_scared,
                self.food_field.nearest_foods,
                self.food_field.nearest_dists,
                lay.cell_to_idx,
                lay.idx_to_coord,
                lay.dist_cell,
                lay.pocket_entrance_cell,
                lay.pocket_depth,
                lay.pocket_max_len,
                self.weights,
            )
        )

    def _expand(self, node: _MCTSNode) -> _MCTSNode:
        action = node.untried.pop(0)  # deterministic expansion order
        child_flat = clone_flat_state(node.flat)
        if node.is_pac:
            _step_pacman(child_flat, action)
            if child_flat.num_ghosts <= 0:
                child = _MCTSNode(
                    child_flat,
                    parent=node,
                    action=action,
                    is_pac=True,
                    ghost_idx=0,
                    ply=node.ply + 1,
                )
            else:
                child = _MCTSNode(
                    child_flat,
                    parent=node,
                    action=action,
                    is_pac=False,
                    ghost_idx=0,
                    ply=node.ply + 1,
                )
        else:
            _step_ghost(child_flat, node.ghost_idx, action)
            if node.ghost_idx + 1 >= child_flat.num_ghosts:
                child = _MCTSNode(
                    child_flat,
                    parent=node,
                    action=action,
                    is_pac=True,
                    ghost_idx=0,
                    ply=node.ply,
                )
            else:
                child = _MCTSNode(
                    child_flat,
                    parent=node,
                    action=action,
                    is_pac=False,
                    ghost_idx=node.ghost_idx + 1,
                    ply=node.ply,
                )
        node.children.append(child)
        self.nodes += 1
        if child.ply > self.max_ply:
            self.max_ply = child.ply
        return child

    def _select(self, node: _MCTSNode) -> _MCTSNode:
        log_n = math.log(max(2, node.visits))
        best = node.children[0]
        best_score = float("-inf")
        for child in node.children:
            if child.visits == 0:
                return child
            mean = child.value / child.visits
            explore = self.c * math.sqrt(log_n / child.visits)
            score = mean + explore if node.is_pac else (-mean + explore)
            if score > best_score:
                best_score = score
                best = child
        return best

    def plan(self, root_flat: FlatState, legal_actions: np.ndarray) -> tuple[int, bool]:
        """Runs UCT until the node/deadline budget; returns (best_action, cut_off)."""
        root = _MCTSNode(root_flat, parent=None, action=-1, is_pac=True, ply=0)
        root.untried = [int(a) for a in legal_actions]

        iterations = 0
        while self.nodes < self.max_nodes:
            # Poll the wall clock coarsely: a rollout is short, so ~8 iterations of
            # slack is well under the 22 ms envelope while keeping the read cheap.
            if iterations and (iterations & 7) == 0:
                if time.perf_counter() >= self.deadline:
                    break
            iterations += 1
            before = self.nodes

            node = root
            while True:
                if node.untried:
                    node = self._expand(node)
                    break
                if not node.children:
                    break
                node = self._select(node)
                if self.nodes >= self.max_nodes:
                    break

            value = self._leaf_value(node)
            cur = node
            while cur is not None:
                cur.visits += 1
                cur.value += value
                cur = cur.parent

            if self.nodes == before:
                # A terminal/degenerate leaf consumed no budget; repeating it would
                # spin forever without adding information.
                break

            if time.perf_counter() >= self.deadline:
                break

        cut_off = self.nodes >= self.max_nodes or time.perf_counter() >= self.deadline
        if not root.children:
            # No expansion fitted in the budget: fall back to canonical first action.
            return int(legal_actions[0]), True

        best = root.children[0]
        best_visits = -1
        best_mean = float("-inf")
        for child in root.children:
            mean = child.value / child.visits if child.visits else float("-inf")
            if (child.visits, mean) > (best_visits, best_mean):
                best_visits = child.visits
                best_mean = mean
                best = child
        return int(best.action), cut_off


def _step_pacman(flat: FlatState, action_idx: int) -> None:
    step_pacman_in_place(flat, action_idx)


def _step_ghost(flat: FlatState, g_idx: int, action_idx: int) -> None:
    step_ghost_in_place(flat, g_idx, action_idx)


def mcts_rng_seed(flat: FlatState) -> int:
    """Derives the per-move rollout seed purely from the decision state.

    Same state -> same stream, so the `--budget-mode nodes` trace is reproducible
    without depending on the global numpy/random seed or on tree shape.
    """
    h = int(_GOLDEN64)
    h ^= (int(flat.pac_cell) + 1) * 0xBF58476D1CE4E5B9
    h ^= (int(flat.pac_dir) + 1) * 0x94D049BB133111EB
    h ^= (int(flat.num_food) + 1) * 0xD6E8FEB86659FD93
    h ^= (int(flat.score) + 1000003) * 0x9E3779B97F4A7C15
    for g_i in range(flat.num_ghosts):
        h ^= (int(flat.ghost_x2[g_i]) + 7) * 0xA24BAED4963EE407
        h ^= (int(flat.ghost_y2[g_i]) + 11) * 0x9FB21C651E98DF25
        h ^= (int(flat.ghost_scared[g_i]) + 13) * 0xC2B2AE3D27D4EB4F
    return h & _MASK64


class B7MCTSRealTimeAgent:
    """B7 — Real-Time UCT (c = 1.414) with fast random rollouts.

    Shares the flat forward model, UnifiedEvaluator and the E6 budget (22 ms / 8500
    nodes). Ghost turns are min nodes (adversarial UCT); rollouts use random legal
    Pac-Man/ghost moves seeded from the root state.
    """

    __slots__ = (
        "deadline_s",
        "max_nodes_per_move",
        "budget_mode",
        "exploration_c",
        "max_rollout_steps",
        "unified_eval",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
    )

    def __init__(
        self,
        deadline_s: float = B6_DEADLINE_S,
        max_nodes_per_move: int = SHARED_NODE_BUDGET,
        budget_mode: str = "time",
        exploration_c: float = MCTS_EXPLORATION_C,
        max_rollout_steps: int = MCTS_MAX_ROLLOUT_STEPS,
        weights: np.ndarray | None = None,
    ):
        if budget_mode not in ("time", "nodes"):
            raise ValueError(f"budget_mode must be 'time' or 'nodes', got {budget_mode!r}")
        self.deadline_s = float(deadline_s)
        self.max_nodes_per_move = int(max_nodes_per_move)
        self.budget_mode = budget_mode
        self.exploration_c = float(exploration_c)
        self.max_rollout_steps = int(max_rollout_steps)
        self.unified_eval = UnifiedEvaluator(
            weights=weights if weights is not None else DEFAULT_WEIGHTS
        )
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

    def registerInitialState(self, state):
        self.unified_eval.bind_state(state)
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        flat0 = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(flat0)
        legal0 = legal_pacman_actions(flat0, include_stop=False)
        if len(legal0) > 0:
            # Warm up the rollout kernel and the tree machinery.
            planner = _MCTSPlanner(
                self.unified_eval.layout,
                self.unified_eval.food_field,
                self.unified_eval.weights,
                max_nodes=64,
                deadline=float("inf"),
                rng_seed=mcts_rng_seed(flat0),
                c=self.exploration_c,
                max_rollout_steps=self.max_rollout_steps,
            )
            planner.plan(flat0, legal0)

    def get_action(self, state):
        t_start = time.perf_counter()
        deadline = float("inf") if self.budget_mode == "nodes" else t_start + self.deadline_s
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        if self.unified_eval.layout is None:
            self.registerInitialState(state)

        root_flat = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(root_flat)

        legal_idx = legal_pacman_actions(root_flat, include_stop=False)
        if len(legal_idx) == 0:
            return "Stop"
        if len(legal_idx) == 1:
            self.last_completed_depth = 1
            self.nodes_expanded = 1
            return ACTION_NAMES[int(legal_idx[0])]

        planner = _MCTSPlanner(
            self.unified_eval.layout,
            self.unified_eval.food_field,
            self.unified_eval.weights,
            max_nodes=self.max_nodes_per_move,
            deadline=deadline,
            rng_seed=mcts_rng_seed(root_flat),
            c=self.exploration_c,
            max_rollout_steps=self.max_rollout_steps,
        )
        action, cut_off = planner.plan(root_flat, legal_idx)
        self.nodes_expanded = int(planner.nodes)
        self.last_completed_depth = int(planner.max_ply)
        self.timed_out = bool(cut_off)
        return ACTION_NAMES[int(action)]

    def getAction(self, state):
        return self.get_action(state)


__all__ = [
    "B6AlphaBetaAgent",
    "B7MCTSRealTimeAgent",
    "search_root_alphabeta",
    "mcts_rng_seed",
    "B6_DEADLINE_S",
    "SHARED_NODE_BUDGET",
]
