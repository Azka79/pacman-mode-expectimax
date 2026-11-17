"""Verification of the value-aware Theorem N1 interaction horizon (Phase P4 gate fix).

Theorem N1 says a ghost with maze distance d(p, g) > 2r cannot *collide* with Pac-Man
within the remaining r plies. It says nothing about the *value* of a frozen ghost:
UnifiedEvaluator scores ghost proximity with the smooth potential -K*exp(-d/tau), so
freezing a far ghost assumes it never approaches and biases Q at shallow depth (this is
what made E6 lose to E4 on the short-horizon maps in the P4 gate).

The fix freezes a ghost only when both hold:
    (a) d(p, g) > 2r                                   (collision-free, Theorem N1)
    (b) K * exp(-(d(p, g) - 2r) / tau) < horizon_epsilon (value-neutral, P4 fix)

The tests below check (1) the predicate math, (2) collision exactness when K = 0,
(3) the residual-potential bound when K > 0, (4) that the gate really rejects
borderline ghosts that the old unconditional rule froze, and (5) that the static
`height <= 8 -> d <= 3` depth cap is gone (d_max = 16).
"""

import math
import sys
from pathlib import Path

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import layout as berkeley_layout
import pacman as berkeley_pacman
import ghostAgents
import textDisplay

from engine.forward_model import encode_berkeley_state, legal_pacman_actions
from evaluator.food_field import FoodField
from evaluator.unified_eval import make_default_weights, W_GHOST_K, W_GHOST_TAU
from agents.sync_topology_expectimax import (
    D_MAX,
    HORIZON_EPSILON,
    E6SyncTopologyExpectimaxAgent,
    horizon_error_bound,
    search_root_depth_njit,
    should_freeze_ghost,
)


def _make_game(layout_name: str = "originalClassic"):
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    with open(lay_file, "r") as f:
        lay = berkeley_layout.Layout([line.strip() for line in f])
    rules = berkeley_pacman.ClassicGameRules(timeout=30)
    ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]
    game = rules.newGame(
        lay, ghostAgents.RandomGhost(0), ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False
    )
    return game


def _make_flat_state(layout_name: str = "originalClassic"):
    game = _make_game(layout_name)
    return encode_berkeley_state(game.state)


def _place_ghosts(flat, distances: list[int]) -> list[int]:
    """Puts ghost i at maze distance `distances[i]` from Pac-Man (integer cells).

    Returns the distances actually realised (must equal `distances`).
    """
    lay = flat.layout
    pac_c = flat.pac_cell
    flat.ghost_scared[:] = 0
    for g_i, d in enumerate(distances):
        cells = np.where(lay.dist_cell[pac_c] == d)[0]
        assert len(cells) > 0, f"originalClassic has no cell at maze distance {d}"
        cell = int(cells[g_i % len(cells)])
        flat.ghost_x2[g_i] = int(lay.idx_to_coord[cell, 0]) << 1
        flat.ghost_y2[g_i] = int(lay.idx_to_coord[cell, 1]) << 1
    return [_ghost_distance(flat, g_i) for g_i in range(len(distances))]


def _ghost_distance(flat, g_i: int) -> int:
    lay = flat.layout
    gc = int(lay.cell_to_idx[int(flat.ghost_x2[g_i]) >> 1, int(flat.ghost_y2[g_i]) >> 1])
    return int(lay.dist_cell[flat.pac_cell, gc])


def test_value_aware_horizon_predicate():
    """The freeze predicate: (a) collision-free AND (b) potential drift < epsilon."""
    K, tau = 1297.0, 0.85
    eps = HORIZON_EPSILON
    # Threshold margin m* = tau * ln(K / eps) ~= 6.09: freeze needs d - 2r > m*.
    m_star = tau * math.log(K / eps)
    assert 6.0 < m_star < 7.0

    for r in (1, 2, 3, 5):
        # (a) Inside/at the collision horizon -> never frozen, even for K = 0.
        for d in range(0, 2 * r + 1):
            assert not should_freeze_ghost(d, r, K, tau), f"ghost at d={d} r={r} is inside the horizon"
            assert not should_freeze_ghost(d, r, 0.0, tau)

        # (b) Outside the horizon: frozen iff the residual potential drift is < eps.
        for d in range(2 * r + 1, 2 * r + 15):
            margin = d - 2 * r
            bound = horizon_error_bound(d, r, K, tau)
            assert math.isclose(bound, K * math.exp(-margin / tau), rel_tol=1e-12)
            expected = bound < eps
            assert should_freeze_ghost(d, r, K, tau) is expected, (d, r, margin, bound)
            assert (margin > m_star) == expected

        # A collision-free ghost with no potential (K = 0) is always free to freeze.
        assert should_freeze_ghost(2 * r + 1, r, 0.0, tau)

        # The bound decays monotonically with distance and grows with remaining depth.
        bounds = [horizon_error_bound(d, r, K, tau) for d in range(2 * r + 1, 2 * r + 15)]
        assert all(a > b for a, b in zip(bounds, bounds[1:]))
        assert horizon_error_bound(2 * r + 6, r, K, tau) < horizon_error_bound(2 * r + 6, r + 1, K, tau)

    # Epsilon is the knob: a loose epsilon freezes earlier, a tight one almost never.
    assert should_freeze_ghost(9, 2, K, tau, horizon_epsilon=1e9)
    assert not should_freeze_ghost(12, 2, K, tau, horizon_epsilon=1e-9)
    assert not should_freeze_ghost(12, 2, K, tau, horizon_epsilon=0.01)
    # tau is floored at 0.1 inside the kernel helper (no division blow-up).
    # d=30, r=2 -> margin 26.
    assert horizon_error_bound(30, 2, K, 0.0) == K * math.exp(-26.0 / 0.1)


def test_horizon_pruning_collision_exactness():
    """With K = 0 the only ghost-dependent term is the collision outcome, so the
    value-aware freeze is exact: pruned and full expectimax agree to machine precision
    while expanding strictly fewer nodes.

    w_c is zeroed too: the capsule-distance term is gated by `min_active_dist`
    (evaluator/unified_eval.py, section 3), so as long as w_c > 0 the leaf potential
    still depends on ghost positions through the "urgency" multiplier. Theorem N1
    freezes those ghosts, hence exact equality is only meaningful on the
    ghost-independent part of E.
    """
    flat = _make_flat_state("originalClassic")
    lay = flat.layout
    ff = FoodField(lay)
    ff.update(flat.food)

    # Ghost 0 at distance 3 (inside the horizon for r=2); the rest far outside it.
    assert _place_ghosts(flat, [3, 14, 15, 22]) == [3, 14, 15, 22]

    legal = legal_pacman_actions(flat, include_stop=False)
    depth_r = 2
    w_collision_only = make_default_weights(ghost_k=0.0, w_t=0.0, w_c=0.0)

    q_full, nodes_full, _ = search_root_depth_njit(flat, legal, depth_r, False, 500000, ff, w_collision_only)
    q_pruned, nodes_pruned, _ = search_root_depth_njit(flat, legal, depth_r, True, 500000, ff, w_collision_only)

    for a_raw in legal:
        a = int(a_raw)
        assert abs(q_full[a] - q_pruned[a]) < 1e-9, (
            f"Collision/reward Q-value mismatch for action {a}: full={q_full[a]} vs pruned={q_pruned[a]}"
        )
    assert nodes_pruned < nodes_full, (
        f"Value-aware horizon pruning must still reduce expanded nodes when K=0: "
        f"pruned={nodes_pruned} vs full={nodes_full}"
    )


def test_value_aware_pruning_bounds_potential_drift():
    """With K > 0 the frozen ghosts' potential drift is bounded by eps per ghost,
    and the value-aware rule is far closer to the unpruned search than the old
    unconditional `d > 2r` freeze.
    """
    flat = _make_flat_state("originalClassic")
    lay = flat.layout
    ff = FoodField(lay)
    ff.update(flat.food)
    assert _place_ghosts(flat, [3, 14, 15, 22]) == [3, 14, 15, 22]

    legal = legal_pacman_actions(flat, include_stop=False)
    depth_r = 2
    weights = make_default_weights(w_t=0.0, w_c=0.0)
    K = float(weights[W_GHOST_K])
    tau = float(weights[W_GHOST_TAU])

    q_full, nodes_full, _ = search_root_depth_njit(flat, legal, depth_r, False, 500000, ff, weights)
    q_uncond, nodes_uncond, _ = search_root_depth_njit(flat, legal, depth_r, True, 500000, ff, weights, 1e18)
    q_va, nodes_va, _ = search_root_depth_njit(flat, legal, depth_r, True, 500000, ff, weights, HORIZON_EPSILON)

    drift_va = max(abs(q_full[int(a)] - q_va[int(a)]) for a in legal)
    drift_uncond = max(abs(q_full[int(a)] - q_uncond[int(a)]) for a in legal)

    # Per-ghost residual potential drift is < eps, so the total leaf drift is < eps*G.
    tolerance = HORIZON_EPSILON * flat.num_ghosts + 1e-6
    assert drift_va <= tolerance, f"value-aware drift {drift_va:.6f} exceeded eps*G = {tolerance:.6f}"
    assert drift_va < drift_uncond, (
        f"value-aware pruning must be closer to full search: va={drift_va:.6f} vs uncond={drift_uncond:.6f}"
    )
    # Pruning still fires for genuinely far ghosts (d >= 2r + 7 with K=1297, tau=0.85).
    assert nodes_va < nodes_full, f"expected pruning to save nodes: va={nodes_va} vs full={nodes_full}"
    assert nodes_va >= nodes_uncond, f"value-aware rule must be at least as conservative: {nodes_va} vs {nodes_uncond}"


def test_value_aware_gate_rejects_borderline_ghosts():
    """Ghosts at d = 2r+4 .. 2r+6 are collision-free but NOT value-neutral
    (K*exp(-(d-2r)/tau) = 11.7, 3.6, 1.1 >= eps), so the old rule froze them and
    introduced a > eps*G Q error. The value-aware rule must keep them branching.
    """
    flat = _make_flat_state("originalClassic")
    lay = flat.layout
    ff = FoodField(lay)
    ff.update(flat.food)
    distances = [8, 9, 10, 12]  # r=2: margins 4, 5, 6 (reject) and 8 (freeze)
    assert _place_ghosts(flat, distances) == distances

    depth_r = 2
    weights = make_default_weights(w_t=0.0, w_c=0.0)
    K = float(weights[W_GHOST_K])
    tau = float(weights[W_GHOST_TAU])
    for d in (8, 9, 10):
        assert not should_freeze_ghost(d, depth_r, K, tau), f"d={d} must stay branching"
    assert should_freeze_ghost(12, depth_r, K, tau)

    legal = legal_pacman_actions(flat, include_stop=False)
    q_full, nodes_full, _ = search_root_depth_njit(flat, legal, depth_r, False, 500000, ff, weights)
    q_uncond, nodes_uncond, _ = search_root_depth_njit(flat, legal, depth_r, True, 500000, ff, weights, 1e18)
    q_va, nodes_va, _ = search_root_depth_njit(flat, legal, depth_r, True, 500000, ff, weights, HORIZON_EPSILON)

    drift_va = max(abs(q_full[int(a)] - q_va[int(a)]) for a in legal)
    drift_uncond = max(abs(q_full[int(a)] - q_uncond[int(a)]) for a in legal)
    tolerance = HORIZON_EPSILON * flat.num_ghosts + 1e-6

    assert drift_va <= tolerance, f"value-aware drift {drift_va:.6f} exceeded eps*G = {tolerance:.6f}"
    assert drift_uncond > tolerance, (
        f"fixture is meant to expose the old rule: unconditional drift {drift_uncond:.6f} should exceed {tolerance:.6f}"
    )
    assert nodes_uncond < nodes_va < nodes_full, (
        f"the gate must reject the borderline freezes: uncond={nodes_uncond} < va={nodes_va} < full={nodes_full}"
    )


def test_depth_cap_removed_dmax_16():
    """The static `height <= 8 -> d <= 3` cap is gone: d_max = 16, and a compact
    (height 7) layout now completes depths beyond 3 within the node budget.

    The node budget is the deterministic limiter here (deadline_s is set generously),
    so this assertion does not depend on machine speed.
    """
    assert D_MAX == 16
    assert E6SyncTopologyExpectimaxAgent().max_depth == D_MAX

    game = _make_game("smallClassic")
    assert game.state.getWalls().height <= 8  # exactly the layout the old cap truncated

    deep = E6SyncTopologyExpectimaxAgent(max_depth=D_MAX, deadline_s=10.0, max_nodes_per_move=60000)
    deep.registerInitialState(game.state)
    deep.get_action(game.state)
    assert deep.last_completed_depth > 3, (
        f"compact layout should now search past d=3, got d={deep.last_completed_depth}"
    )
    assert deep.last_completed_depth <= D_MAX

    # The constructor cap is still honoured (control: same layout, d_max = 3).
    shallow = E6SyncTopologyExpectimaxAgent(max_depth=3, deadline_s=10.0, max_nodes_per_move=60000)
    shallow.registerInitialState(game.state)
    shallow.get_action(game.state)
    assert shallow.last_completed_depth == 3
