"""Unit tests for P7 Bayesian ghost-type inference (`inference/ghost_belief.py`).

Coverage
--------
(a) Bayes posterior behaviour of `GhostBeliefTracker`: convergence to Random /
    Directional under sampled traces, `forgetting` = 0.98 pull-toward-prior, the
    `[0.02, 0.98]` clamp, entropy monotonicity and the entropy formula.
(b) Likelihood parity with the *real* `berkeley_engine/ghostAgents.py::DirectionalGhost`
    `getDistribution` (not with a Python re-implementation of it).
(c) Kernel parity of `search_root_depth_njit`: `p_dir = 0` (and `use_mixture=False`)
    must be bit-for-bit identical to the pre-P7 uniform chance model — including node
    counts — while a genuine `p_dir > 0` mixture must change the leaf expectation.
    A `p_dir` shorter than `num_ghosts` must be zero-padded, not crash.
(d) Plumbing: the 34-slot header `HEADER_HAS_P_DIR` roundtrip in `edge/shm_v2.py`,
    the worker's `snapshot["p_dir"]` consumption in `edge/worker_v2.py`, the
    `no_inference` ablation flag and `registerInitialState` sizing.
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pacman as berkeley_pacman  # noqa: E402
import layout as berkeley_layout  # noqa: E402
import ghostAgents  # noqa: E402
import textDisplay  # noqa: E402
from game import AgentState, Configuration, Directions  # noqa: E402

from engine.forward_model import (  # noqa: E402
    clone_flat_state,
    encode_berkeley_state,
    legal_ghost_actions,
    legal_pacman_actions,
)
from engine.layout_compiler import ACTION_NAMES  # noqa: E402
from evaluator.food_field import FoodField  # noqa: E402
from evaluator.unified_eval import make_default_weights  # noqa: E402
from agents.sync_topology_expectimax import (  # noqa: E402
    E6SyncTopologyExpectimaxAgent,
    search_root_depth_njit,
)
from inference.ghost_belief import (  # noqa: E402
    DEFAULT_FORGETTING,
    GHOST_PROB_ATTACK,
    PROB_EDGE,
    GhostBeliefTracker,
    ghost_action_probs_njit,
    make_action_context,
    njit_ghost_best_set,
    njit_predict_ghost_pos,
)

LAYOUT = "smallClassic"


# ── helpers ─────────────────────────────────────────────────────────────────
def _make_game(layout_name: str = LAYOUT, ghost_cls=ghostAgents.RandomGhost):
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    with open(lay_file, "r") as f:
        lay = berkeley_layout.Layout([line.strip() for line in f])
    rules = berkeley_pacman.ClassicGameRules(timeout=30)
    ghosts = [ghost_cls(i + 1) for i in range(lay.getNumGhosts())]
    return rules.newGame(
        lay, ghostAgents.RandomGhost(0), ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False
    )


def _make_flat_state(layout_name: str = LAYOUT):
    return encode_berkeley_state(_make_game(layout_name).state)


def _geometry(ctx):
    """(gx2, gy2, px2, py2) of ghost 0 and Pac-Man in `ctx`."""
    lay = ctx.layout
    return (
        int(ctx.ghost_x2[0]),
        int(ctx.ghost_y2[0]),
        int(lay.idx_to_coord[ctx.pac_cell, 0]) << 1,
        int(lay.idx_to_coord[ctx.pac_cell, 1]) << 1,
    )


def _dir_probs(ctx, p_dir: float = 1.0):
    """Legal ghost actions and the P(a | Directional) distribution for ghost 0."""
    gx2, gy2, px2, py2 = _geometry(ctx)
    timer = int(ctx.ghost_scared[0])
    legal = legal_ghost_actions(ctx, 0)
    return legal, ghost_action_probs_njit(gx2, gy2, px2, py2, timer, legal, p_dir)


def _stationary_probe(layout_name: str = LAYOUT):
    """A context where ghost 0 sits on a 3-degree cell and has exactly one best action.

    The probe is built so that (i) exactly 3 ghost actions are legal, (ii) the Directional
    best set has size 1 → the likelihood ratio is exactly 2.6 for the best action and 0.2
    for the others, (iii) the chosen Pac-Man action does not eat a capsule, does not kill
    Pac-Man and does not move the ghost, so the same context stays valid for hundreds of
    repeated `observe()` calls.
    """
    flat = _make_flat_state(layout_name)
    lay = flat.layout
    flat.num_ghosts = 1  # only ghost 0 matters for these tests
    flat.ghost_scared[:] = 0
    flat.pac_dir = 4

    pac_cell = int(flat.pac_cell)
    nbr = lay.nbr
    deg = lay.deg
    cand = [c for c in range(lay.num_cells) if int(deg[c]) == 3 and c != pac_cell]
    cand.sort(key=lambda c: int(lay.dist_cell[pac_cell, c]) if lay.dist_cell[pac_cell, c] >= 0 else 10**6)

    for cell in cand:
        probe = clone_flat_state(flat)
        # ghost at `cell`, facing Stop → no reverse restriction, 3 legal actions
        probe.ghost_x2[0] = int(lay.idx_to_coord[cell, 0]) << 1
        probe.ghost_y2[0] = int(lay.idx_to_coord[cell, 1]) << 1
        probe.ghost_dir[0] = 4
        probe.ghost_scared[0] = 0

        for a in legal_pacman_actions(probe, include_stop=False):
            ctx = make_action_context(probe, int(a))
            if int(ctx.lose) != 0 or ctx.pac_cell == cell:
                continue
            if int(ctx.ghost_scared[0]) != 0:  # capsule eaten → scared timer set
                continue
            if (int(ctx.ghost_x2[0]), int(ctx.ghost_y2[0])) != (int(probe.ghost_x2[0]), int(probe.ghost_y2[0])):
                continue

            gx2, gy2, px2, py2 = _geometry(ctx)
            gcell = int(lay.cell_to_idx[gx2 >> 1, gy2 >> 1])
            if int(lay.dist_cell[ctx.pac_cell, gcell]) > 3:
                continue  # keep the ghost close (inside the interaction horizon)

            legal = legal_ghost_actions(ctx, 0)
            if len(legal) != 3:
                continue
            best_dist, n_best = njit_ghost_best_set(gx2, gy2, px2, py2, 0, legal)
            if n_best != 1:
                continue
            return ctx

    raise AssertionError(f"could not build a stationary probe on {layout_name}")


def _sample_ghost_action(ctx, probs, rng):
    """Draw a ghost action index from `probs` and return (action, predicted position)."""
    legal = legal_ghost_actions(ctx, 0)
    i = int(rng.choice(len(legal), p=probs / probs.sum()))
    a = int(legal[i])
    px2, py2 = njit_predict_ghost_pos(
        int(ctx.ghost_x2[0]), int(ctx.ghost_y2[0]), int(ctx.ghost_scared[0]), a
    )
    return a, int(px2), int(py2)


def _binary_entropy(p: float) -> float:
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


# ── (a) Bayesian posterior ──────────────────────────────────────────────────
class TestPosterior:
    def test_likelihood_ratio_is_exactly_2_6_and_0_2(self):
        """n_legal=3, n_best=1 → P(best|Dir)/P(best|Rand) = 2.6, others 0.2."""
        ctx = _stationary_probe()
        legal, probs = _dir_probs(ctx, p_dir=1.0)
        gx2, gy2, px2, py2 = _geometry(ctx)
        best_dist, n_best = njit_ghost_best_set(gx2, gy2, px2, py2, 0, legal)
        assert len(legal) == 3 and n_best == 1

        uniform = 1.0 / 3.0
        assert abs(probs.sum() - 1.0) < 1e-12
        for i, a in enumerate(legal):
            ratio = probs[i] / uniform
            if _dist_of(ctx, int(a)) == best_dist:
                assert abs(probs[i] - (GHOST_PROB_ATTACK + (1.0 - GHOST_PROB_ATTACK) * uniform)) < 1e-12
                assert abs(ratio - 2.6) < 1e-12
            else:
                assert abs(ratio - 0.2) < 1e-12

    def test_posterior_converges_to_random(self):
        """Ghost actually plays uniformly → posterior piles up on Random (clamps at 0.02)."""
        ctx = _stationary_probe()
        legal = legal_ghost_actions(ctx, 0)
        uniform = np.full(len(legal), 1.0 / len(legal))
        rng = np.random.default_rng(7)

        tr = GhostBeliefTracker(num_ghosts=1, forgetting=DEFAULT_FORGETTING)
        tr.remember_context(ctx)
        n_obs = 800
        for _ in range(n_obs):
            a, px2, py2 = _sample_ghost_action(ctx, uniform, rng)
            assert tr.observe(0, px2, py2, a), "every predicted-position observation must be accepted"

        assert int(tr.n_updates[0]) == n_obs
        assert int(tr.n_skipped[0]) == 0
        assert tr.p_dir[0] < 0.05, f"posterior did not converge to Random: {tr.p_dir[0]}"

    def test_posterior_converges_to_directional(self):
        """Ghost actually plays Directional → posterior piles up on Directional (0.98)."""
        ctx = _stationary_probe()
        legal, probs = _dir_probs(ctx, p_dir=1.0)
        rng = np.random.default_rng(11)

        tr = GhostBeliefTracker(num_ghosts=1, forgetting=DEFAULT_FORGETTING)
        tr.remember_context(ctx)
        n_obs = 800
        for _ in range(n_obs):
            a, px2, py2 = _sample_ghost_action(ctx, probs, rng)
            assert tr.observe(0, px2, py2, a)

        assert int(tr.n_updates[0]) == n_obs
        assert tr.p_dir[0] > 0.9, f"posterior did not converge to Directional: {tr.p_dir[0]}"

    def test_entropy_strictly_decreases_and_matches_formula(self):
        """Always-observed best action → posterior strictly up, entropy strictly down."""
        ctx = _stationary_probe()
        legal, probs = _dir_probs(ctx, p_dir=1.0)
        best = int(legal[int(np.argmax(probs))])
        px2, py2 = njit_predict_ghost_pos(
            int(ctx.ghost_x2[0]), int(ctx.ghost_y2[0]), int(ctx.ghost_scared[0]), best
        )

        tr = GhostBeliefTracker(num_ghosts=1, forgetting=1.0)  # no pull-back to 0.5
        tr.remember_context(ctx)
        assert abs(tr.entropy() - 1.0) < 1e-12, "an uninformative prior must have 1 bit of entropy"

        ps, hs = [float(tr.p_dir[0])], [tr.entropy()]
        for _ in range(4):
            assert tr.observe(0, int(px2), int(py2), best)
            ps.append(float(tr.p_dir[0]))
            hs.append(tr.entropy())

        assert all(b > a for a, b in zip(ps, ps[1:])), ps
        assert all(b < a for a, b in zip(hs, hs[1:])), hs
        for p, h in zip(ps, hs):
            assert abs(h - _binary_entropy(p)) < 1e-12

    def test_forgetting_pulls_posterior_toward_prior(self):
        """The `forgetting` factor is exactly the exponential prior-mixing step."""
        ctx = _stationary_probe()
        legal, probs = _dir_probs(ctx, p_dir=1.0)
        best = int(legal[int(np.argmax(probs))])
        px2, py2 = njit_predict_ghost_pos(
            int(ctx.ghost_x2[0]), int(ctx.ghost_y2[0]), int(ctx.ghost_scared[0]), best
        )
        l_dir = float(probs[int(np.argmax(probs))])
        l_rand = 1.0 / len(legal)

        def posterior(forgetting: float, n_obs: int = 3) -> float:
            tr = GhostBeliefTracker(num_ghosts=1, forgetting=forgetting)
            tr.remember_context(ctx)
            for _ in range(n_obs):
                assert tr.observe(0, int(px2), int(py2), best)
            return float(tr.p_dir[0])

        # Explicit Bayes recursion, step by step, for forgetting=0.98.
        p = 0.5
        for _ in range(3):
            prior = 0.98 * p + 0.02 * 0.5
            p = prior * l_dir / (prior * l_dir + (1.0 - prior) * l_rand)
        assert abs(posterior(0.98) - p) < 1e-12

        # forgetting=1.0 must be at least as confident (no pull-back to 0.5).
        assert posterior(1.0) > posterior(0.98)

    def test_clamp_bounds_are_0_02_and_0_98(self):
        """Sustained evidence saturates at exactly [PROB_EDGE, 1 - PROB_EDGE]."""
        ctx = _stationary_probe()
        legal, probs = _dir_probs(ctx, p_dir=1.0)
        best = int(legal[int(np.argmax(probs))])
        others = [int(a) for i, a in enumerate(legal) if i != int(np.argmax(probs))]

        def run(action: int) -> float:
            px2, py2 = njit_predict_ghost_pos(
                int(ctx.ghost_x2[0]), int(ctx.ghost_y2[0]), int(ctx.ghost_scared[0]), action
            )
            tr = GhostBeliefTracker(num_ghosts=1, forgetting=1.0)
            tr.remember_context(ctx)
            for _ in range(300):
                assert tr.observe(0, int(px2), int(py2), action)
            return float(tr.p_dir[0])

        assert run(best) == pytest.approx(1.0 - PROB_EDGE, abs=1e-12)
        assert run(others[0]) == pytest.approx(PROB_EDGE, abs=1e-12)
        assert PROB_EDGE == 0.02

    def test_observation_rejection(self):
        """Mismatched position / illegal action / missing context are all rejected."""
        ctx = _stationary_probe()
        legal, probs = _dir_probs(ctx, p_dir=1.0)
        best = int(legal[int(np.argmax(probs))])
        px2, py2 = njit_predict_ghost_pos(
            int(ctx.ghost_x2[0]), int(ctx.ghost_y2[0]), int(ctx.ghost_scared[0]), best
        )

        tr = GhostBeliefTracker(num_ghosts=1)
        assert tr.observe(0, int(px2), int(py2), best) is False, "no context yet → reject"
        assert int(tr.n_updates[0]) == 0

        tr.remember_context(ctx)
        # position mismatch (eaten / respawned ghost)
        assert tr.observe(0, int(px2) + 2, int(py2), best) is False
        assert int(tr.n_skipped[0]) == 1
        # direction that is not legal for this ghost
        illegal = [a for a in range(4) if a not in {int(x) for x in legal}]
        if illegal:
            assert tr.observe(0, int(px2), int(py2), illegal[0]) is False
        # out-of-range index
        assert tr.observe(1, int(px2), int(py2), best) is False
        assert abs(float(tr.p_dir[0]) - 0.5) < 1e-12, "rejected observations must not move the posterior"


def _dist_of(ctx, action_idx: int) -> int:
    """Manhattan distance (doubled coords) after `action_idx` — local helper."""
    from inference.ghost_belief import njit_ghost_step_distance

    gx2, gy2, px2, py2 = _geometry(ctx)
    return int(njit_ghost_step_distance(gx2, gy2, px2, py2, int(ctx.ghost_scared[0]), action_idx))


# ── (b) parity with the real CS188 DirectionalGhost ─────────────────────────
class TestDirectionalParity:
    def test_matches_real_directional_ghost_get_distribution(self):
        """`ghost_action_probs_njit(p_dir=1.0)` == `DirectionalGhost.getDistribution`."""
        game = _make_game(LAYOUT, ghostAgents.DirectionalGhost)
        state = game.state
        lay = _make_flat_state(LAYOUT)
        flat_lay = lay.layout
        flat_lay_cells = flat_lay.num_cells

        pac_cell = int(lay.pac_cell)
        pac_xy = (int(flat_lay.idx_to_coord[pac_cell, 0]), int(flat_lay.idx_to_coord[pac_cell, 1]))
        dirs = [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST, Directions.STOP]

        # Ghost 0 in the reference engine is agentStates[1]. The distribution only
        # depends on the agent index, so a fresh DirectionalGhost(1) is the reference.
        real_ghost = ghostAgents.DirectionalGhost(1)

        checked = 0
        for cell in range(flat_lay_cells):
            x = int(flat_lay.idx_to_coord[cell, 0])
            y = int(flat_lay.idx_to_coord[cell, 1])
            for gdir in range(5):
                for scared in (0, 1, 12):
                    state.data.agentStates[1] = AgentState(Configuration((x, y), dirs[gdir]), False)
                    state.data.agentStates[1].scaredTimer = scared
                    state.data.agentStates[0] = AgentState(Configuration(pac_xy, Directions.STOP), True)

                    legal_ref = state.getLegalActions(1)
                    if not legal_ref:
                        continue

                    # Our model's legal set, from the same (cell, dir) via the flat model.
                    probe = clone_flat_state(lay)
                    probe.num_ghosts = 1
                    probe.ghost_x2[0] = x << 1
                    probe.ghost_y2[0] = y << 1
                    probe.ghost_dir[0] = gdir
                    probe.ghost_scared[0] = scared
                    legal_ours = legal_ghost_actions(probe, 0)
                    if len(legal_ours) == 0:
                        continue

                    names_ref = {str(a) for a in legal_ref}
                    names_ours = {ACTION_NAMES[int(i)] for i in legal_ours}
                    assert names_ours == names_ref, f"legal set mismatch at {(x, y)} dir={gdir} scared={scared}"

                    ref = real_ghost.getDistribution(state)
                    ref_by_name = {str(k): float(v) for k, v in ref.items()}
                    probs = ghost_action_probs_njit(
                        x << 1, y << 1, pac_xy[0] << 1, pac_xy[1] << 1, scared, legal_ours, 1.0
                    )
                    assert abs(probs.sum() - 1.0) < 1e-12
                    for i, a in enumerate(legal_ours):
                        expected = ref_by_name[ACTION_NAMES[int(a)]]
                        assert abs(probs[i] - expected) < 1e-12, (
                            f"prob mismatch at {(x, y)} dir={gdir} scared={scared} "
                            f"action={ACTION_NAMES[int(a)]}: {probs[i]} != {expected}"
                        )
                    checked += 1

        assert checked > 100, f"parity test only checked {checked} cases"


# ── (c) kernel wiring ───────────────────────────────────────────────────────
def _kernel_setup(layout_name: str = LAYOUT, num_ghosts: int = 1):
    flat = _make_flat_state(layout_name)
    flat.num_ghosts = num_ghosts
    ff = FoodField(flat.layout)
    ff.update(flat.food)
    weights = make_default_weights()
    legal = legal_pacman_actions(flat, include_stop=False)
    return flat, ff, weights, legal


class TestKernelMixture:
    def test_p_dir_zero_is_bit_identical_to_uniform(self):
        """`p_dir = 0` (both spellings) must reproduce the pre-P7 kernel exactly."""
        flat, ff, w, legal = _kernel_setup()
        depth = 2
        q_base, n_base, to_base = search_root_depth_njit(flat, legal, depth, False, 500000, ff, w)

        q_zero, n_zero, to_zero = search_root_depth_njit(
            flat, legal, depth, False, 500000, ff, w, ghost_p_dir=np.zeros(4), use_mixture=True
        )
        q_nomix, n_nomix, _ = search_root_depth_njit(
            flat, legal, depth, False, 500000, ff, w, ghost_p_dir=np.array([0.98]), use_mixture=False
        )

        assert q_base is not None and not to_base
        assert q_zero == q_base, "p_dir == 0 must not change any Q value"
        assert n_zero == n_base and to_zero == to_base
        assert q_nomix == q_base, "use_mixture=False must ignore ghost_p_dir"
        assert n_nomix == n_base

    def test_positive_p_dir_changes_the_expectation(self):
        """A genuine mixture must alter at least one root Q value."""
        flat, ff, w, legal = _kernel_setup()
        # Put ghost 0 where it has >= 2 legal actions and a strict best set, so the
        # Directional distribution really differs from uniform.
        lay = flat.layout
        flat.ghost_scared[:] = 0
        flat.ghost_dir[0] = 4
        placed = False
        order = sorted(
            (c for c in range(lay.num_cells) if c != int(flat.pac_cell)),
            key=lambda c: int(lay.dist_cell[int(flat.pac_cell), c]) if int(lay.dist_cell[int(flat.pac_cell), c]) >= 0 else 10**6,
        )
        for cell in order:
            flat.ghost_x2[0] = int(lay.idx_to_coord[cell, 0]) << 1
            flat.ghost_y2[0] = int(lay.idx_to_coord[cell, 1]) << 1
            lg = legal_ghost_actions(flat, 0)
            if len(lg) < 2:
                continue
            gx2, gy2, px2, py2 = _geometry(flat)
            _, n_best = njit_ghost_best_set(gx2, gy2, px2, py2, 0, lg)
            if n_best >= len(lg):
                continue  # mixture collapses to uniform → no information
            placed = True
            break
        assert placed, "no informative ghost placement found"

        depth = 2
        q_base, _, _ = search_root_depth_njit(flat, legal, depth, False, 500000, ff, w)
        q_mix, _, _ = search_root_depth_njit(
            flat, legal, depth, False, 500000, ff, w, ghost_p_dir=np.array([0.98]), use_mixture=True
        )
        assert q_base is not None and q_mix is not None
        diffs = [abs(q_mix[a] - q_base[a]) for a in q_base]
        assert max(diffs) > 1e-9, f"mixture left every Q value unchanged: {q_base}"

    def test_short_p_dir_is_zero_padded(self):
        """A `p_dir` shorter than `num_ghosts` must behave as zero-padding, not crash."""
        flat, ff, w, legal = _kernel_setup("mediumClassic", num_ghosts=2)
        assert flat.num_ghosts >= 2
        depth = 2
        q_short, n_short, _ = search_root_depth_njit(
            flat, legal, depth, False, 500000, ff, w, ghost_p_dir=np.array([0.98]), use_mixture=True
        )
        q_pad, n_pad, _ = search_root_depth_njit(
            flat, legal, depth, False, 500000, ff, w, ghost_p_dir=np.array([0.98, 0.0, 0.0, 0.0]), use_mixture=True
        )
        assert q_short is not None
        assert q_short == q_pad, "ghosts beyond the array must fall back to uniform"
        assert n_short == n_pad


# ── (d) plumbing: ablation flag, sizing, shared memory, worker ──────────────
class TestPlumbing:
    def test_no_inference_ablation_flag(self):
        agent = E6SyncTopologyExpectimaxAgent(ablate=("no_inference",))
        assert agent.use_inference is False
        assert len(agent.p_dir_vec) == 0
        default_agent = E6SyncTopologyExpectimaxAgent()
        assert default_agent.use_inference is True

    def test_register_initial_state_sizes_posterior(self):
        state = _make_game(LAYOUT).state
        agent = E6SyncTopologyExpectimaxAgent()
        agent.registerInitialState(state)
        n_ghosts = len(state.getGhostStates())
        assert agent.belief.num_ghosts == n_ghosts
        assert len(agent.p_dir_vec) == n_ghosts
        assert np.allclose(agent.p_dir_vec, 0.5)

    def test_shm_p_dir_roundtrip(self):
        from edge.shm_v2 import (
            HEADER_HAS_P_DIR,
            NUM_HEADER_SLOTS,
            SharedMemoryBridgeV2,
        )
        from evaluator.maze_distance import get_maze_distance_cache

        assert NUM_HEADER_SLOTS == 34 and HEADER_HAS_P_DIR == 33

        state = _make_game(LAYOUT).state
        walls = state.getWalls()
        width, height = walls.width, walls.height
        walls_mask = np.asarray(walls.data, dtype=np.uint8)
        dist_grid = get_maze_distance_cache(state).grid
        spawns = [(int(g.getPosition()[0]), int(g.getPosition()[1])) for g in state.getGhostStates()]
        num_g = len(state.getGhostStates())

        shm = SharedMemoryBridgeV2(num_workers=1, create=True)
        try:
            shm.configure_layout(width, height, walls_mask, dist_grid)
            # (1) nothing published yet → None, flag 0
            shm.write_state_snapshot(state, 1, spawns, node_budget=1000)
            assert int(shm.header_view[HEADER_HAS_P_DIR]) == 0
            _, _, snap0, _ = shm.read_state_snapshot()
            assert snap0 is not None and snap0["p_dir"] is None

            # (2) a published posterior, including the legal value 0.0
            published = np.linspace(0.0, 0.5, num_g)
            shm.write_state_snapshot(state, 2, spawns, node_budget=1000, p_dir=published)
            assert int(shm.header_view[HEADER_HAS_P_DIR]) == 1
            _, _, snap1, _ = shm.read_state_snapshot()
            assert snap1 is not None
            assert snap1["p_dir"] is not None
            assert np.array_equal(snap1["p_dir"], published)

            # (3) a later publish without p_dir re-publishes the cached posterior
            shm.write_state_snapshot(state, 3, spawns, node_budget=1000)
            _, _, snap2, _ = shm.read_state_snapshot()
            assert np.array_equal(snap2["p_dir"], published)

            # (4) truncation to MAX_GHOSTS is the documented behaviour (no exception)
            shm.write_state_snapshot(state, 4, spawns, node_budget=1000, p_dir=np.full(12, 0.25))
            _, _, snap3, _ = shm.read_state_snapshot()
            assert np.allclose(snap3["p_dir"], 0.25)
        finally:
            shm.close_and_unlink()

    def test_worker_consumes_published_p_dir(self):
        """`_ponder_actions` must accept a snapshot carrying `p_dir` and store TT entries."""
        from edge.shm_v2 import SharedMemoryBridgeV2
        from edge.tt_shm import TranspositionTableSHM
        from edge.worker_v2 import _ponder_actions
        from evaluator.maze_distance import get_maze_distance_cache

        state = _make_game(LAYOUT).state
        walls = state.getWalls()
        width, height = walls.width, walls.height
        walls_mask = np.asarray(walls.data, dtype=np.uint8)
        dist_grid = get_maze_distance_cache(state).grid
        spawns = [(int(g.getPosition()[0]), int(g.getPosition()[1])) for g in state.getGhostStates()]
        num_g = len(state.getGhostStates())

        shm = SharedMemoryBridgeV2(num_workers=1, create=True)
        tt = TranspositionTableSHM(create=True)
        try:
            shm.configure_layout(width, height, walls_mask, dist_grid)
            shm.write_state_snapshot(
                state,
                1,
                spawns,
                node_budget=5000,
                is_post_decision=False,
                p_dir=np.full(num_g, 0.42, dtype=np.float64),
            )
            _, sid, snapshot, weights = shm.read_state_snapshot()
            assert snapshot is not None
            assert np.allclose(snapshot["p_dir"], 0.42)

            _ponder_actions(shm, tt, snapshot["hash"], snapshot, weights, expected_seq=sid)
            stored = int(np.sum(tt._data[:, 1] != 0))
            assert stored > 0, "worker should have written TT entries with a mixture chance model"
        finally:
            shm.close_and_unlink()
            tt.close_and_unlink()
