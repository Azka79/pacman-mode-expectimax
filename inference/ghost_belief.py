"""P7: Bayesian ghost-type inference — posterior over {Random, Directional}.

The agent never sees a ghost's *type*; it only sees the action the ghost took. This
module keeps a per-ghost posterior ``p_dir = P(type = Directional | observations so far)``
and turns it into the *chance-node distribution actually used by the search kernel*:

    P(a) = p_dir * P(a | Directional) + (1 - p_dir) * P(a | Random)

so the mixture is the chance model itself, not an external score bonus.

Likelihoods
-----------
* ``Random``      : ``P(a | Random) = 1 / |L|`` over the legal non-reversing actions ``L``.
* ``Directional`` : mirrors ``berkeley_engine/ghostAgents.py::DirectionalGhost`` exactly.

      newPos(a) = pos + directionToVector(a, speed),  speed = 0.5 if scared else 1.0
      best      = argmin_a manhattanDistance(newPos(a), pacman)          (attacking)
                = argmax_a manhattanDistance(newPos(a), pacman)          (scared)
      P(a|Dir)  = bestProb / |best| * 1[a in best] + (1 - bestProb) / |L|

  with ``bestProb = prob_attack`` (0.8) or ``prob_scaredFlee`` (0.8).

Coordinate conventions
----------------------
Everything is computed in *doubled* coordinates (``x2 = 2x``), which is the engine's
integer representation of the 0.5-step frightened ghost speed. Manhattan distances are
exactly scaled by 2, so ``argmin``/``argmax``/ties match the float CS188 computation
bit-for-bit (no rounding, no tie flips).

Observation point
-----------------
The tracker is fed the state *after* Pac-Man's move and *before* the ghosts move of the
same tick, plus the direction each ghost actually took (``ghostState.configuration.direction``)
and its resulting position on the next tick. Observations whose predicted post-move
position does not match the observed one (eaten / respawned / game-over outliers) are
discarded rather than mis-attributed.

Honest expectation
------------------
Under the main evaluation protocol the ghosts are ``RandomGhost``, so the posterior
converges to ``p_dir -> 0`` and the mixture collapses back to the uniform ``1/|L|``
chance node: the win-rate gain over E6/E7 is ~0 by construction. The value of P7 is
(i) the ``DirectionalGhost`` generalization table, and (ii) evidence that the agent does
not overfit a single ghost type. It is *not* a win-rate contribution under RandomGhost.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from engine.forward_model import _njit_legal_ghost
from engine.layout_compiler import ACTION_TO_IDX, DELTAS_STEP1, DELTAS_STEP2

# ── Constants ────────────────────────────────────────────────────────────────
#: `DirectionalGhost.__init__` defaults (berkeley_engine/ghostAgents.py). Kept as plain
#: module-level floats so the Numba kernels can read them as compile-time constants
#: without importing the Berkeley package (which is only on sys.path inside the runner).
GHOST_PROB_ATTACK = 0.8
GHOST_PROB_SCARED_FLEE = 0.8

#: Posterior floor/ceiling — prevents a single unlucky observation from hard-zeroing a
#: hypothesis (which would make the agent unrecoverable if the ghost type is mis-set).
PROB_EDGE = 0.02

#: Exponential forgetting factor applied to the prior before each Bayes update.
#: DirectionalGhost is stationary, but a *global* policy switch (or a layout change) should
#: not be remembered forever: p' = f * p + (1 - f) * 0.5. 0.98 ⇒ ~50-tick half-life.
DEFAULT_FORGETTING = 0.98


# ── Numba helpers (shared by the search kernel and the tracker) ───────────────
@njit(cache=True)
def njit_ghost_step_distance(
    gx2: int,
    gy2: int,
    px2: int,
    py2: int,
    scared: int,
    action_idx: int,
) -> int:
    """Manhattan distance (doubled coords) from the ghost's *post-move* cell to Pac-Man.

    `scared` selects the frightened ghost speed: 1 doubled unit while the scared timer is
    running, 2 doubled units otherwise — exactly CS188's 0.5 / 1.0 grid speed.
    """
    if scared > 0:
        dx2 = int(DELTAS_STEP1[action_idx, 0])
        dy2 = int(DELTAS_STEP1[action_idx, 1])
    else:
        dx2 = int(DELTAS_STEP2[action_idx, 0])
        dy2 = int(DELTAS_STEP2[action_idx, 1])
    return abs(gx2 + dx2 - px2) + abs(gy2 + dy2 - py2)


@njit(cache=True)
def njit_ghost_best_set(
    gx2: int,
    gy2: int,
    px2: int,
    py2: int,
    scared: int,
    legal: np.ndarray,
) -> tuple[int, int]:
    """Return ``(best_dist, n_best)`` for the DirectionalGhost `best` action set.

    ``best`` minimises distance when attacking and maximises it when scared. Ties are
    counted (``n_best``) because CS188 spreads ``bestProb`` uniformly over all of them.
    """
    n = len(legal)
    if n == 0:
        return 0, 0
    best = njit_ghost_step_distance(gx2, gy2, px2, py2, scared, int(legal[0]))
    for i in range(1, n):
        d = njit_ghost_step_distance(gx2, gy2, px2, py2, scared, int(legal[i]))
        if scared > 0:
            if d > best:
                best = d
        else:
            if d < best:
                best = d
    n_best = 0
    for i in range(n):
        if njit_ghost_step_distance(gx2, gy2, px2, py2, scared, int(legal[i])) == best:
            n_best += 1
    return best, n_best


@njit(cache=True)
def njit_ghost_mixture_prob(
    gx2: int,
    gy2: int,
    px2: int,
    py2: int,
    scared: int,
    legal: np.ndarray,
    i: int,
    best_dist: int,
    n_best: int,
    p_dir: float,
    prob_best: float,
) -> float:
    """``P(a_i) = p_dir * P(a_i|Directional) + (1 - p_dir) / |L|``.

    ``best_dist`` / ``n_best`` are precomputed once per chance node by the caller
    (`njit_ghost_best_set`) so this stays allocation-free in the search hot loop.
    Returns the plain uniform ``1/|L|`` when ``p_dir <= 0`` (posterior says Random).
    """
    n = len(legal)
    if n <= 0:
        return 0.0
    uniform = 1.0 / float(n)
    if p_dir <= 0.0:
        return uniform

    dir_p = (1.0 - prob_best) * uniform
    if n_best > 0:
        d = njit_ghost_step_distance(gx2, gy2, px2, py2, scared, int(legal[i]))
        if d == best_dist:
            dir_p += prob_best / float(n_best)
    return p_dir * dir_p + (1.0 - p_dir) * uniform


@njit(cache=True)
def njit_ghost_dir_likelihood(
    gx2: int,
    gy2: int,
    px2: int,
    py2: int,
    scared: int,
    legal: np.ndarray,
    action_idx: int,
    prob_best: float,
) -> float:
    """``P(a = action_idx | Directional)``; 0.0 if the action is not legal."""
    n = len(legal)
    if n <= 0:
        return 0.0
    pos = -1
    for i in range(n):
        if int(legal[i]) == action_idx:
            pos = i
            break
    if pos < 0:
        return 0.0
    best_dist, n_best = njit_ghost_best_set(gx2, gy2, px2, py2, scared, legal)
    uniform = 1.0 / float(n)
    dir_p = (1.0 - prob_best) * uniform
    if n_best > 0:
        d = njit_ghost_step_distance(gx2, gy2, px2, py2, scared, action_idx)
        if d == best_dist:
            dir_p += prob_best / float(n_best)
    return dir_p


@njit(cache=True)
def njit_predict_ghost_pos(gx2: int, gy2: int, timer: int, action_idx: int) -> tuple[int, int]:
    """Exact `_njit_step_ghost` position update (no death check) for observation filtering."""
    if timer > 0:
        nx = gx2 + int(DELTAS_STEP1[action_idx, 0])
        ny = gy2 + int(DELTAS_STEP1[action_idx, 1])
    else:
        nx = gx2 + int(DELTAS_STEP2[action_idx, 0])
        ny = gy2 + int(DELTAS_STEP2[action_idx, 1])
    # GhostRules.decrementTimer: snap to nearestPoint(pos) == int(pos + 0.5)
    if timer == 1:
        nx = ((nx + 1) >> 1) << 1
        ny = ((ny + 1) >> 1) << 1
    return nx, ny


def ghost_action_probs_njit(
    gx2: int,
    gy2: int,
    px2: int,
    py2: int,
    scared: int,
    legal: np.ndarray,
    p_dir: float,
    prob_best: float = -1.0,
) -> np.ndarray:
    """Allocating wrapper: the full chance distribution over ``legal`` actions.

    Used by tests / diagnostics. With ``p_dir = 1.0`` it reproduces
    ``DirectionalGhost.getDistribution`` exactly (probability sums to 1).
    """
    n = len(legal)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    if prob_best < 0.0:
        prob_best = GHOST_PROB_SCARED_FLEE if scared > 0 else GHOST_PROB_ATTACK
    if p_dir <= 0.0:
        out[:] = 1.0 / float(n)
        return out
    best_dist, n_best = njit_ghost_best_set(gx2, gy2, px2, py2, scared, legal)
    for i in range(n):
        out[i] = njit_ghost_mixture_prob(
            gx2, gy2, px2, py2, scared, legal, i, best_dist, n_best, p_dir, prob_best
        )
    return out


def make_action_context(flat_state, action_idx: int):
    """Return ``step_pacman_in_place(clone(flat))`` — Pac-Man moved, ghosts not yet.

    This is the state at which CS188 calls ``ghost.getAction`` inside a tick, i.e. the
    correct context for (a) computing a ghost's legal set / distances and (b) predicting
    the ghost's post-move position.
    """
    from engine.forward_model import clone_flat_state, step_pacman_in_place

    ctx = clone_flat_state(flat_state)
    step_pacman_in_place(ctx, int(action_idx))
    return ctx


# ── Tracker ─────────────────────────────────────────────────────────────────
class GhostBeliefTracker:
    """Per-ghost Bayesian posterior over ``{Random, Directional}``.

    Parameters
    ----------
    num_ghosts : int
        Number of ghosts in the layout. The posterior starts at 0.5 (maximum entropy).
    forgetting : float
        Expoential forgetting factor in (0, 1]; the prior is pulled toward 0.5 by
        ``1 - forgetting`` before each update (default 0.98).
    """

    __slots__ = (
        "num_ghosts",
        "forgetting",
        "p_dir",
        "n_updates",
        "n_skipped",
        "_context",
    )

    def __init__(self, num_ghosts: int, forgetting: float = DEFAULT_FORGETTING) -> None:
        self.num_ghosts = int(num_ghosts)
        self.forgetting = float(forgetting)
        self.p_dir = np.full(self.num_ghosts, 0.5, dtype=np.float64)
        self.n_updates = np.zeros(self.num_ghosts, dtype=np.int64)
        self.n_skipped = np.zeros(self.num_ghosts, dtype=np.int64)
        self._context = None

    # -- lifecycle ---------------------------------------------------------
    def reset(self) -> None:
        """Return to the uninformative prior (new episode / new layout)."""
        self.p_dir[:] = 0.5
        self.n_updates[:] = 0
        self.n_skipped[:] = 0
        self._context = None

    def set_num_ghosts(self, num_ghosts: int) -> None:
        """Re-size for a different layout (called from `registerInitialState`)."""
        num_ghosts = int(num_ghosts)
        if num_ghosts == self.num_ghosts and len(self.p_dir) == num_ghosts:
            self.reset()
            return
        self.num_ghosts = num_ghosts
        self.p_dir = np.full(num_ghosts, 0.5, dtype=np.float64)
        self.n_updates = np.zeros(num_ghosts, dtype=np.int64)
        self.n_skipped = np.zeros(num_ghosts, dtype=np.int64)
        self._context = None

    # -- observation -------------------------------------------------------
    def remember_context(self, context) -> None:
        """Store the post-Pac-Man-move / pre-ghost-move state of the current tick."""
        self._context = context

    def last_context(self):
        return self._context

    def observe(self, g_idx: int, observed_x2: int, observed_y2: int, observed_dir_idx: int) -> bool:
        """Bayes-update ghost ``g_idx``; returns True if the observation was used.

        Requires a stored context (`remember_context`). The observation is *rejected* when
        the ghost's predicted post-move position does not match the observed one, which
        filters out eaten/respawned ghosts and any game-over tail.
        """
        ctx = self._context
        if ctx is None or g_idx < 0 or g_idx >= self.num_ghosts:
            return False
        if g_idx >= len(ctx.ghost_x2):
            self.n_skipped[g_idx] += 1
            return False

        timer = int(ctx.ghost_scared[g_idx])
        gx2 = int(ctx.ghost_x2[g_idx])
        gy2 = int(ctx.ghost_y2[g_idx])
        gdir = int(ctx.ghost_dir[g_idx])

        legal = _njit_legal_ghost(gx2, gy2, gdir, ctx.layout.cell_to_idx, ctx.layout.nbr)
        a_idx = int(observed_dir_idx)
        if len(legal) == 0:
            self.n_skipped[g_idx] += 1
            return False

        # (a) the observed action must be legal for this ghost in this context
        is_legal = False
        for i in range(len(legal)):
            if int(legal[i]) == a_idx:
                is_legal = True
                break
        if not is_legal:
            self.n_skipped[g_idx] += 1
            return False

        # (b) the observed position must equal the deterministic prediction
        pred_x2, pred_y2 = njit_predict_ghost_pos(gx2, gy2, timer, a_idx)
        if int(observed_x2) != pred_x2 or int(observed_y2) != pred_y2:
            self.n_skipped[g_idx] += 1
            return False

        # likelihoods under both hypotheses
        n_legal = len(legal)
        l_rand = 1.0 / float(n_legal)
        prob_best = GHOST_PROB_SCARED_FLEE if timer > 0 else GHOST_PROB_ATTACK
        px2 = int(ctx.layout.idx_to_coord[ctx.pac_cell, 0]) << 1
        py2 = int(ctx.layout.idx_to_coord[ctx.pac_cell, 1]) << 1
        l_dir = njit_ghost_dir_likelihood(gx2, gy2, px2, py2, timer, legal, a_idx, prob_best)

        prior = self.forgetting * float(self.p_dir[g_idx]) + (1.0 - self.forgetting) * 0.5
        num = prior * l_dir
        den = num + (1.0 - prior) * l_rand
        post = 0.5 if den <= 0.0 else num / den
        self.p_dir[g_idx] = min(1.0 - PROB_EDGE, max(PROB_EDGE, post))
        self.n_updates[g_idx] += 1
        return True

    # -- read-out ----------------------------------------------------------
    def vector(self) -> np.ndarray:
        """Per-ghost posterior as a float64 array (the kernel's ``ghost_p_dir`` input)."""
        return self.p_dir

    def entropy(self) -> float:
        """Mean binary entropy of the posterior in bits (1.0 = no information)."""
        if self.num_ghosts <= 0:
            return 0.0
        total = 0.0
        for i in range(self.num_ghosts):
            p = float(self.p_dir[i])
            p = min(1.0 - 1e-12, max(1e-12, p))
            total += -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
        return total / float(self.num_ghosts)

    def summary(self) -> dict:
        """Diagnostics for telemetry / tests."""
        return {
            "p_dir": self.p_dir.copy(),
            "entropy": self.entropy(),
            "n_updates": self.n_updates.copy(),
            "n_skipped": self.n_skipped.copy(),
        }


def direction_name_to_idx(direction) -> int:
    """Map a CS188 direction object/string to the engine action index (Stop fallback)."""
    name = getattr(direction, "name", None)
    if name is None:
        name = str(direction)
    name = name.replace("Directions.", "").strip()
    return int(ACTION_TO_IDX.get(name, 4))
