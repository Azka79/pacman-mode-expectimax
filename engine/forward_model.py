"""CS188-Faithful Flat Forward Model with Numba @njit Acceleration (Phase P1).

Strictly implements all rules from `berkeley_engine/pacman.py` and `game.py`:
- Turn sequence: Pac-Man (0), then Ghosts 1..G sequentially.
- Ghost speeds: 1.0 active (2 units in doubled coords), 0.5 scared (1 unit in doubled coords).
- Mid-edge continuation: Ghosts at fractional coords ((gx2 & 1) or (gy2 & 1)) MUST continue
  their current direction until reaching an integer grid intersection.
- Ghost legal moves at grid intersections: No Stop, no reverse direction unless dead-end (deg == 1).
- Scared timer snap: When scaredTimer == 1 prior to decrement, ghost snaps to nearestPoint(pos)
  which equals int(pos + 0.5) -> ((coord2 + 1) // 2) * 2 in doubled coordinates.
- Collision tolerance: Manhattan distance <= 0.7 in grid units (<= 1 in doubled units).
- Respawn: Eating a scared ghost (+200 pts) respawns it at start_pos with start_dir and timer=0.
"""

import numpy as np
from engine.layout_compiler import (
    CompiledLayout,
    get_compiled_layout,
    ACTION_TO_IDX,
    DELTAS_STEP1,
    DELTAS_STEP2,
    REVERSE_ACTION,
    CS188_SCARED_TIME,
    CS188_TIME_PENALTY,
)

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


@njit(cache=True)
def _njit_legal_pacman(
    pac_cell: int,
    nbr: np.ndarray,
    include_stop: bool = False,
) -> np.ndarray:
    """Returns array of legal action indices for Pac-Man in canonical order (N, S, E, W, [Stop])."""
    out = np.empty(5, dtype=np.int8)
    cnt = 0
    for a_idx in range(4):
        if nbr[pac_cell, a_idx] >= 0:
            out[cnt] = a_idx
            cnt += 1
    if include_stop:
        out[cnt] = 4
        cnt += 1
    return out[:cnt]


@njit(cache=True)
def _njit_legal_ghost(
    gx2: int,
    gy2: int,
    gdir: int,
    cell_to_idx: np.ndarray,
    nbr: np.ndarray,
) -> np.ndarray:
    """Returns array of legal action indices for a CS188 ghost at doubled coordinates (gx2, gy2)."""
    # 1. Mid-edge rule (game.py Actions.getPossibleActions):
    #    If ghost is half-way between two grid cells, its ONLY legal action is its current direction!
    if (gx2 & 1) != 0 or (gy2 & 1) != 0:
        out = np.empty(1, dtype=np.int8)
        out[0] = gdir
        return out

    cell_idx = cell_to_idx[gx2 >> 1, gy2 >> 1]
    rev_dir = REVERSE_ACTION[gdir] if 0 <= gdir < 4 else -1

    possible = np.empty(4, dtype=np.int8)
    non_rev = np.empty(4, dtype=np.int8)
    p_cnt = 0
    nr_cnt = 0

    for a_idx in range(4):
        if nbr[cell_idx, a_idx] >= 0:
            possible[p_cnt] = a_idx
            p_cnt += 1
            if a_idx != rev_dir:
                non_rev[nr_cnt] = a_idx
                nr_cnt += 1

    if nr_cnt > 0:
        return non_rev[:nr_cnt]
    return possible[:p_cnt]


@njit(cache=True)
def _njit_check_death_single_ghost(
    px2: int,
    py2: int,
    g_idx: int,
    ghost_x2: np.ndarray,
    ghost_y2: np.ndarray,
    ghost_dir: np.ndarray,
    ghost_scared: np.ndarray,
    ghost_start_x2: np.ndarray,
    ghost_start_y2: np.ndarray,
    ghost_start_dir: np.ndarray,
    score: int,
    win: int,
    lose: int,
) -> tuple[int, int, int]:
    """Checks collision between Pac-Man and ghost g_idx (Manhattan <= 0.7 <=> doubled dist <= 1)."""
    dist2 = abs(px2 - int(ghost_x2[g_idx])) + abs(py2 - int(ghost_y2[g_idx]))
    if dist2 <= 1:
        if ghost_scared[g_idx] > 0:
            score += 200
            ghost_x2[g_idx] = ghost_start_x2[g_idx]
            ghost_y2[g_idx] = ghost_start_y2[g_idx]
            ghost_dir[g_idx] = ghost_start_dir[g_idx]
            ghost_scared[g_idx] = 0
        else:
            if win == 0 and lose == 0:
                score -= 500
                lose = 1
    return score, win, lose


@njit(cache=True)
def _njit_step_pacman(
    action_idx: int,
    pac_cell: int,
    pac_dir: int,
    score: int,
    num_food: int,
    win: int,
    lose: int,
    food: np.ndarray,
    capsules_cell: np.ndarray,
    capsules_active: np.ndarray,
    num_capsules_total: int,
    num_ghosts: int,
    ghost_x2: np.ndarray,
    ghost_y2: np.ndarray,
    ghost_dir: np.ndarray,
    ghost_scared: np.ndarray,
    ghost_start_x2: np.ndarray,
    ghost_start_y2: np.ndarray,
    ghost_start_dir: np.ndarray,
    nbr: np.ndarray,
    idx_to_coord: np.ndarray,
) -> tuple[int, int, int, int, int, int]:
    """Executes PacmanRules.applyAction + GhostRules.checkDeath for all ghosts."""
    if action_idx < 4:
        next_cell = int(nbr[pac_cell, action_idx])
        if next_cell >= 0:
            pac_cell = next_cell
        pac_dir = action_idx
    else:
        pac_dir = 4

    # 1. Time penalty (-1)
    score -= CS188_TIME_PENALTY

    # 2. Consume food (+10, and +500 if all food eaten)
    if food[pac_cell] == 1:
        score += 10
        food[pac_cell] = 0
        num_food -= 1
        if num_food == 0 and lose == 0:
            score += 500
            win = 1

    # 3. Consume capsule (sets all ghosts scaredTimer = 40)
    for c_i in range(num_capsules_total):
        if capsules_active[c_i] == 1 and capsules_cell[c_i] == pac_cell:
            capsules_active[c_i] = 0
            for g_i in range(num_ghosts):
                ghost_scared[g_i] = CS188_SCARED_TIME

    # 4. Check collision against all ghosts (GhostRules.checkDeath(state, 0))
    px2 = int(idx_to_coord[pac_cell, 0]) << 1
    py2 = int(idx_to_coord[pac_cell, 1]) << 1
    for g_i in range(num_ghosts):
        score, win, lose = _njit_check_death_single_ghost(
            px2,
            py2,
            g_i,
            ghost_x2,
            ghost_y2,
            ghost_dir,
            ghost_scared,
            ghost_start_x2,
            ghost_start_y2,
            ghost_start_dir,
            score,
            win,
            lose,
        )

    return pac_cell, pac_dir, score, num_food, win, lose


@njit(cache=True)
def _njit_step_ghost(
    g_idx: int,
    action_idx: int,
    pac_cell: int,
    score: int,
    win: int,
    lose: int,
    ghost_x2: np.ndarray,
    ghost_y2: np.ndarray,
    ghost_dir: np.ndarray,
    ghost_scared: np.ndarray,
    ghost_start_x2: np.ndarray,
    ghost_start_y2: np.ndarray,
    ghost_start_dir: np.ndarray,
    idx_to_coord: np.ndarray,
) -> tuple[int, int, int]:
    """Executes GhostRules.applyAction + decrementTimer + checkDeath for ghost g_idx."""
    timer = int(ghost_scared[g_idx])
    # Speed is 0.5 (1 unit in doubled coords) when scaredTimer > 0, else 1.0 (2 units)
    if timer > 0:
        dx2 = int(DELTAS_STEP1[action_idx, 0])
        dy2 = int(DELTAS_STEP1[action_idx, 1])
    else:
        dx2 = int(DELTAS_STEP2[action_idx, 0])
        dy2 = int(DELTAS_STEP2[action_idx, 1])

    ghost_x2[g_idx] += dx2
    ghost_y2[g_idx] += dy2
    ghost_dir[g_idx] = action_idx

    # GhostRules.decrementTimer: if timer == 1, snap to nearestPoint(pos) = int(pos + 0.5)
    if timer == 1:
        ghost_x2[g_idx] = ((int(ghost_x2[g_idx]) + 1) >> 1) << 1
        ghost_y2[g_idx] = ((int(ghost_y2[g_idx]) + 1) >> 1) << 1
    if timer > 0:
        ghost_scared[g_idx] = timer - 1

    # GhostRules.checkDeath(state, ghostIndex)
    px2 = int(idx_to_coord[pac_cell, 0]) << 1
    py2 = int(idx_to_coord[pac_cell, 1]) << 1
    score, win, lose = _njit_check_death_single_ghost(
        px2,
        py2,
        g_idx,
        ghost_x2,
        ghost_y2,
        ghost_dir,
        ghost_scared,
        ghost_start_x2,
        ghost_start_y2,
        ghost_start_dir,
        score,
        win,
        lose,
    )
    return score, win, lose


class FlatState:
    """Lightweight flat array representation of a CS188 GameState (Zero-Copy / JIT-ready)."""

    __slots__ = (
        "layout",
        "pac_cell",
        "pac_dir",
        "score",
        "num_food",
        "win",
        "lose",
        "food",
        "num_capsules_total",
        "capsules_cell",
        "capsules_active",
        "num_ghosts",
        "ghost_x2",
        "ghost_y2",
        "ghost_dir",
        "ghost_scared",
        "ghost_start_x2",
        "ghost_start_y2",
        "ghost_start_dir",
    )

    def __init__(
        self,
        layout: CompiledLayout,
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
    ):
        self.layout = layout
        self.pac_cell = int(pac_cell)
        self.pac_dir = int(pac_dir)
        self.score = int(score)
        self.num_food = int(num_food)
        self.win = int(win)
        self.lose = int(lose)
        self.food = food
        self.num_capsules_total = int(num_capsules_total)
        self.capsules_cell = capsules_cell
        self.capsules_active = capsules_active
        self.num_ghosts = int(num_ghosts)
        self.ghost_x2 = ghost_x2
        self.ghost_y2 = ghost_y2
        self.ghost_dir = ghost_dir
        self.ghost_scared = ghost_scared
        self.ghost_start_x2 = ghost_start_x2
        self.ghost_start_y2 = ghost_start_y2
        self.ghost_start_dir = ghost_start_dir


def encode_berkeley_state(state, compiled_layout: CompiledLayout = None) -> FlatState:
    """Converts a Berkeley GameState into a FlatState preserving exact fractional positions & start states."""
    layout = compiled_layout if compiled_layout is not None else get_compiled_layout(state)

    px, py = state.getPacmanPosition()
    pac_cell = int(layout.cell_to_idx[int(round(px)), int(round(py))])
    pac_dir_str = state.getPacmanState().getDirection()
    pac_dir = ACTION_TO_IDX.get(pac_dir_str, 4)

    food_grid = state.getFood()
    food = np.zeros(layout.num_cells, dtype=np.uint8)
    for idx in range(layout.num_cells):
        cx, cy = int(layout.idx_to_coord[idx, 0]), int(layout.idx_to_coord[idx, 1])
        if food_grid[cx][cy]:
            food[idx] = 1
    num_food = int(np.sum(food))

    caps_list = state.getCapsules()
    num_c = len(caps_list)
    capsules_cell = np.empty(max(1, num_c), dtype=np.int16)
    capsules_active = np.zeros(max(1, num_c), dtype=np.uint8)
    for i, (cx, cy) in enumerate(caps_list):
        capsules_cell[i] = layout.cell_to_idx[int(cx), int(cy)]
        capsules_active[i] = 1

    ghost_states = state.getGhostStates()
    num_g = len(ghost_states)
    ghost_x2 = np.empty(num_g, dtype=np.int16)
    ghost_y2 = np.empty(num_g, dtype=np.int16)
    ghost_dir = np.empty(num_g, dtype=np.int8)
    ghost_scared = np.empty(num_g, dtype=np.int16)
    ghost_start_x2 = np.empty(num_g, dtype=np.int16)
    ghost_start_y2 = np.empty(num_g, dtype=np.int16)
    ghost_start_dir = np.empty(num_g, dtype=np.int8)

    for g_i, gs in enumerate(ghost_states):
        gx, gy = gs.getPosition()
        ghost_x2[g_i] = int(round(gx * 2.0))
        ghost_y2[g_i] = int(round(gy * 2.0))
        ghost_dir[g_i] = ACTION_TO_IDX.get(gs.getDirection(), 4)
        ghost_scared[g_i] = int(gs.scaredTimer)

        if hasattr(gs, "start") and gs.start is not None:
            sx, sy = gs.start.getPosition()
            sdir = ACTION_TO_IDX.get(gs.start.getDirection(), 4)
        else:
            sx, sy = gx, gy
            sdir = 4
        ghost_start_x2[g_i] = int(round(sx * 2.0))
        ghost_start_y2[g_i] = int(round(sy * 2.0))
        ghost_start_dir[g_i] = sdir

    return FlatState(
        layout=layout,
        pac_cell=pac_cell,
        pac_dir=pac_dir,
        score=int(state.getScore()),
        num_food=num_food,
        win=int(bool(state.isWin())),
        lose=int(bool(state.isLose())),
        food=food,
        num_capsules_total=num_c,
        capsules_cell=capsules_cell,
        capsules_active=capsules_active,
        num_ghosts=num_g,
        ghost_x2=ghost_x2,
        ghost_y2=ghost_y2,
        ghost_dir=ghost_dir,
        ghost_scared=ghost_scared,
        ghost_start_x2=ghost_start_x2,
        ghost_start_y2=ghost_start_y2,
        ghost_start_dir=ghost_start_dir,
    )


def clone_flat_state(s: FlatState) -> FlatState:
    return FlatState(
        layout=s.layout,
        pac_cell=s.pac_cell,
        pac_dir=s.pac_dir,
        score=s.score,
        num_food=s.num_food,
        win=s.win,
        lose=s.lose,
        food=s.food.copy(),
        num_capsules_total=s.num_capsules_total,
        capsules_cell=s.capsules_cell,
        capsules_active=s.capsules_active.copy(),
        num_ghosts=s.num_ghosts,
        ghost_x2=s.ghost_x2.copy(),
        ghost_y2=s.ghost_y2.copy(),
        ghost_dir=s.ghost_dir.copy(),
        ghost_scared=s.ghost_scared.copy(),
        ghost_start_x2=s.ghost_start_x2,
        ghost_start_y2=s.ghost_start_y2,
        ghost_start_dir=s.ghost_start_dir,
    )


def legal_pacman_actions(s: FlatState, include_stop: bool = False) -> np.ndarray:
    return _njit_legal_pacman(s.pac_cell, s.layout.nbr, include_stop)


def legal_ghost_actions(s: FlatState, g_idx: int) -> np.ndarray:
    return _njit_legal_ghost(
        int(s.ghost_x2[g_idx]),
        int(s.ghost_y2[g_idx]),
        int(s.ghost_dir[g_idx]),
        s.layout.cell_to_idx,
        s.layout.nbr,
    )


def step_pacman_in_place(s: FlatState, action_idx: int) -> None:
    s.pac_cell, s.pac_dir, s.score, s.num_food, s.win, s.lose = _njit_step_pacman(
        int(action_idx),
        s.pac_cell,
        s.pac_dir,
        s.score,
        s.num_food,
        s.win,
        s.lose,
        s.food,
        s.capsules_cell,
        s.capsules_active,
        s.num_capsules_total,
        s.num_ghosts,
        s.ghost_x2,
        s.ghost_y2,
        s.ghost_dir,
        s.ghost_scared,
        s.ghost_start_x2,
        s.ghost_start_y2,
        s.ghost_start_dir,
        s.layout.nbr,
        s.layout.idx_to_coord,
    )


def step_ghost_in_place(s: FlatState, g_idx: int, action_idx: int) -> None:
    s.score, s.win, s.lose = _njit_step_ghost(
        int(g_idx),
        int(action_idx),
        s.pac_cell,
        s.score,
        s.win,
        s.lose,
        s.ghost_x2,
        s.ghost_y2,
        s.ghost_dir,
        s.ghost_scared,
        s.ghost_start_x2,
        s.ghost_start_y2,
        s.ghost_start_dir,
        s.layout.idx_to_coord,
    )


# ---------------------------------------------------------------------------
# Deterministic RNG for classical rollouts (B7 MCTS)
# ---------------------------------------------------------------------------
# The rollout policy of a real-time MCTS baseline must be reproducible, otherwise
# `--budget-mode nodes` cannot produce an identical decision trace (P5 gate). A
# fresh per-move numpy RandomState is *not* safe: the global numpy seed is re-seeded
# per episode, but the number of draws depends on the tree shape, so any search
# change silently changes the stream. This xorshift64* generator is seeded from the
# root state instead, keeping the trace a pure function of the decision state.


@njit(cache=True)
def njit_rand_next(state: np.ndarray) -> np.uint64:
    """xorshift64 step in place; returns the new 64-bit value (state[0] updated)."""
    x = state[0]
    x ^= x << np.uint64(13)
    x ^= x >> np.uint64(7)
    x ^= x << np.uint64(17)
    state[0] = x
    return x


@njit(cache=True)
def njit_rand_below(state: np.ndarray, n: int) -> int:
    """Uniform integer in [0, n) from the xorshift64 state (n must be > 0)."""
    r = njit_rand_next(state)
    return int(r >> np.uint64(33)) % n


@njit(cache=True)
def _njit_step_ghosts_random(
    pac_cell: int,
    score: int,
    win: int,
    lose: int,
    ghost_x2: np.ndarray,
    ghost_y2: np.ndarray,
    ghost_dir: np.ndarray,
    ghost_scared: np.ndarray,
    ghost_start_x2: np.ndarray,
    ghost_start_y2: np.ndarray,
    ghost_start_dir: np.ndarray,
    num_ghosts: int,
    cell_to_idx: np.ndarray,
    nbr: np.ndarray,
    idx_to_coord: np.ndarray,
    rng_state: np.ndarray,
) -> tuple[int, int, int]:
    """Advances all ghosts with uniformly random legal CS188 actions (rollout policy)."""
    for g_idx in range(num_ghosts):
        g_legal = _njit_legal_ghost(
            int(ghost_x2[g_idx]),
            int(ghost_y2[g_idx]),
            int(ghost_dir[g_idx]),
            cell_to_idx,
            nbr,
        )
        if len(g_legal) == 0:
            continue
        act = int(g_legal[njit_rand_below(rng_state, len(g_legal))])
        score, win, lose = _njit_step_ghost(
            g_idx,
            act,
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
            idx_to_coord,
        )
        if win == 1 or lose == 1:
            break
    return score, win, lose


def step_ghosts_random(s: FlatState, rng_state: np.ndarray) -> None:
    """Rollout helper: moves every ghost with a uniformly random legal action in place.

    `rng_state` is a length-1 uint64 array (see `njit_rand_next`) so the sequence is
    reproducible across processes and independent of numpy/global RNG draws.
    """
    s.score, s.win, s.lose = _njit_step_ghosts_random(
        s.pac_cell,
        s.score,
        s.win,
        s.lose,
        s.ghost_x2,
        s.ghost_y2,
        s.ghost_dir,
        s.ghost_scared,
        s.ghost_start_x2,
        s.ghost_start_y2,
        s.ghost_start_dir,
        s.num_ghosts,
        s.layout.cell_to_idx,
        s.layout.nbr,
        s.layout.idx_to_coord,
        rng_state,
    )