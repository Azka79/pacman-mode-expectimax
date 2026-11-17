"""Worker v2: Lazy-SMP Pondering Worker (Phase P6).

Each LazyWorker polls SHM, runs reflex evaluation on snapshot state,
stores value-to-go in the shared TT. Hash-only gate: no seq_id,
no staleness decay (AGENTS.md § 3.5).

Design:
- _worker_main: poll → hash-match → probe TT → ponder → store TT
- _ponder_actions: reconstructs neighbor/dist tables from SHM,
  runs search_root_depth_njit on legal actions, stores value-to-go in TT.
- Node-budget consumed via HEADER_NODE_BUDGET shared counter.
"""

from __future__ import annotations

import time
from collections import deque
from multiprocessing import Process
from types import SimpleNamespace
from typing import Optional

import numpy as np

from edge.cpu_affinity import pin_process_to_cores
from edge.shm_v2 import (
    SharedMemoryBridgeV2,
    HEADER_SEQ,
    HEADER_NODE_BUDGET,
    STATUS_RUNNING,
    STATUS_EPISODE_DONE,
    STATUS_TERMINATE,
    MAX_GRID_W,
    MAX_GRID_H,
    MAX_GHOSTS,
    MAX_CAPSULES,
)
from edge.tt_shm import TranspositionTableSHM, make_value_to_go
from engine.forward_model import (
    FlatState,
    clone_flat_state,
    step_pacman_in_place,
    legal_ghost_actions,
    step_ghost_in_place,
)
from engine.zobrist import ZobristHasher

MAX_WORKERS = 3
PONDER_DEPTH = 3
PONDER_DEPTH_MAX = 8

# Action constants matching CS188 Actions._directionsOrder: North, South, East, West, Stop
ACTION_NAMES = ("North", "South", "East", "West", "Stop")
ACTION_TO_IDX = {"North": 0, "South": 1, "East": 2, "West": 3, "Stop": 4}
DELTAS_STEP1 = np.array([[0, 1], [0, -1], [1, 0], [-1, 0], [0, 0]], dtype=np.int16)
REVERSE_ACTION = np.array([1, 0, 3, 2, 4], dtype=np.int8)

# Evaluator weight indices (mirror evaluator/unified_eval.py)
W_FOOD = 0
W_FOOD_COUNT = 1
W_CAPSULE = 2
W_CAPSULE_COUNT = 3
W_GHOST_K = 4
W_GHOST_TAU = 5
W_SCARED = 6
W_POCKET = 7
W_VORONOI = 8
W_SCORE = 9

HORIZON_EPSILON = 1.0


def _build_layout_arrays(walls: np.ndarray, dist_grid: np.ndarray, width: int, height: int):
    """Reconstruct neighbor table, cell mapping, and distance matrix from raw grids.

    This mirrors CompiledLayout.__init__ but operates on raw numpy arrays
    available in shared memory (no Berkeley state needed).
    """
    # 1. Map every non-wall cell (x, y) to contiguous index 0..N-1
    cell_to_idx = np.full((width, height), -1, dtype=np.int16)
    coords = []
    for x in range(width):
        for y in range(height):
            if walls[x, y] == 0:
                cell_to_idx[x, y] = len(coords)
                coords.append((x, y))

    num_cells = len(coords)
    idx_to_coord = np.asarray(coords, dtype=np.int16)

    # 2. Build neighbor table nbr[N, 4] and degree array deg[N]
    nbr = np.full((num_cells, 4), -1, dtype=np.int16)
    deg = np.zeros(num_cells, dtype=np.int8)

    for idx, (x, y) in enumerate(coords):
        d_cnt = 0
        for a_idx in range(4):
            nx = x + int(DELTAS_STEP1[a_idx, 0])
            ny = y + int(DELTAS_STEP1[a_idx, 1])
            if 0 <= nx < width and 0 <= ny < height and walls[nx, ny] == 0:
                nbr[idx, a_idx] = cell_to_idx[nx, ny]
                d_cnt += 1
        deg[idx] = d_cnt

    # 3. Build cell-indexed distance matrix dist_cell[N, N] from 4D dist_grid
    dist_cell = np.zeros((num_cells, num_cells), dtype=np.int16)
    for i, (x1, y1) in enumerate(coords):
        for j, (x2, y2) in enumerate(coords):
            dist_cell[i, j] = dist_grid[x1, y1, x2, y2]

    # 4. Compute 2-Core Peeling for dead-end pockets
    pocket_entrance_cell = np.full(num_cells, -1, dtype=np.int16)
    pocket_depth = np.zeros(num_cells, dtype=np.int16)
    pocket_max_len = np.zeros(num_cells, dtype=np.int16)

    residual_deg = deg.copy().astype(np.int16)
    peeled = np.zeros(num_cells, dtype=np.bool_)
    q = deque(i for i in range(num_cells) if residual_deg[i] <= 1)

    while q:
        u = q.popleft()
        if peeled[u]:
            continue
        peeled[u] = True
        for a_idx in range(4):
            v = int(nbr[u, a_idx])
            if v >= 0 and not peeled[v]:
                residual_deg[v] -= 1
                if residual_deg[v] == 1:
                    q.append(v)

    for root in range(num_cells):
        if peeled[root]:
            continue
        for a_idx in range(4):
            first_peeled = int(nbr[root, a_idx])
            if first_peeled >= 0 and peeled[first_peeled]:
                tree_nodes = []
                bfs_q = deque([(first_peeled, 1)])
                visited = {root, first_peeled}
                max_d = 1
                while bfs_q:
                    curr, d = bfs_q.popleft()
                    tree_nodes.append((curr, d))
                    if d > max_d:
                        max_d = d
                    for na in range(4):
                        nxt = int(nbr[curr, na])
                        if nxt >= 0 and peeled[nxt] and nxt not in visited:
                            visited.add(nxt)
                            bfs_q.append((nxt, d + 1))

                for node_idx, d in tree_nodes:
                    pocket_entrance_cell[node_idx] = root
                    pocket_depth[node_idx] = d
                    pocket_max_len[node_idx] = max_d

    return {
        "num_cells": num_cells,
        "cell_to_idx": cell_to_idx,
        "idx_to_coord": idx_to_coord,
        "nbr": nbr,
        "deg": deg,
        "dist_cell": dist_cell,
        "pocket_entrance_cell": pocket_entrance_cell,
        "pocket_depth": pocket_depth,
        "pocket_max_len": pocket_max_len,
    }


def _build_food_field(food_grid: np.ndarray, cell_to_idx: np.ndarray,
                      idx_to_coord: np.ndarray, nbr: np.ndarray,
                      width: int, height: int, num_cells: int):
    """Build nearest_foods and nearest_dists arrays (3 nearest foods per cell).

    Mirrors FoodField.update from evaluator/food_field.py.
    """
    nearest_foods = np.full((num_cells, 3), -1, dtype=np.int16)
    nearest_dists = np.full((num_cells, 3), 32767, dtype=np.int16)

    food_cells = []
    for idx in range(num_cells):
        cx = int(idx_to_coord[idx, 0])
        cy = int(idx_to_coord[idx, 1])
        if food_grid[cx, cy] == 1:
            food_cells.append(idx)

    if not food_cells:
        return nearest_foods, nearest_dists

    for idx in range(num_cells):
        cx = int(idx_to_coord[idx, 0])
        cy = int(idx_to_coord[idx, 1])
        dists = []
        for f_idx in food_cells:
            fx = int(idx_to_coord[f_idx, 0])
            fy = int(idx_to_coord[f_idx, 1])
            # Use precomputed maze distance if available, else Manhattan
            # Here we use a simple BFS distance for the worker
            # For simplicity, use dist_grid if accessible, else Manhattan
            d = abs(cx - fx) + abs(cy - fy)
            dists.append((d, f_idx))

        dists.sort(key=lambda x: x[0])
        for k in range(min(3, len(dists))):
            nearest_foods[idx, k] = dists[k][1]
            nearest_dists[idx, k] = dists[k][0]

    return nearest_foods, nearest_dists


def _snapshot_to_flat_arrays(snapshot: dict, layout: dict, width: int, height: int):
    """Convert SHM snapshot dict into flat arrays for search_root_depth_njit."""
    pac_cell = int(snapshot["px"])
    pac_dir = int(snapshot["pac_dir"])
    score = int(snapshot["score"])
    num_food = int(snapshot["num_food"])
    win = 0
    lose = 0

    # Food mask (cell-indexed)
    food_mask = np.zeros(layout["num_cells"], dtype=np.uint8)
    food_grid = snapshot["food"]
    for idx in range(layout["num_cells"]):
        cx = int(layout["idx_to_coord"][idx, 0])
        cy = int(layout["idx_to_coord"][idx, 1])
        if 0 <= cx < width and 0 <= cy < height and food_grid[cx, cy] == 1:
            food_mask[idx] = 1

    # Capsules
    capsules = snapshot.get("capsules", [])
    num_capsules_total = len(capsules)
    capsules_cell = np.zeros(max(1, num_capsules_total), dtype=np.int16)
    capsules_active = np.zeros(max(1, num_capsules_total), dtype=np.uint8)
    for c_i, (cell_idx, active) in enumerate(capsules):
        capsules_cell[c_i] = int(cell_idx)
        capsules_active[c_i] = int(active)

    # Ghosts
    ghosts = snapshot.get("ghosts", [])
    num_ghosts = len(ghosts)
    ghost_x2 = np.zeros(num_ghosts, dtype=np.int16)
    ghost_y2 = np.zeros(num_ghosts, dtype=np.int16)
    ghost_dir = np.zeros(num_ghosts, dtype=np.int8)
    ghost_scared = np.zeros(num_ghosts, dtype=np.int16)
    ghost_start_x2 = np.zeros(num_ghosts, dtype=np.int16)
    ghost_start_y2 = np.zeros(num_ghosts, dtype=np.int16)
    ghost_start_dir = np.zeros(num_ghosts, dtype=np.int8)

    for g_i, (gx2, gy2, scared, spawn_x, spawn_y, dir_idx) in enumerate(ghosts):
        ghost_x2[g_i] = int(gx2)
        ghost_y2[g_i] = int(gy2)
        ghost_scared[g_i] = int(scared)
        ghost_dir[g_i] = int(dir_idx)
        ghost_start_x2[g_i] = int(spawn_x) << 1
        ghost_start_y2[g_i] = int(spawn_y) << 1
        ghost_start_dir[g_i] = int(dir_idx)

    return {
        "pac_cell": pac_cell,
        "pac_dir": pac_dir,
        "score": score,
        "num_food": num_food,
        "win": win,
        "lose": lose,
        "food_mask": food_mask,
        "num_capsules_total": num_capsules_total,
        "capsules_cell": capsules_cell,
        "capsules_active": capsules_active,
        "num_ghosts": num_ghosts,
        "ghost_x2": ghost_x2,
        "ghost_y2": ghost_y2,
        "ghost_dir": ghost_dir,
        "ghost_scared": ghost_scared,
        "ghost_start_x2": ghost_start_x2,
        "ghost_start_y2": ghost_start_y2,
        "ghost_start_dir": ghost_start_dir,
    }


def _legal_pacman_actions(pac_cell: int, nbr: np.ndarray) -> np.ndarray:
    """Get legal Pac-Man actions (no Stop)."""
    out = []
    for a_idx in range(4):
        if nbr[pac_cell, a_idx] >= 0:
            out.append(a_idx)
    return np.asarray(out, dtype=np.int8)


class LazyWorker:
    """One Lazy-SMP pondering worker process."""

    __slots__ = ("worker_id", "_process", "_shm_name", "_tt_shm_name")

    def __init__(self, worker_id: int = 0,
                 shm_name: str = "", tt_shm_name: str = ""):
        self.worker_id = int(worker_id)
        self._shm_name = shm_name
        self._tt_shm_name = tt_shm_name
        self._process: Optional[Process] = None

    def start(self) -> None:
        self._process = Process(
            target=_worker_main,
            args=(self.worker_id, self._shm_name, self._tt_shm_name),
            daemon=True,
        )
        self._process.start()

    def is_alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def terminate(self) -> None:
        if self._process and self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=2.0)


def _warmup_worker_jit() -> None:
    """Force Numba JIT compilation of search kernels before episode loop."""
    try:
        from agents.sync_topology_expectimax import search_root_depth_njit, HORIZON_EPSILON
        from evaluator.unified_eval import DEFAULT_WEIGHTS

        num_cells = 4
        nbr = np.full((num_cells, 4), -1, dtype=np.int16)
        nbr[0, 2] = 1
        nbr[1, 3] = 0
        nbr[1, 2] = 2
        nbr[2, 3] = 1
        nbr[2, 2] = 3
        nbr[3, 3] = 2
        idx_to_coord = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.int16)
        cell_to_idx = np.full((4, 1), -1, dtype=np.int16)
        for i in range(num_cells):
            cell_to_idx[i, 0] = i
        dist_cell = np.zeros((num_cells, num_cells), dtype=np.int16)
        for i in range(num_cells):
            for j in range(num_cells):
                dist_cell[i, j] = abs(i - j)
        pocket_entrance_cell = np.full(num_cells, -1, dtype=np.int16)
        pocket_depth = np.zeros(num_cells, dtype=np.int16)
        pocket_max_len = np.zeros(num_cells, dtype=np.int16)
        layout_obj = type(
            "Layout",
            (),
            {
                "cell_to_idx": cell_to_idx,
                "idx_to_coord": idx_to_coord,
                "nbr": nbr,
                "dist_cell": dist_cell,
                "pocket_entrance_cell": pocket_entrance_cell,
                "pocket_depth": pocket_depth,
                "pocket_max_len": pocket_max_len,
            },
        )()
        food = np.zeros(num_cells, dtype=np.uint8)
        food[3] = 1
        root_flat = FlatState(
            layout=layout_obj,
            pac_cell=0,
            pac_dir=2,
            score=0,
            num_food=1,
            win=0,
            lose=0,
            food=food,
            num_capsules_total=0,
            capsules_cell=np.zeros(1, dtype=np.int16),
            capsules_active=np.zeros(1, dtype=np.uint8),
            num_ghosts=1,
            ghost_x2=np.array([6], dtype=np.int16),
            ghost_y2=np.array([0], dtype=np.int16),
            ghost_dir=np.array([3], dtype=np.int8),
            ghost_scared=np.zeros(1, dtype=np.int16),
            ghost_start_x2=np.array([6], dtype=np.int16),
            ghost_start_y2=np.array([0], dtype=np.int16),
            ghost_start_dir=np.array([3], dtype=np.int8),
        )
        legal_actions = np.array([2], dtype=np.int8)
        nearest_foods = np.full((num_cells, 3), -1, dtype=np.int16)
        nearest_dists = np.full((num_cells, 3), 32767, dtype=np.int16)
        nearest_foods[0, 0] = 3
        nearest_dists[0, 0] = 3
        food_field = type("FoodField", (), {"nearest_foods": nearest_foods, "nearest_dists": nearest_dists})()
        # P7: warm the mixture chance-node branch too (a single ghost at p_dir = 0.5).
        p_dir_warm = np.full(1, 0.5, dtype=np.float64)
        search_root_depth_njit(
            root_flat, legal_actions, 1, True, 1000, food_field, DEFAULT_WEIGHTS, HORIZON_EPSILON
        )
        search_root_depth_njit(
            root_flat, legal_actions, 1, True, 1000, food_field, DEFAULT_WEIGHTS, HORIZON_EPSILON,
            p_dir_warm, True,
        )
    except Exception:
        pass


def _worker_main(worker_id: int, shm_name: str, tt_shm_name: str) -> None:
    """Worker main loop: poll SHM → hash-compare → probe TT → search → store."""
    try:
        pin_process_to_cores(worker_id + 1)
    except Exception:
        pass

    shm = SharedMemoryBridgeV2(
        num_workers=1, create=False, state_shm_name=shm_name
    )
    tt = TranspositionTableSHM(create=False, shm_name=tt_shm_name)

    _warmup_worker_jit()
    try:
        shm.set_worker_ready(worker_id, True)
    except Exception:
        pass

    last_seq = -1
    while True:
        status = shm.get_status()
        if status == STATUS_TERMINATE:
            break
        if status == STATUS_EPISODE_DONE:
            time.sleep(0.001)
            continue

        rs, sid, snapshot, weights = shm.read_state_snapshot()
        if rs != STATUS_RUNNING or sid < 0 or sid <= last_seq:
            time.sleep(0.0005)
            if sid > last_seq:
                last_seq = sid
            continue
        if snapshot is None:
            continue

        cur_hash = snapshot.get("hash")
        if cur_hash is None:
            last_seq = sid
            continue

        # Probe existing TT entry; skip if already at sufficient depth
        existing = tt.probe(np.uint64(cur_hash))
        if existing is not None and existing["depth"] >= PONDER_DEPTH_MAX:
            last_seq = sid
            continue

        # Consume node-budget from shared counter
        remaining = int(shm.header_view[HEADER_NODE_BUDGET])
        if remaining <= 0:
            last_seq = sid
            continue

        # Run ponder-search on snapshot state
        try:
            _ponder_actions(shm, tt, cur_hash, snapshot, weights, expected_seq=sid)
        except Exception:
            pass

        last_seq = sid

    shm.close_and_unlink()
    tt.close_and_unlink()


def _ponder_actions(
    shm: SharedMemoryBridgeV2,
    tt: TranspositionTableSHM,
    state_hash: np.uint64,
    snapshot: dict,
    weights_opt: Optional[np.ndarray],
    expected_seq: Optional[int] = None,
) -> None:
    """Evaluate actions using anytime iterative deepening and store in TT.

    When snapshot["is_post_decision"] is True:
      The snapshot represents post-decision state sigma_{a^*}(s_t).
      Workers enumerate legal ghost action combinations, stepping ghosts to form
      successors s'_{t+1}, then breadth-first seed every successor at d = 1 and d = 2
      before deepening individual successors (d = 3..PONDER_DEPTH_MAX), storing only
      fully completed depths into TT. Shallow seeds make almost every reachable
      s'_{t+1} present in the TT so Core 0 actually hits on the next tick (P6c).

    When snapshot["is_post_decision"] is False (root state s_t):
      Workers run anytime iterative deepening (d = 1..PONDER_DEPTH_MAX) on Pac-Man's
      legal actions, storing child values keyed by child_hash after each completed depth.

    Aborts immediately at any point if shm.header_view[HEADER_SEQ] changes.
    """
    from agents.sync_topology_expectimax import search_root_depth_njit, HORIZON_EPSILON
    from evaluator.unified_eval import DEFAULT_WEIGHTS
    import itertools

    def is_stale() -> bool:
        if expected_seq is None:
            return False
        # Sequence number in HEADER_SEQ is stored as seq_id << 1 | writing_bit
        # While writing, bit 0 is set. If seq changes or writing starts, worker should abort.
        current_seq_raw = int(shm.header_view[HEADER_SEQ])
        return (current_seq_raw >> 1) != expected_seq or (current_seq_raw & 1) != 0

    if is_stale():
        return

    weights = weights_opt
    if weights is None:
        candidate = shm.read_weights()
        if candidate is not None:
            weights = candidate
    if weights is None:
        weights = DEFAULT_WEIGHTS

    width = int(snapshot["width"])
    height = int(snapshot["height"])

    # P7: per-ghost P(Directional) posteriors published by Core 0's belief tracker.
    # ``None`` (never published) falls back to the pre-P7 uniform chance model.
    p_dir_raw = snapshot.get("p_dir")
    p_dir_arr = (
        np.asarray(p_dir_raw, dtype=np.float64).copy()
        if p_dir_raw is not None
        else np.zeros(0, dtype=np.float64)
    )
    use_mixture = len(p_dir_arr) > 0

    # Reconstruct layout arrays from shared memory
    walls = shm.walls_view[:width, :height].copy()
    dist_grid = shm.dist_view[:width, :height, :width, :height].copy()

    layout = _build_layout_arrays(walls, dist_grid, width, height)

    # Lightweight layout info for deterministic Zobrist hash table initialization
    layout_info = SimpleNamespace(width=width, height=height, num_cells=layout["num_cells"])
    hasher = ZobristHasher(layout_info)

    # Build food field (3 nearest foods per cell)
    nearest_foods, nearest_dists = _build_food_field(
        snapshot["food"], layout["cell_to_idx"], layout["idx_to_coord"],
        layout["nbr"], width, height, layout["num_cells"]
    )
    food_field_obj = type("FoodField", (), {"nearest_foods": nearest_foods, "nearest_dists": nearest_dists})()

    # Convert snapshot to flat arrays
    flat_arrays = _snapshot_to_flat_arrays(snapshot, layout, width, height)

    layout_obj = type(
        "Layout",
        (),
        {
            "cell_to_idx": layout["cell_to_idx"],
            "idx_to_coord": layout["idx_to_coord"],
            "nbr": layout["nbr"],
            "dist_cell": layout["dist_cell"],
            "pocket_entrance_cell": layout["pocket_entrance_cell"],
            "pocket_depth": layout["pocket_depth"],
            "pocket_max_len": layout["pocket_max_len"],
        },
    )()

    root_flat = FlatState(
        layout=layout_obj,
        pac_cell=flat_arrays["pac_cell"],
        pac_dir=flat_arrays["pac_dir"],
        score=flat_arrays["score"],
        num_food=flat_arrays["num_food"],
        win=flat_arrays["win"],
        lose=flat_arrays["lose"],
        food=flat_arrays["food_mask"],
        num_capsules_total=flat_arrays["num_capsules_total"],
        capsules_cell=flat_arrays["capsules_cell"],
        capsules_active=flat_arrays["capsules_active"],
        num_ghosts=flat_arrays["num_ghosts"],
        ghost_x2=flat_arrays["ghost_x2"],
        ghost_y2=flat_arrays["ghost_y2"],
        ghost_dir=flat_arrays["ghost_dir"],
        ghost_scared=flat_arrays["ghost_scared"],
        ghost_start_x2=flat_arrays["ghost_start_x2"],
        ghost_start_y2=flat_arrays["ghost_start_y2"],
        ghost_start_dir=flat_arrays["ghost_start_dir"],
    )

    is_post_decision = bool(snapshot.get("is_post_decision", False))

    if is_post_decision:
        # sigma_{a^*}(s_t): Pac-Man has moved, now ghosts act.
        # Enumerate ghost action combinations to get candidate states s'_{t+1}.
        num_g = root_flat.num_ghosts
        if num_g == 0:
            ghost_outcomes = [root_flat]
        else:
            # Sort ghosts by distance to Pac-Man
            pac_coord = layout["idx_to_coord"][root_flat.pac_cell]
            ghost_dists = []
            for g_i in range(num_g):
                gx = root_flat.ghost_x2[g_i] / 2.0
                gy = root_flat.ghost_y2[g_i] / 2.0
                d = abs(pac_coord[0] - gx) + abs(pac_coord[1] - gy)
                ghost_dists.append((d, g_i))
            ghost_dists.sort(key=lambda x: x[0])
            sorted_ghost_indices = [g_i for _, g_i in ghost_dists]

            # Collect legal actions for each ghost in sorted order
            per_ghost_actions = []
            for g_i in sorted_ghost_indices:
                g_acts = legal_ghost_actions(root_flat, g_i)
                if len(g_acts) == 0:
                    per_ghost_actions.append([4])  # Stop / fallback
                else:
                    per_ghost_actions.append(list(g_acts))

            # Generate outcomes for joint ghost actions
            ghost_outcomes = []
            for joint_action in itertools.product(*per_ghost_actions):
                if is_stale():
                    return
                s_next = clone_flat_state(root_flat)
                for g_i, a_idx in zip(sorted_ghost_indices, joint_action):
                    step_ghost_in_place(s_next, g_i, a_idx)
                if not s_next.lose:
                    ghost_outcomes.append(s_next)

        # Pre-compute legal Pac-Man actions for every successor s'_{t+1}.
        candidates = []
        for s_cand in ghost_outcomes:
            if is_stale():
                return
            cand_legal = _legal_pacman_actions(s_cand.pac_cell, layout["nbr"])
            if len(cand_legal) == 0:
                continue
            candidates.append((s_cand, cand_legal))
        if not candidates:
            return

        def _search_successor(s_cand, cand_legal, depth) -> bool:
            """Search one (successor, depth) pair and store completed results in TT.

            Returns False when pondering must stop entirely (stale snapshot, node
            budget exhausted, or the search kernel cut this depth off mid-way).
            """
            if is_stale():
                return False

            remaining_budget = int(shm.header_view[HEADER_NODE_BUDGET])
            if remaining_budget <= 0:
                return False

            q_values, nodes_used, timed_out = search_root_depth_njit(
                s_cand,
                cand_legal,
                depth,
                True,  # use_horizon_pruning
                remaining_budget,
                food_field_obj,
                weights,
                HORIZON_EPSILON,
                p_dir_arr,
                use_mixture,
            )

            if is_stale():
                return False

            # Charge the shared node budget for the depth just searched.
            nodes_spent = max(1, int(nodes_used))
            remaining_after = int(shm.header_view[HEADER_NODE_BUDGET]) - nodes_spent
            shm.header_view[HEADER_NODE_BUDGET] = max(0, remaining_after)

            # Strict full-depth commit: partial/deep-cut results are never stored.
            if q_values is None or timed_out:
                return False

            # Store per-action post-decision value-to-go in TT keyed by child hash
            for a_idx, q_val in q_values.items():
                child = clone_flat_state(s_cand)
                step_pacman_in_place(child, int(a_idx))
                child_hash = hasher.hash_flat_state(child)
                value_to_go = make_value_to_go(float(q_val), int(child.score))
                tt.store(
                    np.uint64(child_hash),
                    value_to_go,
                    depth,
                    int(a_idx),
                    True,
                    age=0,
                )

            # Budget spent: stop immediately so the worker never overruns
            # the decision deadline of the remaining candidate states.
            return remaining_after > 0

        # P6c breadth-first seeding: shallow depths are swept over *all* ghost
        # outcomes before any single outcome is deepened. At depth 1-2 the search
        # is cheap, so nearly every reachable s'_{t+1} gets a TT entry instead of
        # the budget being spent depth-first on the first few outcomes.
        for depth in (1, 2):
            for s_cand, cand_legal in candidates:
                if not _search_successor(s_cand, cand_legal, depth):
                    return

        # Then spend whatever budget remains deepening individual outcomes.
        for depth in range(PONDER_DEPTH, PONDER_DEPTH_MAX + 1):
            for s_cand, cand_legal in candidates:
                if not _search_successor(s_cand, cand_legal, depth):
                    return
    else:
        # Root state s_t: Pac-Man to move
        legal_actions = _legal_pacman_actions(root_flat.pac_cell, layout["nbr"])
        if len(legal_actions) == 0:
            return

        for depth in range(1, PONDER_DEPTH_MAX + 1):
            if is_stale():
                return

            remaining_budget = int(shm.header_view[HEADER_NODE_BUDGET])
            if remaining_budget <= 0:
                return

            q_values, nodes_used, timed_out = search_root_depth_njit(
                root_flat,
                legal_actions,
                depth,
                True,  # use_horizon_pruning
                remaining_budget,
                food_field_obj,
                weights,
                HORIZON_EPSILON,
                p_dir_arr,
                use_mixture,
            )

            if is_stale():
                return

            # Charge the shared node budget for the depth just searched.
            nodes_spent = max(1, int(nodes_used))
            remaining_after = int(shm.header_view[HEADER_NODE_BUDGET]) - nodes_spent
            shm.header_view[HEADER_NODE_BUDGET] = max(0, remaining_after)
            budget_exhausted = remaining_after <= 0

            if q_values is None or timed_out:
                break

            # Store per-action post-decision value-to-go in TT keyed by child hash
            for a_idx, q_val in q_values.items():
                child = clone_flat_state(root_flat)
                step_pacman_in_place(child, int(a_idx))
                child_hash = hasher.hash_flat_state(child)
                value_to_go = make_value_to_go(float(q_val), int(child.score))
                tt.store(
                    np.uint64(child_hash),
                    value_to_go,
                    depth,
                    int(a_idx),
                    True,
                    age=0,
                )

            # Budget spent: stop iterating deeper so the worker cannot time out.
            if budget_exhausted:
                return


# ── Module-level worker pool ─────────────────────────────────────────────
_ACTIVE_WORKERS: list[LazyWorker] = []

def ensure_worker_pool(n: int, shm_name: str, tt_shm_name: str) -> list:
    """Create ``n`` LazyWorker instances and start them."""
    global _ACTIVE_WORKERS
    for i in range(n):
        w = LazyWorker(i, shm_name, tt_shm_name)
        w.start()
        _ACTIVE_WORKERS.append(w)
    return _ACTIVE_WORKERS


def shutdown_workers() -> None:
    """Terminate all active workers."""
    global _ACTIVE_WORKERS
    for w in _ACTIVE_WORKERS:
        w.terminate()
    _ACTIVE_WORKERS.clear()