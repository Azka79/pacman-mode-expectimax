"""Layout Compiler: Cell Indexing, Neighbor Tables, and 2-Core Dead-End Peeling (Phase P1 & P3)."""

from collections import deque
from pathlib import Path
import sys

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import pacman as berkeley_pacman
from evaluator.maze_distance import get_maze_distance_cache

# Read official rules constants directly from berkeley_engine/pacman.py (Section 1)
CS188_SCARED_TIME = int(getattr(berkeley_pacman, "SCARED_TIME", 40))
CS188_COLLISION_TOL = float(getattr(berkeley_pacman, "COLLISION_TOLERANCE", 0.7))
CS188_TIME_PENALTY = int(getattr(berkeley_pacman, "TIME_PENALTY", 1))
CS188_GHOST_SPEED = float(getattr(berkeley_pacman.GhostRules, "GHOST_SPEED", 1.0))
CS188_PACMAN_SPEED = float(getattr(berkeley_pacman.PacmanRules, "PACMAN_SPEED", 1.0))

# Canonical action indexing matching CS188 Actions._directionsOrder: North, South, East, West, Stop
ACTION_NAMES = ("North", "South", "East", "West", "Stop")
ACTION_TO_IDX = {"North": 0, "South": 1, "East": 2, "West": 3, "Stop": 4}
# Doubled-coordinate deltas (dx*2, dy*2) for speed 1.0 and (dx, dy) for speed 0.5
DELTAS_STEP1 = np.array([[0, 1], [0, -1], [1, 0], [-1, 0], [0, 0]], dtype=np.int16)
DELTAS_STEP2 = np.array([[0, 2], [0, -2], [2, 0], [-2, 0], [0, 0]], dtype=np.int16)
REVERSE_ACTION = np.array([1, 0, 3, 2, 4], dtype=np.int8)

_COMPILED_LAYOUT_CACHE: dict[tuple, "CompiledLayout"] = {}


class CompiledLayout:
    """Precomputed topological tables for O(1) flat forward model & dead-end pocket checks."""

    __slots__ = (
        "width",
        "height",
        "num_cells",
        "walls_grid",
        "cell_to_idx",
        "idx_to_coord",
        "nbr",
        "deg",
        "dist_cell",
        "dist_grid",
        "pocket_entrance_cell",
        "pocket_depth",
        "pocket_max_len",
    )

    def __init__(self, state):
        walls = state.getWalls()
        self.width = int(walls.width)
        self.height = int(walls.height)
        self.walls_grid = np.asarray(walls.data, dtype=np.uint8)

        # 1. Map every non-wall cell (x, y) to contiguous index 0..N-1
        self.cell_to_idx = np.full((self.width, self.height), -1, dtype=np.int16)
        coords = []
        for x in range(self.width):
            for y in range(self.height):
                if self.walls_grid[x, y] == 0:
                    self.cell_to_idx[x, y] = len(coords)
                    coords.append((x, y))

        self.num_cells = len(coords)
        self.idx_to_coord = np.asarray(coords, dtype=np.int16)

        # 2. Build neighbor table nbr[N, 4] and degree array deg[N]
        self.nbr = np.full((self.num_cells, 4), -1, dtype=np.int16)
        self.deg = np.zeros(self.num_cells, dtype=np.int8)

        for idx, (x, y) in enumerate(coords):
            d_cnt = 0
            for a_idx in range(4):
                nx = x + int(DELTAS_STEP1[a_idx, 0])
                ny = y + int(DELTAS_STEP1[a_idx, 1])
                if 0 <= nx < self.width and 0 <= ny < self.height and self.walls_grid[nx, ny] == 0:
                    self.nbr[idx, a_idx] = self.cell_to_idx[nx, ny]
                    d_cnt += 1
            self.deg[idx] = d_cnt

        # 3. Build cell-indexed distance matrix dist_cell[N, N] from 4D BFS cache
        dist_cache = get_maze_distance_cache(state)
        self.dist_grid = dist_cache.grid.astype(np.int16)
        self.dist_cell = np.zeros((self.num_cells, self.num_cells), dtype=np.int16)
        for i, (x1, y1) in enumerate(coords):
            for j, (x2, y2) in enumerate(coords):
                self.dist_cell[i, j] = self.dist_grid[x1, y1, x2, y2]

        # 4. Compute 2-Core Peeling for dead-end pockets (Contribution N3 / Phase P3)
        self.pocket_entrance_cell = np.full(self.num_cells, -1, dtype=np.int16)
        self.pocket_depth = np.zeros(self.num_cells, dtype=np.int16)
        self.pocket_max_len = np.zeros(self.num_cells, dtype=np.int16)
        self._compute_2core_pockets()

    def _compute_2core_pockets(self) -> None:
        """Iteratively peels degree-1 vertices to identify tree-like dead-end pockets,
        their throat entrance cell on the 2-core, depth into the pocket, and max pocket length L.
        """
        residual_deg = self.deg.copy().astype(np.int16)
        peeled = np.zeros(self.num_cells, dtype=np.bool_)
        q = deque(i for i in range(self.num_cells) if residual_deg[i] <= 1)

        while q:
            u = q.popleft()
            if peeled[u]:
                continue
            peeled[u] = True
            for a_idx in range(4):
                v = int(self.nbr[u, a_idx])
                if v >= 0 and not peeled[v]:
                    residual_deg[v] -= 1
                    if residual_deg[v] == 1:
                        q.append(v)

        # For every 2-core cell `root` adjacent to a peeled cell, BFS into the peeled tree
        for root in range(self.num_cells):
            if peeled[root]:
                continue
            for a_idx in range(4):
                first_peeled = int(self.nbr[root, a_idx])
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
                            nxt = int(self.nbr[curr, na])
                            if nxt >= 0 and peeled[nxt] and nxt not in visited:
                                visited.add(nxt)
                                bfs_q.append((nxt, d + 1))

                    for node_idx, d in tree_nodes:
                        self.pocket_entrance_cell[node_idx] = root
                        self.pocket_depth[node_idx] = d
                        self.pocket_max_len[node_idx] = max_d


def get_compiled_layout(state) -> CompiledLayout:
    walls = state.getWalls()
    key = (walls.width, walls.height, hash(str(walls)))
    if key not in _COMPILED_LAYOUT_CACHE:
        _COMPILED_LAYOUT_CACHE[key] = CompiledLayout(state)
    return _COMPILED_LAYOUT_CACHE[key]