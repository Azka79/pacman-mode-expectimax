"""Multi-Source BFS Food Distance Field with Top-3 Labeled Nearest Foods (Phase P2).

Computes in O(N) time via Numba-accelerated Multi-Source BFS the 3 nearest distinct
food cell indices and their maze distances for every walkable cell in the layout.
During tree search, if the 1st (or 2nd) nearest food is eaten along the branch,
querying the nearest remaining food remains O(1) by checking the next label.
"""

import numpy as np
from engine.layout_compiler import CompiledLayout

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


@njit(cache=True)
def build_food_field_njit(
    food_mask: np.ndarray,
    nbr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-source BFS finding the top-3 nearest active food cells for every cell.

    Returns:
        nearest_foods: int16[N, 3] cell indices of the 3 closest foods (-1 if fewer than 3 exist).
        nearest_dists: int16[N, 3] shortest-path maze distances to those 3 foods (999 if none).
    """
    num_cells = nbr.shape[0]
    nearest_foods = np.full((num_cells, 3), -1, dtype=np.int16)
    nearest_dists = np.full((num_cells, 3), 999, dtype=np.int16)
    counts = np.zeros(num_cells, dtype=np.int8)

    # Maximum queue entries is bounded by 3 * num_cells
    max_q = num_cells * 3 + 16
    q_cell = np.empty(max_q, dtype=np.int16)
    q_src = np.empty(max_q, dtype=np.int16)
    q_dist = np.empty(max_q, dtype=np.int16)

    head = 0
    tail = 0

    # Seed queue with all currently active food cells (distance 0)
    for c in range(num_cells):
        if food_mask[c] == 1:
            nearest_foods[c, 0] = c
            nearest_dists[c, 0] = 0
            counts[c] = 1
            q_cell[tail] = c
            q_src[tail] = c
            q_dist[tail] = 0
            tail += 1

    # Multi-source BFS expansion (each cell accepts at most 3 distinct food sources)
    while head < tail:
        u = int(q_cell[head])
        src = int(q_src[head])
        d = int(q_dist[head])
        head += 1

        next_d = d + 1
        for a_idx in range(4):
            v = int(nbr[u, a_idx])
            if v < 0:
                continue
            cnt = int(counts[v])
            if cnt >= 3:
                continue
            # Ensure `src` is not already recorded among v's nearest sources
            already = False
            for k in range(cnt):
                if int(nearest_foods[v, k]) == src:
                    already = True
                    break
            if not already:
                nearest_foods[v, cnt] = src
                nearest_dists[v, cnt] = next_d
                counts[v] = cnt + 1
                if tail < max_q:
                    q_cell[tail] = v
                    q_src[tail] = src
                    q_dist[tail] = next_d
                    tail += 1

    return nearest_foods, nearest_dists


@njit(cache=True)
def query_nearest_food_dist_njit(
    pac_cell: int,
    food_mask: np.ndarray,
    nearest_foods: np.ndarray,
    nearest_dists: np.ndarray,
    dist_cell: np.ndarray,
) -> int:
    """O(1) lookup of distance to nearest remaining food from `pac_cell`.
    Falls back to a direct row scan only if all 3 cached nearest foods were eaten in-tree.
    """
    for k in range(3):
        f_idx = int(nearest_foods[pac_cell, k])
        if f_idx < 0:
            return 0
        if food_mask[f_idx] == 1:
            return int(nearest_dists[pac_cell, k])

    # Fallback if all 3 nearest foods were consumed along a deep search branch
    min_d = 999
    num_cells = food_mask.shape[0]
    dist_row = dist_cell[pac_cell]
    for c in range(num_cells):
        if food_mask[c] == 1:
            d = int(dist_row[c])
            if d < min_d:
                min_d = d
    return 0 if min_d == 999 else min_d


class FoodField:
    """Manages the root-level Multi-Source BFS food distance table."""

    __slots__ = ("layout", "nearest_foods", "nearest_dists")

    def __init__(self, layout: CompiledLayout):
        self.layout = layout
        self.nearest_foods = np.full((layout.num_cells, 3), -1, dtype=np.int16)
        self.nearest_dists = np.full((layout.num_cells, 3), 999, dtype=np.int16)

    def update(self, food_mask: np.ndarray) -> None:
        self.nearest_foods, self.nearest_dists = build_food_field_njit(
            food_mask, self.layout.nbr
        )

    def query_distance(self, pac_cell: int, current_food_mask: np.ndarray) -> int:
        return int(
            query_nearest_food_dist_njit(
                int(pac_cell),
                current_food_mask,
                self.nearest_foods,
                self.nearest_dists,
                self.layout.dist_cell,
            )
        )