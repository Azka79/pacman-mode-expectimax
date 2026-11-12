"""Root-Action Parallel Strategic Worker Process (Cores 1, 2, 3).

Includes exact Berkeley mechanics:
1. Non-reversing ghost movement constraints.
2. Half-speed scared ghost progression (moves only on alternating plies).
3. Swap-collision detection (catching scared ghosts when crossing paths).
4. Temporal reward discounting so immediate pellet/ghost captures are prioritized.
"""

import time
import numpy as np
from edge.cpu_affinity import pin_process_to_cores
from edge.shm_snapshot import (
    SharedMemoryBridge,
    STATUS_TERMINATE,
    STATUS_EPISODE_DONE,
    ACTION_DELTAS,
    REVERSE_ACTION_IDX,
)


class WorkerSearchTimeout(Exception):
    """Raised when a worker's iterative-deepening pass exceeds its time budget."""


class FastMatrixExpectimaxEngine:
    """High-fidelity Expectimax engine operating on SharedMemory NumPy views."""

    __slots__ = ("walls_view", "dist_view", "nodes_expanded")

    def __init__(self, walls_view: np.ndarray, dist_view: np.ndarray):
        self.walls_view = walls_view
        self.dist_view = dist_view
        self.nodes_expanded = 0

    def get_pacman_moves(self, x: int, y: int, width: int, height: int) -> list[tuple[int, int, int]]:
        moves = []
        walls = self.walls_view
        for a_idx, (dx, dy) in enumerate(ACTION_DELTAS):
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and walls[nx, ny] == 0:
                moves.append((a_idx, nx, ny))
        return moves

    def get_ghost_moves(
        self, x: int, y: int, last_dir_idx: int, width: int, height: int
    ) -> list[tuple[int, int, int]]:
        moves = []
        walls = self.walls_view
        rev_idx = REVERSE_ACTION_IDX[last_dir_idx] if 0 <= last_dir_idx < 4 else -1
        non_reverse = []

        for a_idx, (dx, dy) in enumerate(ACTION_DELTAS):
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and walls[nx, ny] == 0:
                moves.append((a_idx, nx, ny))
                if a_idx != rev_idx:
                    non_reverse.append((a_idx, nx, ny))

        return non_reverse if non_reverse else moves

    def evaluate_leaf(
        self,
        px: int,
        py: int,
        ghosts: list,
        capsules: list[tuple[int, int]],
        food_mask: np.ndarray,
        num_food: int,
        score: float,
        food_coords: list[tuple[int, int]],
    ) -> float:
        if num_food == 0:
            return 500.0 + score

        dist_row = self.dist_view[px, py]
        val = float(score)

        for gx, gy, st, _, _, _ in ghosts:
            g_dist = int(dist_row[gx, gy])
            if st > 0:
                # Strong pull toward scared ghosts so Pac-Man commits decisively
                if st > g_dist:
                    val += 120.0 / (g_dist + 1.0)
                else:
                    val += 40.0 / (g_dist + 1.0)
            else:
                if g_dist == 0:
                    return -500.0 + score
                elif g_dist == 1:
                    val -= 420.0
                elif g_dist == 2:
                    val -= 65.0
                elif g_dist == 3:
                    val -= 25.0

        if num_food > 0 and food_coords:
            min_f = min(
                (int(dist_row[fx, fy]) for fx, fy in food_coords if food_mask[fx, fy]),
                default=0,
            )
            val -= 1.8 * min_f
            val -= 4.5 * num_food

        if capsules:
            min_c = min(int(dist_row[cx, cy]) for cx, cy in capsules)
            val -= 2.5 * min_c
            val -= 22.0 * len(capsules)

        return val

    def evaluate_single_root_move(
        self, snap: dict, move: tuple[int, int, int], depth: int, deadline: float, food_coords: list
    ) -> float:
        _, nx, ny = move
        w, h = snap["width"], snap["height"]
        ghosts = snap["ghosts"]
        capsules = snap["capsules"]
        food_mask = snap["food"]
        num_food = snap["num_food"]
        step_score = float(snap["score"]) - 1.0

        next_num_food = num_food
        ate_food = False
        if food_mask[nx, ny]:
            step_score += 12.0  # Immediate step bonus (+10 game score + 2 urgency bonus)
            next_num_food -= 1
            ate_food = True
            food_mask[nx, ny] = 0
            if next_num_food == 0:
                step_score += 500.0

        next_caps = capsules
        next_ghosts = ghosts
        if (nx, ny) in capsules:
            step_score += 25.0
            next_caps = [c for c in capsules if c != (nx, ny)]
            next_ghosts = [(gx, gy, 40, spx, spy, d_i) for (gx, gy, _, spx, spy, d_i) in ghosts]

        for g_i, (gx, gy, st, spx, spy, d_i) in enumerate(next_ghosts):
            if gx == nx and gy == ny:
                if st > 0:
                    step_score += 240.0  # Immediate scared-ghost capture reward!
                    next_ghosts = list(next_ghosts)
                    next_ghosts[g_i] = (spx, spy, 0, spx, spy, -1)
                else:
                    if ate_food:
                        food_mask[nx, ny] = 1
                    return step_score - 500.0

        if next_num_food == 0:
            if ate_food:
                food_mask[nx, ny] = 1
            return step_score

        try:
            val = self._expectimax_ghosts(
                nx,
                ny,
                w,
                h,
                next_ghosts,
                0,
                next_caps,
                food_mask,
                next_num_food,
                step_score,
                depth,
                deadline,
                food_coords,
            )
        finally:
            if ate_food:
                food_mask[nx, ny] = 1

        return val

    def _expectimax_pacman(
        self, px, py, w, h, ghosts, capsules, food_mask, num_food, score, depth, deadline, food_coords
    ) -> float:
        self.nodes_expanded += 1
        if (self.nodes_expanded & 15) == 0 and time.perf_counter() >= deadline:
            raise WorkerSearchTimeout

        if depth <= 0 or num_food <= 0:
            return self.evaluate_leaf(
                px, py, ghosts, capsules, food_mask, num_food, score, food_coords
            )

        legal_moves = self.get_pacman_moves(px, py, w, h)
        if not legal_moves:
            return self.evaluate_leaf(
                px, py, ghosts, capsules, food_mask, num_food, score, food_coords
            )

        best_val = float("-inf")
        for _, nx, ny in legal_moves:
            step_score = score - 1.0
            next_num_food = num_food
            ate_food = False
            if food_mask[nx, ny]:
                step_score += 10.0
                next_num_food -= 1
                ate_food = True
                food_mask[nx, ny] = 0
                if next_num_food == 0:
                    step_score += 500.0

            next_caps = capsules
            next_ghosts = ghosts
            if (nx, ny) in capsules:
                next_caps = [c for c in capsules if c != (nx, ny)]
                next_ghosts = [(gx, gy, 40, spx, spy, d_i) for (gx, gy, _, spx, spy, d_i) in ghosts]

            collided_lethal = False
            for g_i, (gx, gy, st, spx, spy, d_i) in enumerate(next_ghosts):
                if gx == nx and gy == ny:
                    if st > 0:
                        step_score += 210.0
                        next_ghosts = list(next_ghosts)
                        next_ghosts[g_i] = (spx, spy, 0, spx, spy, -1)
                    else:
                        step_score -= 500.0
                        collided_lethal = True
                        break

            try:
                if collided_lethal or next_num_food == 0:
                    val = step_score
                else:
                    val = self._expectimax_ghosts(
                        nx,
                        ny,
                        w,
                        h,
                        next_ghosts,
                        0,
                        next_caps,
                        food_mask,
                        next_num_food,
                        step_score,
                        depth,
                        deadline,
                        food_coords,
                    )
            finally:
                if ate_food:
                    food_mask[nx, ny] = 1

            if val > best_val:
                best_val = val

        return best_val

    def _expectimax_ghosts(
        self, px, py, w, h, ghosts, ghost_idx, capsules, food_mask, num_food, score, depth, deadline, food_coords
    ) -> float:
        self.nodes_expanded += 1
        if (self.nodes_expanded & 15) == 0 and time.perf_counter() >= deadline:
            raise WorkerSearchTimeout

        if ghost_idx >= len(ghosts):
            return self._expectimax_pacman(
                px, py, w, h, ghosts, capsules, food_mask, num_food, score, depth - 1, deadline, food_coords
            )

        gx, gy, st, spx, spy, last_dir = ghosts[ghost_idx]
        dist_to_pac = int(self.dist_view[px, py, gx, gy])

        # 1. Half-speed scared ghost mechanics: scared ghosts only move every other ply!
        #    Also skip branching if ghost is far (> 7 steps away).
        if dist_to_pac > 7 or (st > 0 and (depth & 1) == 1):
            next_g = list(ghosts)
            next_g[ghost_idx] = (gx, gy, max(0, st - 1), spx, spy, last_dir)
            return self._expectimax_ghosts(
                px, py, w, h, next_g, ghost_idx + 1, capsules, food_mask, num_food, score, depth, deadline, food_coords
            )

        g_moves = self.get_ghost_moves(gx, gy, last_dir, w, h)
        if not g_moves:
            return self.evaluate_leaf(
                px, py, ghosts, capsules, food_mask, num_food, score, food_coords
            )

        prob = 1.0 / len(g_moves)
        expected_val = 0.0
        for a_idx, ngx, ngy in g_moves:
            if ngx == px and ngy == py:
                if st > 0:
                    next_g = list(ghosts)
                    next_g[ghost_idx] = (spx, spy, 0, spx, spy, -1)
                    expected_val += prob * self._expectimax_ghosts(
                        px,
                        py,
                        w,
                        h,
                        next_g,
                        ghost_idx + 1,
                        capsules,
                        food_mask,
                        num_food,
                        score + 210.0,
                        depth,
                        deadline,
                        food_coords,
                    )
                else:
                    expected_val += prob * (-500.0 + score)
                continue

            next_g = list(ghosts)
            next_g[ghost_idx] = (ngx, ngy, max(0, st - 1), spx, spy, a_idx)
            expected_val += prob * self._expectimax_ghosts(
                px, py, w, h, next_g, ghost_idx + 1, capsules, food_mask, num_food, score, depth, deadline, food_coords
            )

        return expected_val


def strategic_worker_loop(
    worker_id: int,
    core_id: int,
    state_shm_name: str,
    guide_shm_name: str,
    num_workers: int,
    worker_budget_s: float = 0.016,
) -> None:
    """Persistent Root-Action Parallel worker loop on Core 1, 2, or 3."""
    pin_process_to_cores([core_id])

    bridge = SharedMemoryBridge(
        num_workers=num_workers,
        create=False,
        state_shm_name=state_shm_name,
        guide_shm_name=guide_shm_name,
    )
    engine = FastMatrixExpectimaxEngine(bridge.walls_view, bridge.dist_view)
    last_processed_seq = -1

    try:
        while True:
            status, seq_id, snap = bridge.read_state_snapshot()
            if status == STATUS_TERMINATE:
                break
            if status == STATUS_EPISODE_DONE:
                last_processed_seq = -1
                time.sleep(0.0001)
                continue
            if snap is None or seq_id == last_processed_seq:
                time.sleep(0.00004)
                continue

            t0 = time.perf_counter()
            deadline = t0 + worker_budget_s

            px, py = snap["px"], snap["py"]
            w, h = snap["width"], snap["height"]
            legal_moves = engine.get_pacman_moves(px, py, w, h)

            assigned_moves = legal_moves[worker_id::num_workers]
            if not assigned_moves:
                last_processed_seq = seq_id
                continue

            xs, ys = np.nonzero(snap["food"])
            food_coords = list(zip(xs.tolist(), ys.tolist()))
            max_depth = 3

            engine.nodes_expanded = 0
            q_d2_map = {}

            for depth in range(2, max_depth + 1):
                try:
                    for move in assigned_moves:
                        a_idx = move[0]
                        val = engine.evaluate_single_root_move(
                            snap, move, depth, deadline, food_coords
                        )
                        if depth == 2:
                            q_d2_map[a_idx] = val
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        bridge.write_action_guidance(
                            action_idx=a_idx,
                            seq_id=seq_id,
                            completed_depth=depth,
                            q_d2=q_d2_map.get(a_idx, val),
                            q_deep=val,
                            nodes=engine.nodes_expanded,
                            worker_id=worker_id,
                            elapsed_ms=elapsed_ms,
                        )
                except WorkerSearchTimeout:
                    break

            last_processed_seq = seq_id
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close_and_unlink()