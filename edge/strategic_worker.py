"""Persistent Strategic Background Worker Process (Cores 1, 2, 3)."""

import time
import numpy as np
from edge.cpu_affinity import pin_process_to_cores
from edge.shm_snapshot import (
    SharedMemoryBridge,
    STATUS_TERMINATE,
    STATUS_EPISODE_DONE,
    ACTION_DELTAS,
)


class FastMatrixExpectimaxEngine:
    """High-speed Expectimax operating directly on SharedMemory views."""

    __slots__ = ("walls_view", "dist_view", "nodes_expanded")

    def __init__(self, walls_view: np.ndarray, dist_view: np.ndarray):
        self.walls_view = walls_view
        self.dist_view = dist_view
        self.nodes_expanded = 0

    def get_legal_moves(self, x: int, y: int, width: int, height: int) -> list[tuple[int, int, int]]:
        moves = []
        walls = self.walls_view
        for a_idx, (dx, dy) in enumerate(ACTION_DELTAS):
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and walls[nx, ny] == 0:
                moves.append((a_idx, nx, ny))
        return moves

    def evaluate_leaf(
        self,
        px: int,
        py: int,
        ghosts: list[tuple[int, int, int]],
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

        for gx, gy, st in ghosts:
            g_dist = int(dist_row[gx, gy])
            if st > 0:
                val += 50.0 / (g_dist + 1.0)
            else:
                if g_dist == 0:
                    return -500.0 + score
                elif g_dist <= 1:
                    val -= 400.0
                elif g_dist <= 3:
                    val -= 80.0 / g_dist

        if num_food > 0 and food_coords:
            min_f = min(
                (int(dist_row[fx, fy]) for fx, fy in food_coords if food_mask[fx, fy]),
                default=0,
            )
            val -= 1.5 * min_f
            val -= 4.0 * num_food

        if capsules:
            min_c = min(int(dist_row[cx, cy]) for cx, cy in capsules)
            val -= 2.0 * min_c
            val -= 20.0 * len(capsules)

        return val

    def compute_root_q_values(self, snap: dict, target_depth: int, deadline: float) -> np.ndarray:
        self.nodes_expanded = 0
        q_vals = np.full(4, -1e9, dtype=np.float64)

        px, py = snap["px"], snap["py"]
        w, h = snap["width"], snap["height"]
        ghosts = snap["ghosts"]
        capsules = snap["capsules"]
        food_mask = snap["food"]
        num_food = snap["num_food"]
        base_score = float(snap["score"])

        # Topology-aware depth cap (compact mazes h<=8 cap at d=3)
        eff_depth = min(target_depth, 3) if h <= 8 else target_depth

        xs, ys = np.nonzero(food_mask)
        food_coords = list(zip(xs.tolist(), ys.tolist()))

        legal_moves = self.get_legal_moves(px, py, w, h)
        for a_idx, nx, ny in legal_moves:
            if time.perf_counter() >= deadline:
                break

            step_score = base_score - 1.0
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
                next_ghosts = [(gx, gy, 40) for (gx, gy, _) in ghosts]

            collided = False
            for g_i, (gx, gy, st) in enumerate(next_ghosts):
                if gx == nx and gy == ny:
                    if st > 0:
                        step_score += 200.0
                        next_ghosts = list(next_ghosts)
                        next_ghosts[g_i] = (gx, gy, 0)
                    else:
                        step_score -= 500.0
                        collided = True
                        break

            if collided or next_num_food == 0:
                q_vals[a_idx] = step_score
            else:
                q_vals[a_idx] = self._expectimax_ghosts(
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
                    eff_depth,
                    deadline,
                    food_coords,
                )

            if ate_food:
                food_mask[nx, ny] = 1

        return q_vals

    def _expectimax_pacman(
        self, px, py, w, h, ghosts, capsules, food_mask, num_food, score, depth, deadline, food_coords
    ) -> float:
        self.nodes_expanded += 1
        if depth <= 0 or num_food <= 0 or ((self.nodes_expanded & 31) == 0 and time.perf_counter() >= deadline):
            return self.evaluate_leaf(
                px, py, ghosts, capsules, food_mask, num_food, score, food_coords
            )

        legal_moves = self.get_legal_moves(px, py, w, h)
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
                next_ghosts = [(gx, gy, 40) for (gx, gy, _) in ghosts]

            collided = False
            for g_i, (gx, gy, st) in enumerate(next_ghosts):
                if gx == nx and gy == ny:
                    if st > 0:
                        step_score += 200.0
                        next_ghosts = list(next_ghosts)
                        next_ghosts[g_i] = (gx, gy, 0)
                    else:
                        step_score -= 500.0
                        collided = True
                        break

            if collided or next_num_food == 0:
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
            if ate_food:
                food_mask[nx, ny] = 1
            if val > best_val:
                best_val = val

        return best_val

    def _expectimax_ghosts(
        self, px, py, w, h, ghosts, ghost_idx, capsules, food_mask, num_food, score, depth, deadline, food_coords
    ) -> float:
        self.nodes_expanded += 1
        if (self.nodes_expanded & 31) == 0 and time.perf_counter() >= deadline:
            return self.evaluate_leaf(
                px, py, ghosts, capsules, food_mask, num_food, score, food_coords
            )

        if ghost_idx >= len(ghosts):
            return self._expectimax_pacman(
                px, py, w, h, ghosts, capsules, food_mask, num_food, score, depth - 1, deadline, food_coords
            )

        gx, gy, st = ghosts[ghost_idx]
        if int(self.dist_view[px, py, gx, gy]) > 6:
            next_g = list(ghosts)
            next_g[ghost_idx] = (gx, gy, max(0, st - 1))
            return self._expectimax_ghosts(
                px, py, w, h, next_g, ghost_idx + 1, capsules, food_mask, num_food, score, depth, deadline, food_coords
            )

        g_moves = self.get_legal_moves(gx, gy, w, h)
        if not g_moves:
            return self.evaluate_leaf(
                px, py, ghosts, capsules, food_mask, num_food, score, food_coords
            )

        prob = 1.0 / len(g_moves)
        expected_val = 0.0
        for _, ngx, ngy in g_moves:
            if ngx == px and ngy == py:
                if st > 0:
                    expected_val += prob * (score + 200.0)
                else:
                    expected_val += prob * (-500.0 + score)
                continue

            next_g = list(ghosts)
            next_g[ghost_idx] = (ngx, ngy, max(0, st - 1))
            expected_val += prob * self._expectimax_ghosts(
                px, py, w, h, next_g, ghost_idx + 1, capsules, food_mask, num_food, score, depth, deadline, food_coords
            )

        return expected_val


def strategic_worker_loop(
    worker_id: int,
    core_id: int,
    target_depth: int,
    state_shm_name: str,
    guide_shm_name: str,
    num_workers: int,
    worker_budget_s: float = 0.015,
) -> None:
    """Persistent worker loop running on dedicated CPU core (Core 1, 2, or 3)."""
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
                time.sleep(0.00005)  # 50 us ultra-responsive poll
                continue

            t0 = time.perf_counter()
            deadline = t0 + worker_budget_s
            q_values = engine.compute_root_q_values(snap, target_depth, deadline)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            bridge.write_strategic_guidance(
                worker_id=worker_id,
                seq_id=seq_id,
                depth=min(target_depth, 3) if snap["height"] <= 8 else target_depth,
                nodes=engine.nodes_expanded,
                q_values=q_values,
                elapsed_ms=elapsed_ms,
            )
            last_processed_seq = seq_id
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close_and_unlink()