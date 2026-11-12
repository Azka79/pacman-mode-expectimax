"""Oscillation Guard & Topological Pocket Safety Filter (Phase P3b & P3c).

Implements:
1. Topological Safety Filter (Section 7.P3c):
   - 1-ply survival check: filters out actions where an active ghost can collide or reach distance <= 1.
   - 2-core dead-end pocket filter (Contribution N3): entering a pocket of max length L is safe
     only if every active ghost's distance to the pocket entrance throat is > 2L + 1.
   - Safe fallback: if all actions are unsafe, selects the action maximizing ghost distance & exit degree.
2. Oscillation Guard (Section 7.P3b):
   - Tabu visit count penalty over the last N=16 steps: -lambda * visits(cell).
   - Target food commitment: locks onto a safe nearest food cell until eaten or threatened.
   - Cycle detector: detects periodic patterns of period p in {2, 3, 4} repeating >= 2 times
     in the last 12 steps without food consumption, triggering a K-step escape target.
"""

from collections import deque
import random
import numpy as np
from engine.forward_model import FlatState


class OscillationGuard:
    """Manages topological safety filtering, tabu visit penalties, target commitment, and cycle escape."""

    __slots__ = (
        "visit_lambda",
        "window_size",
        "escape_duration",
        "enabled",
        "pocket_filter_enabled",
        "cell_history",
        "food_count_history",
        "committed_target_cell",
        "escape_steps_left",
        "escape_triggers_count",
        "rng",
    )

    def __init__(
        self,
        visit_lambda: float = 6.5,
        window_size: int = 16,
        escape_duration: int = 6,
        enabled: bool = True,
        pocket_filter_enabled: bool = True,
        seed: int = 1000,
    ):
        self.visit_lambda = float(visit_lambda)
        self.window_size = int(window_size)
        self.escape_duration = int(escape_duration)
        self.enabled = bool(enabled)
        self.pocket_filter_enabled = bool(pocket_filter_enabled)
        self.cell_history: deque[int] = deque(maxlen=24)
        self.food_count_history: deque[int] = deque(maxlen=24)
        self.committed_target_cell: int = -1
        self.escape_steps_left: int = 0
        self.escape_triggers_count: int = 0
        self.rng = random.Random(seed)

    def reset(self, seed: int = None) -> None:
        self.cell_history.clear()
        self.food_count_history.clear()
        self.committed_target_cell = -1
        self.escape_steps_left = 0
        self.escape_triggers_count = 0
        if seed is not None:
            self.rng.seed(seed)

    def record_step(self, pac_cell: int, num_food: int) -> None:
        self.cell_history.append(int(pac_cell))
        self.food_count_history.append(int(num_food))

        if self.committed_target_cell == pac_cell:
            self.committed_target_cell = -1

        if self.escape_steps_left > 0:
            self.escape_steps_left -= 1

        if self.enabled and self._detect_periodic_cycle():
            self.escape_steps_left = self.escape_duration
            self.escape_triggers_count += 1
            self.committed_target_cell = -1

    def _detect_periodic_cycle(self) -> bool:
        """Checks last 12 positions for period p in {2, 3, 4} repeating >= 2 times without food progress."""
        n = len(self.cell_history)
        if n < 6:
            return False

        # Check if no food was eaten during the last 6 steps
        if self.food_count_history[-1] < self.food_count_history[-6]:
            return False

        hist = list(self.cell_history)[-12:]
        hlen = len(hist)
        for p in (2, 3, 4):
            if hlen >= 2 * p:
                block1 = hist[hlen - 2 * p : hlen - p]
                block2 = hist[hlen - p : hlen]
                if block1 == block2:
                    return True
        return False

    def filter_safe_actions(
        self, flat_state: FlatState, legal_actions: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Filters legal_actions using 1-ply survival and 2-core dead-end pocket safety (Section 7.P3c).
        Returns (safe_actions_array, best_fallback_action_idx).
        """
        lay = flat_state.layout
        cur_cell = flat_state.pac_cell
        cur_pocket_depth = int(lay.pocket_depth[cur_cell])

        # Precompute active ghost cells and doubled coords
        active_ghosts = []
        for g_i in range(flat_state.num_ghosts):
            timer = int(flat_state.ghost_scared[g_i])
            gx2 = int(flat_state.ghost_x2[g_i])
            gy2 = int(flat_state.ghost_y2[g_i])
            gc = int(lay.cell_to_idx[gx2 >> 1, gy2 >> 1])
            if gc < 0:
                gc = int(lay.cell_to_idx[(gx2 + 1) >> 1, (gy2 + 1) >> 1])
            if timer <= 1 and gc >= 0:
                active_ghosts.append((gc, gx2, gy2, timer))

        safe_list = []
        best_fallback_act = int(legal_actions[0])
        best_fallback_key = (-999.0, -99)

        for a_raw in legal_actions:
            a_idx = int(a_raw)
            next_cell = int(lay.nbr[cur_cell, a_idx]) if a_idx < 4 else cur_cell
            if next_cell < 0:
                continue

            npx2 = int(lay.idx_to_coord[next_cell, 0]) << 1
            npy2 = int(lay.idx_to_coord[next_cell, 1]) << 1

            # Check if eating a capsule on this step neutralizes ghosts
            eats_capsule = False
            for c_i in range(flat_state.num_capsules_total):
                if flat_state.capsules_active[c_i] == 1 and int(flat_state.capsules_cell[c_i]) == next_cell:
                    eats_capsule = True
                    break

            min_g_dist = 999.0
            survives_1ply = True

            if not eats_capsule:
                for gc, gx2, gy2, _ in active_ghosts:
                    grid_d = float(lay.dist_cell[next_cell, gc])
                    frac_d = (abs(npx2 - gx2) + abs(npy2 - gy2)) * 0.5
                    d_g = min(grid_d, frac_d)
                    if d_g < min_g_dist:
                        min_g_dist = d_g
                    # 1-ply survival: ghost at distance <= 1.0 after Pac-Man moves can collide on its turn
                    if d_g <= 1.0:
                        survives_1ply = False

            # 2-Core Dead-End Pocket Check (Contribution N3)
            pocket_safe = True
            if self.pocket_filter_enabled and not eats_capsule and active_ghosts:
                entrance = int(lay.pocket_entrance_cell[next_cell])
                next_p_depth = int(lay.pocket_depth[next_cell])
                # Only restrict when entering a pocket or moving deeper into it
                if entrance >= 0 and next_p_depth > cur_pocket_depth:
                    L = int(lay.pocket_max_len[next_cell])
                    required_throat_dist = 2 * L + 1
                    for gc, _, _, _ in active_ghosts:
                        d_throat = int(lay.dist_cell[gc, entrance])
                        if d_throat <= required_throat_dist:
                            pocket_safe = False
                            break

            exit_deg = int(lay.deg[next_cell])
            # Prioritaskan langkah yang pocket_safe (1 vs 0) pada fallback darurat!
            fallback_key = (int(pocket_safe), min_g_dist, exit_deg)
            if fallback_key > best_fallback_key:
                best_fallback_key = fallback_key
                best_fallback_act = a_idx

            if survives_1ply and pocket_safe:
                safe_list.append(a_idx)

        if safe_list:
            return np.asarray(safe_list, dtype=np.int8), best_fallback_act

        # If all actions are unsafe, return the single action that maximizes survival time & degree
        return np.asarray([best_fallback_act], dtype=np.int8), best_fallback_act

    def _update_committed_target(self, flat_state: FlatState) -> None:
        lay = flat_state.layout
        pac_c = flat_state.pac_cell

        # Check if current target is still valid (has food and is safe)
        if self.committed_target_cell >= 0:
            if flat_state.food[self.committed_target_cell] == 0:
                self.committed_target_cell = -1

        food_cells = np.nonzero(flat_state.food)[0]
        if len(food_cells) == 0:
            self.committed_target_cell = -1
            return

        dist_row = lay.dist_cell[pac_c]

        # In escape mode, commit to a distant safe food cell to break out of local minimum cycle
        if self.escape_steps_left > 0:
            best_c = -1
            best_score = -1e9
            for fc in food_cells:
                fc_int = int(fc)
                dp = int(dist_row[fc_int])
                min_gd = 999
                for g_i in range(flat_state.num_ghosts):
                    if flat_state.ghost_scared[g_i] == 0:
                        gc = int(lay.cell_to_idx[int(flat_state.ghost_x2[g_i]) >> 1, int(flat_state.ghost_y2[g_i]) >> 1])
                        if gc >= 0:
                            gd = int(lay.dist_cell[gc, fc_int])
                            if gd < min_gd:
                                min_gd = gd
                score = float(min(dp, 12)) + 2.0 * float(min(min_gd, 10))
                if score > best_score:
                    best_score = score
                    best_c = fc_int
            self.committed_target_cell = best_c
            return

        if self.committed_target_cell < 0:
            # Commit to nearest food cell that isn't closer to an active ghost than to Pac-Man
            best_c = int(food_cells[0])
            best_d = 9999
            for fc in food_cells:
                fc_int = int(fc)
                dp = int(dist_row[fc_int])
                safe = True
                for g_i in range(flat_state.num_ghosts):
                    if flat_state.ghost_scared[g_i] == 0:
                        gc = int(lay.cell_to_idx[int(flat_state.ghost_x2[g_i]) >> 1, int(flat_state.ghost_y2[g_i]) >> 1])
                        if gc >= 0 and int(lay.dist_cell[gc, fc_int]) <= min(dp, 3):
                            safe = False
                            break
                eff_d = dp if safe else dp + 50
                if eff_d < best_d:
                    best_d = eff_d
                    best_c = fc_int
            self.committed_target_cell = best_c

    def compute_action_adjustments(
        self, flat_state: FlatState, candidate_actions: np.ndarray
    ) -> dict[int, float]:
        """Returns per-action score adjustments: tabu visit penalty + target commitment pull + seeded tie-break."""
        adjustments: dict[int, float] = {}
        if not self.enabled:
            for a_raw in candidate_actions:
                adjustments[int(a_raw)] = self.rng.uniform(-1e-4, 1e-4)
            return adjustments

        lay = flat_state.layout
        cur_cell = flat_state.pac_cell
        recent_cells = list(self.cell_history)[-self.window_size :]

        self._update_committed_target(flat_state)
        target_c = self.committed_target_cell
        cur_target_d = int(lay.dist_cell[cur_cell, target_c]) if target_c >= 0 else 0

        for a_raw in candidate_actions:
            a_idx = int(a_raw)
            next_cell = int(lay.nbr[cur_cell, a_idx]) if a_idx < 4 else cur_cell
            adj = 0.0

            # 1. Tabu visit count penalty over last window_size steps
            visits = sum(1 for c in recent_cells if c == next_cell)
            if visits > 0:
                adj -= self.visit_lambda * float(visits)
            # Stronger penalty for immediate A-B-A reversal (pos_{t+1} == pos_{t-1})
            if len(recent_cells) >= 2 and next_cell == recent_cells[-2]:
                adj -= self.visit_lambda * 1.5

            # 2. Target commitment pull (or escape pull when cycle detector is active)
            if target_c >= 0 and next_cell >= 0:
                next_target_d = int(lay.dist_cell[next_cell, target_c])
                pull_weight = 14.0 if self.escape_steps_left > 0 else 2.5
                adj += pull_weight * float(cur_target_d - next_target_d)

            # 3. Seeded random tie-breaker (replaces deterministic legal[0] bias)
            adj += self.rng.uniform(-1e-3, 1e-3)
            adjustments[a_idx] = adj

        return adjustments