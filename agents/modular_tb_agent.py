"""
Agen tunggal untuk keempat varian framework (TB-FSM, TB-LAYA, TB-JEV, TB-GD1).
Menggunakan kernel pencarian Numba TB-EM yang sama persis dengan E6,
dengan modul pengambil keputusan taktis (router) yang dapat ditukar secara modular.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from agents.sync_topology_expectimax import (
    ACTION_NAMES,
    D_MAX,
    E6SyncTopologyExpectimaxAgent,
    HORIZON_EPSILON,
    search_root_depth_njit,
)
from engine.forward_model import encode_berkeley_state, legal_pacman_actions
from routers.base import BaseTacticalRouter, RouterContext


class ModularTBExpectimaxAgent(E6SyncTopologyExpectimaxAgent):
    """
    Inti TB-EM ramping (single-process, tanpa IPC) dengan Pluggable Tactical Router.
    Kompatibel dengan loop CS188 (registerInitialState / get_action / getAction / final).
    """

    def __init__(
        self,
        router: BaseTacticalRouter,
        *,
        max_depth: int = D_MAX,
        deadline_s: float = 0.010,
        max_nodes_per_move: int = 4500,
        horizon_epsilon: float = HORIZON_EPSILON,
        ablate: Tuple[str, ...] = (),
        budget_mode: str = "time",
        revisit_window: int = 16,
    ) -> None:
        super().__init__(
            max_depth=max_depth,
            deadline_s=deadline_s,
            max_nodes_per_move=max_nodes_per_move,
            horizon_epsilon=horizon_epsilon,
            ablate=ablate,
            budget_mode=budget_mode,
        )
        self.router = router
        self.tt_hit_rate = 0.0
        self._revisit_window = max(2, int(revisit_window))
        self._recent_cells: deque[int] = deque(maxlen=self._revisit_window)
        self._cell_lookup_mode: str = "dict"  # 'dict', 'xy', atau 'yx'
        self._tick: int = 0

        # Telemetri per episode (disimpan di RAM, tanpa disk I/O saat loop berjalan)
        self.router_ms_list: List[float] = []
        self.search_ms_list: List[float] = []
        self.mode_history: List[str] = []
        self.emergency_ticks: int = 0

    def registerInitialState(self, state) -> None:
        super().registerInitialState(state)
        self.router.reset()
        self._recent_cells.clear()
        self._tick = 0
        self.router_ms_list = []
        self.search_ms_list = []
        self.mode_history = []
        self.emergency_ticks = 0
        self._detect_cell_lookup_mode()

    def _detect_cell_lookup_mode(self) -> None:
        layout = self.unified_eval.layout
        if layout is None:
            return
        c2i = layout.cell_to_idx
        if isinstance(c2i, dict):
            self._cell_lookup_mode = "dict"
            return
        # Deteksi urutan sumbu array [x, y] vs [y, x] secara pasti dari idx_to_coord[0]
        x0, y0 = int(layout.idx_to_coord[0][0]), int(layout.idx_to_coord[0][1])
        if (
            0 <= x0 < c2i.shape[0]
            and 0 <= y0 < c2i.shape[1]
            and int(c2i[x0, y0]) == 0
        ):
            self._cell_lookup_mode = "xy"
        else:
            self._cell_lookup_mode = "yx"

    def _coord_to_cell(self, x: int, y: int) -> int:
        layout = self.unified_eval.layout
        c2i = layout.cell_to_idx
        if self._cell_lookup_mode == "dict":
            return int(c2i.get((x, y), -1))
        if self._cell_lookup_mode == "xy":
            if 0 <= x < c2i.shape[0] and 0 <= y < c2i.shape[1]:
                return int(c2i[x, y])
            return -1
        if 0 <= y < c2i.shape[0] and 0 <= x < c2i.shape[1]:
            return int(c2i[y, x])
        return -1

    def _maze_dist(self, cell_a: int, x_b: float, y_b: float) -> float:
        layout = self.unified_eval.layout
        gx, gy = int(round(x_b)), int(round(y_b))
        cell_b = self._coord_to_cell(gx, gy)
        if cell_a >= 0 and cell_b >= 0:
            d = float(layout.dist_cell[cell_a, cell_b])
            if d >= 0 and math.isfinite(d):
                return d
        px, py = layout.idx_to_coord[cell_a]
        return abs(float(px) - x_b) + abs(float(py) - y_b)

    def _build_router_context(self, state, root_flat) -> RouterContext:
        layout = self.unified_eval.layout
        pac_cell = int(root_flat.pac_cell)
        dist_cell = layout.dist_cell

        # Rasio pengulangan posisi jangka pendek
        n_rec = len(self._recent_cells)
        revisit_ratio = 0.0 if n_rec <= 1 else (1.0 - (len(set(self._recent_cells)) / n_rec))

        # Cek apakah Pac-Man sedang berada di dalam kantong jalan buntu (2-core)
        pocket_depth = getattr(layout, "pocket_depth", None)
        in_deadend = bool(pocket_depth is not None and int(pocket_depth[pac_cell]) > 0)

        # Jarak ke makanan terdekat
        nearest_food_dist = math.inf
        food_list = state.getFood().asList()
        for fx, fy in food_list:
            f_cell = self._coord_to_cell(int(fx), int(fy))
            if f_cell >= 0:
                d = float(dist_cell[pac_cell, f_cell])
                if d < nearest_food_dist:
                    nearest_food_dist = d
        if not math.isfinite(nearest_food_dist):
            nearest_food_dist = 0.0

        # Jarak ke kapsul aktif terdekat
        caps_rem = 0
        nearest_cap_dist = math.inf
        n_caps_total = int(root_flat.num_capsules_total)
        for ci in range(n_caps_total):
            if int(root_flat.capsules_active[ci]) != 0:
                caps_rem += 1
                c_cell = int(root_flat.capsules_cell[ci])
                if c_cell >= 0:
                    d = float(dist_cell[pac_cell, c_cell])
                    if d < nearest_cap_dist:
                        nearest_cap_dist = d

        # Jarak ghost aktif & scared beserta posterior Bayesian P(Directional)
        active_dists: List[float] = []
        active_p_dir: List[float] = []
        scared_dists: List[float] = []
        max_scared_timer = 0

        p_vec = self.p_dir_vec
        n_ghosts = int(root_flat.num_ghosts)
        for gi in range(n_ghosts):
            gx = float(root_flat.ghost_x2[gi]) * 0.5
            gy = float(root_flat.ghost_y2[gi]) * 0.5
            scared_t = int(root_flat.ghost_scared[gi])
            d_g = self._maze_dist(pac_cell, gx, gy)
            # Selaras dengan ModeFSMv2: ghost dianggap scared bila timer > 2
            if scared_t > 2:
                scared_dists.append(d_g)
                if scared_t > max_scared_timer:
                    max_scared_timer = scared_t
            else:
                active_dists.append(d_g)
                p_val = float(p_vec[gi]) if (p_vec is not None and gi < len(p_vec)) else 0.5
                active_p_dir.append(p_val)

        min_active_d = min(active_dists) if active_dists else math.inf
        min_scared_d = min(scared_dists) if scared_dists else math.inf

        return RouterContext(
            tick=self._tick,
            score=float(state.getScore()),
            food_remaining=int(root_flat.num_food),
            nearest_food_dist=nearest_food_dist,
            capsules_remaining=caps_rem,
            nearest_capsule_dist=nearest_cap_dist,
            min_active_ghost_dist=min_active_d,
            min_scared_ghost_dist=min_scared_d,
            max_scared_timer=max_scared_timer,
            active_ghost_dists=tuple(active_dists),
            active_ghost_p_dir=tuple(active_p_dir),
            scared_ghost_dists=tuple(scared_dists),
            revisit_ratio=revisit_ratio,
            in_deadend=in_deadend,
            raw_state=root_flat,
        )

    def get_action(self, state) -> str:
        t_start = time.perf_counter()
        deadline = math.inf if self.budget_mode == "nodes" else (t_start + self.deadline_s)
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        if self.unified_eval.layout is None:
            self.registerInitialState(state)

        root_flat = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(root_flat)
        self._recent_cells.append(int(root_flat.pac_cell))
        self.guard.record_step(root_flat.pac_cell, root_flat.num_food)

        # Pembaruan Bayesian ghost belief (tetap berjalan untuk semua router)
        self._observe_ghosts(state)
        self.p_dir_vec = np.ascontiguousarray(self.belief.vector(), dtype=np.float64)

        legal_idx = legal_pacman_actions(root_flat, include_stop=False)
        if len(legal_idx) == 0:
            self._tick += 1
            return "Stop"

        safe_actions, _ = self.guard.filter_safe_actions(root_flat, legal_idx)
        if len(safe_actions) == 0:
            safe_actions = legal_idx
        safe_actions = [int(a) for a in safe_actions]

        # Panggil Tactical Policy Router (selalu non-blocking)
        t_r0 = time.perf_counter()
        ctx = self._build_router_context(state, root_flat)
        router_out = self.router.update(ctx)
        router_ms = (time.perf_counter() - t_r0) * 1000.0
        self.router_ms_list.append(router_ms)
        self.mode_history.append(router_out.mode_name)
        if router_out.emergency_triggered:
            self.emergency_ticks += 1

        active_weights = np.ascontiguousarray(router_out.weights, dtype=np.float64)

        # Jalur cepat bila hanya tersisa 1 aksi legal/aman
        if len(safe_actions) == 1:
            best_action_idx = int(safe_actions[0])
            self.last_completed_depth = 1
            self.search_ms_list.append(0.0)
            self._remember_post_decision(root_flat, best_action_idx)
            self._tick += 1
            return ACTION_NAMES[best_action_idx]

        # Pencarian TB-EM (identik dengan E6, menggunakan active_weights dari router)
        t_s0 = time.perf_counter()
        guard_adj = self.guard.compute_action_adjustments(root_flat, safe_actions)
        ordered_actions = sorted(safe_actions, key=lambda a: guard_adj[a], reverse=True)

        q_d1, nodes_d1, cut_d1 = search_root_depth_njit(
            root_flat,
            ordered_actions,
            1,
            self.use_horizon_pruning,
            100000,
            self.unified_eval.food_field,
            active_weights,
            self.horizon_epsilon,
            self.p_dir_vec,
            self.use_inference,
        )
        self.nodes_expanded += int(nodes_d1)

        if q_d1 is None:
            best_action_idx = int(ordered_actions[0])
            self.search_ms_list.append((time.perf_counter() - t_s0) * 1000.0)
            self._remember_post_decision(root_flat, best_action_idx)
            self._tick += 1
            return ACTION_NAMES[best_action_idx]

        committed_q: Dict[int, float] = q_d1
        d2_anchor_q: Optional[Dict[int, float]] = None
        self.last_completed_depth = 1
        ordered_actions = sorted(
            safe_actions,
            key=lambda a: committed_q[a] + guard_adj[a],
            reverse=True,
        )

        # Iterative deepening d = 2 .. max_depth
        for depth in range(2, self.max_depth + 1):
            elapsed = time.perf_counter() - t_start
            if self.budget_mode != "nodes" and (
                elapsed >= 0.75 * self.deadline_s or time.perf_counter() >= deadline
            ):
                self.timed_out = True
                break

            rem_nodes = max(500, self.max_nodes_per_move - self.nodes_expanded)
            q_depth, nodes_used, cut_off = search_root_depth_njit(
                root_flat,
                ordered_actions,
                depth,
                self.use_horizon_pruning,
                rem_nodes,
                self.unified_eval.food_field,
                active_weights,
                self.horizon_epsilon,
                self.p_dir_vec,
                self.use_inference,
            )
            self.nodes_expanded += int(nodes_used)

            if cut_off or q_depth is None:
                self.timed_out = True
                break

            committed_q = q_depth
            self.last_completed_depth = depth
            if depth == 2:
                d2_anchor_q = q_depth

            ordered_actions = sorted(
                safe_actions,
                key=lambda a: committed_q[a] + guard_adj[a],
                reverse=True,
            )

            if self.nodes_expanded >= self.max_nodes_per_move:
                break

        # Blending anchor depth-2 + kedalaman tertinggi (sama dengan E6)
        best_action_idx = int(safe_actions[0])
        best_val = -math.inf
        use_blend = self.last_completed_depth >= 3 and d2_anchor_q is not None
        for a in safe_actions:
            search_val = (
                0.40 * d2_anchor_q[a] + 0.60 * committed_q[a]
                if use_blend
                else committed_q[a]
            )
            total_val = float(search_val) + float(guard_adj[a])
            if total_val > best_val:
                best_val = total_val
                best_action_idx = int(a)

        self.search_ms_list.append((time.perf_counter() - t_s0) * 1000.0)
        self._remember_post_decision(root_flat, best_action_idx)
        self._tick += 1
        return ACTION_NAMES[best_action_idx]

    def getAction(self, state) -> str:
        return self.get_action(state)

    def get_belief_vector(self) -> List[float]:
        if self.p_dir_vec is None or len(self.p_dir_vec) == 0:
            return []
        return [float(x) for x in self.p_dir_vec]

    def get_episode_telemetry(self) -> dict:
        r_ms = self.router_ms_list
        s_ms = self.search_ms_list
        return {
            "mean_router_ms": round(float(np.mean(r_ms)), 3) if r_ms else 0.0,
            "p95_router_ms": round(float(np.percentile(r_ms, 95)), 3) if r_ms else 0.0,
            "mean_search_ms": round(float(np.mean(s_ms)), 3) if s_ms else 0.0,
            "p95_search_ms": round(float(np.percentile(s_ms, 95)), 3) if s_ms else 0.0,
            "emergency_ticks": self.emergency_ticks,
            "router_stats": self.router.get_episode_stats(),
        }