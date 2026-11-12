"""E5: Topology-Bounded Asynchronous Multi-Core Expectimax Agent (Integrated with FSM v2 & Guard in P3)."""

import atexit
import time
import multiprocessing as mp
import numpy as np
from evaluator.maze_distance import get_maze_distance_cache
from evaluator.unified_eval import UnifiedEvaluator
from engine.layout_compiler import ACTION_NAMES, ACTION_TO_IDX
from engine.forward_model import (
    encode_berkeley_state,
    clone_flat_state,
    legal_pacman_actions,
    legal_ghost_actions,
    step_pacman_in_place,
    step_ghost_in_place,
)
from fsm.mode_fsm_v2 import ModeFSMv2
from agents.oscillation_guard import OscillationGuard
from edge.cpu_affinity import pin_process_to_cores
from edge.shm_snapshot import (
    SharedMemoryBridge,
    STATUS_EPISODE_DONE,
    STATUS_TERMINATE,
)
from edge.strategic_worker import strategic_worker_loop

_GLOBAL_ASYNC_POOL = {
    "bridge": None,
    "workers": [],
    "num_workers": 0,
}


def get_or_create_async_pool(num_workers: int = 3) -> SharedMemoryBridge:
    global _GLOBAL_ASYNC_POOL
    bridge = _GLOBAL_ASYNC_POOL["bridge"]
    workers = _GLOBAL_ASYNC_POOL["workers"]

    if bridge is not None and len(workers) == num_workers and all(p.is_alive() for p in workers):
        return bridge

    shutdown_global_async_pool()

    bridge = SharedMemoryBridge(num_workers=num_workers, create=True)
    ctx = mp.get_context("spawn")
    new_workers = []

    for w_i in range(num_workers):
        core_id = w_i + 1
        p = ctx.Process(
            target=strategic_worker_loop,
            args=(
                w_i,
                core_id,
                bridge.state_shm.name,
                bridge.guide_shm.name,
                num_workers,
                0.016,
            ),
            daemon=True,
        )
        p.start()
        new_workers.append(p)

    _GLOBAL_ASYNC_POOL["bridge"] = bridge
    _GLOBAL_ASYNC_POOL["workers"] = new_workers
    _GLOBAL_ASYNC_POOL["num_workers"] = num_workers

    time.sleep(0.35)
    return bridge


def shutdown_global_async_pool():
    global _GLOBAL_ASYNC_POOL
    bridge = _GLOBAL_ASYNC_POOL.get("bridge")
    workers = _GLOBAL_ASYNC_POOL.get("workers", [])

    if bridge is not None:
        try:
            bridge.set_status(STATUS_TERMINATE)
        except Exception:
            pass

    for p in workers:
        try:
            if p.is_alive():
                p.join(timeout=0.15)
            if p.is_alive():
                p.terminate()
                p.join(timeout=0.1)
        except Exception:
            pass
    workers.clear()

    if bridge is not None:
        bridge.close_and_unlink()
        _GLOBAL_ASYNC_POOL["bridge"] = None


atexit.register(shutdown_global_async_pool)


class _Core0Timeout(Exception):
    pass


class AsyncTopologyExpectimaxAgent:
    """E5: Cooperative 4-Core FSM-Expectimax with ModeFSMv2, OscillationGuard, and Pocket Safety Filter."""

    __slots__ = (
        "fsm_v2",
        "guard",
        "dist_cache",
        "unified_eval",
        "ablate_flags",
        "num_workers",
        "core0_deadline_s",
        "sync_wait_limit_s",
        "bridge",
        "seq_id",
        "ghost_spawns",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
        "core0_nodes",
    )

    def __init__(
        self,
        num_workers: int = 3,
        core0_deadline_s: float = 0.014,
        sync_wait_limit_s: float = 0.015,
        ablate: tuple[str, ...] = (),
    ):
        self.ablate_flags = set(ablate) if ablate else set()
        use_hyst = "no_hysteresis" not in self.ablate_flags
        use_guard = "no_guard" not in self.ablate_flags
        use_pocket = "no_pocket" not in self.ablate_flags

        self.fsm_v2 = ModeFSMv2(beta=0.30, min_dwell=3, use_hysteresis=use_hyst)
        self.guard = OscillationGuard(enabled=use_guard, pocket_filter_enabled=use_pocket)
        self.dist_cache = None
        self.unified_eval = UnifiedEvaluator()
        self.num_workers = min(3, max(1, int(num_workers)))
        self.core0_deadline_s = float(core0_deadline_s)
        self.sync_wait_limit_s = float(sync_wait_limit_s)
        self.bridge: SharedMemoryBridge | None = None
        self.seq_id = 0
        self.ghost_spawns: list[tuple[int, int]] = []
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False
        self.core0_nodes = 0

    def registerInitialState(self, state):
        pin_process_to_cores([0])
        self.dist_cache = get_maze_distance_cache(state)
        self.unified_eval.bind_state(state)
        self.fsm_v2.reset()
        self.guard.reset()
        self.seq_id = 0
        self.ghost_spawns = [
            (int(g.getPosition()[0]), int(g.getPosition()[1])) for g in state.getGhostStates()
        ]

        self.bridge = get_or_create_async_pool(self.num_workers)

        walls_grid = state.getWalls()
        width, height = walls_grid.width, walls_grid.height
        walls_mask = np.asarray(walls_grid.data, dtype=np.uint8)
        self.bridge.configure_layout(width, height, walls_mask, self.dist_cache.grid)

        # Warm up flat evaluator JIT on initial state so 0 compilation latency leaks into getAction
        flat0 = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.evaluate_flat(flat0, self.fsm_v2.weights)

    def _core0_flat_expectimax(
        self, s, agent_idx: int, depth: int, deadline: float, weights: np.ndarray
    ) -> float:
        """Fast Core-0 Expectimax using the P1 flat forward model and P2 UnifiedEvaluator."""
        self.core0_nodes += 1
        if deadline is not None and (self.core0_nodes & 15) == 0 and time.perf_counter() >= deadline:
            raise _Core0Timeout

        if s.win == 1 or s.lose == 1 or depth == 0:
            return self.unified_eval.evaluate_flat(s, weights)

        num_agents = 1 + s.num_ghosts
        next_agent = (agent_idx + 1) % num_agents
        next_depth = depth - 1 if next_agent == 0 else depth

        if agent_idx == 0:
            actions = legal_pacman_actions(s, include_stop=False)
            if len(actions) == 0:
                return self.unified_eval.evaluate_flat(s, weights)
            best = float("-inf")
            for a_raw in actions:
                child = clone_flat_state(s)
                step_pacman_in_place(child, int(a_raw))
                v = self._core0_flat_expectimax(child, next_agent, next_depth, deadline, weights)
                if v > best:
                    best = v
            return best

        g_idx = agent_idx - 1
        # Interaction-horizon check on 4-ghost layouts
        if s.num_ghosts > 2:
            lay = s.layout
            gx2, gy2 = int(s.ghost_x2[g_idx]), int(s.ghost_y2[g_idx])
            gc = int(lay.cell_to_idx[gx2 >> 1, gy2 >> 1])
            if gc >= 0 and int(lay.dist_cell[s.pac_cell, gc]) > 2 * depth + 2:
                return self._core0_flat_expectimax(s, next_agent, next_depth, deadline, weights)

        g_actions = legal_ghost_actions(s, g_idx)
        if len(g_actions) == 0:
            return self.unified_eval.evaluate_flat(s, weights)

        prob = 1.0 / float(len(g_actions))
        exp_val = 0.0
        for ga_raw in g_actions:
            child = clone_flat_state(s)
            step_ghost_in_place(child, g_idx, int(ga_raw))
            exp_val += prob * self._core0_flat_expectimax(
                child, next_agent, next_depth, deadline, weights
            )
        return exp_val

    def get_action(self, state):
        t_start = time.perf_counter()
        self.core0_nodes = 0
        self.timed_out = False

        if self.dist_cache is None or self.bridge is None:
            self.registerInitialState(state)

        root_flat = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(root_flat)
        self.guard.record_step(root_flat.pac_cell, root_flat.num_food)

        # 1. Dispatch snapshot to SharedMemory for Cores 1-3
        self.seq_id += 1
        self.bridge.write_state_snapshot(state, self.seq_id, self.ghost_spawns)

        legal_idx = legal_pacman_actions(root_flat, include_stop=False)
        if len(legal_idx) == 0:
            return "Stop"
        if len(legal_idx) == 1:
            self.last_completed_depth = 2
            self.nodes_expanded = 4
            return ACTION_NAMES[int(legal_idx[0])]

        # 2. Topological Safety Filter (1-ply survival + 2-core dead-end pocket check)
        safe_actions, _ = self.guard.filter_safe_actions(root_flat, legal_idx)
        if len(safe_actions) == 1:
            self.last_completed_depth = 2
            self.nodes_expanded = len(legal_idx)
            return ACTION_NAMES[int(safe_actions[0])]

        # 3. ModeFSM v2 update -> smoothed evaluator weights w_t (no per-action soft bonus!)
        _, active_weights = self.fsm_v2.update(root_flat)

        # 4. OscillationGuard adjustments (tabu visit penalty + target commitment + seeded tie-break)
        guard_adj = self.guard.compute_action_adjustments(root_flat, safe_actions)

        # 5. Core-0 Depth-1 & Depth-2 Anchor using Flat Forward Model + UnifiedEvaluator
        anchor_values = {}
        succ_states = {}
        for a_raw in safe_actions:
            a_idx = int(a_raw)
            child = clone_flat_state(root_flat)
            step_pacman_in_place(child, a_idx)
            succ_states[a_idx] = child
            anchor_values[a_idx] = (
                self._core0_flat_expectimax(child, 1, 1, None, active_weights) + guard_adj[a_idx]
            )
        self.last_completed_depth = 1

        c0_deadline = t_start + self.core0_deadline_s
        try:
            d2_values = {}
            for a_raw in safe_actions:
                a_idx = int(a_raw)
                d2_values[a_idx] = (
                    self._core0_flat_expectimax(succ_states[a_idx], 1, 2, c0_deadline, active_weights)
                    + guard_adj[a_idx]
                )
            anchor_values = d2_values
            self.last_completed_depth = 2
        except _Core0Timeout:
            self.timed_out = True

        # 6. Poll SharedMemory briefly for Cores 1-3 deep evaluations
        wait_deadline = t_start + self.sync_wait_limit_s
        async_res = self.bridge.read_action_guidances(self.seq_id)

        while time.perf_counter() < wait_deadline:
            async_res = self.bridge.read_action_guidances(self.seq_id)
            acts = async_res["actions"]
            if all(acts.get(int(a), (0,))[0] >= 3 for a in safe_actions):
                break
            time.sleep(0.0001)

        acts_map = async_res["actions"]
        self.nodes_expanded = self.core0_nodes + async_res["total_nodes"]

        all_have_d3 = all(acts_map.get(int(a), (0,))[0] >= 3 for a in safe_actions)
        if all_have_d3:
            self.last_completed_depth = 3

        best_action_idx = int(safe_actions[0])
        best_score = float("-inf")

        for a_raw in safe_actions:
            a_idx = int(a_raw)
            c0_val = anchor_values[a_idx]
            if all_have_d3 and a_idx in acts_map:
                _, q_d2, q_deep, _ = acts_map[a_idx]
                worker_val = 0.45 * q_d2 + 0.55 * q_deep + guard_adj[a_idx]
                final_val = 0.55 * c0_val + 0.45 * worker_val
            else:
                final_val = c0_val

            if final_val > best_score:
                best_score = final_val
                best_action_idx = a_idx

        return ACTION_NAMES[best_action_idx]

    def getAction(self, state):
        return self.get_action(state)

    def final(self, state):
        if self.bridge is not None:
            self.bridge.set_status(STATUS_EPISODE_DONE)