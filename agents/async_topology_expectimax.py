"""E5: Topology-Bounded Asynchronous Multi-Core Expectimax Agent for Edge Deployment.

Fixes oscillation, step inflation, and scared-ghost hesitation via:
1. Uniform-Horizon Comparison: Deep worker Q-values (d=3) are fused ONLY when all
   legal actions have completed to the same depth, preventing cross-depth skew.
2. Anti-Oscillation Tabu Memory: Penalizes immediate step-backs (t-1, t-2) when
   not actively evading a close ghost, eliminating back-and-forth thrashing.
3. Decisive Scared-Ghost Pursuit: Uses exact float Manhattan/Maze distance on Core 0
   when scared ghosts are at fractional coordinates (0.5x speed).
"""

import atexit
from collections import deque
import time
import multiprocessing as mp
import numpy as np
from evaluator.maze_distance import get_maze_distance_cache
from fsm.mode_fsm import ModeFSM
from edge.cpu_affinity import pin_process_to_cores
from edge.shm_snapshot import (
    SharedMemoryBridge,
    ACTION_TO_IDX,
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
    """E5 (Main Edge Contribution): Cooperative 4-Core Root-Parallel FSM-Expectimax."""

    __slots__ = (
        "fsm",
        "dist_cache",
        "num_workers",
        "core0_deadline_s",
        "sync_wait_limit_s",
        "bridge",
        "seq_id",
        "ghost_spawns",
        "pos_history",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
        "core0_nodes",
    )

    def __init__(
        self,
        num_workers: int = 3,
        core0_deadline_s: float = 0.015,
        sync_wait_limit_s: float = 0.016,
    ):
        self.fsm = ModeFSM()
        self.dist_cache = None
        self.num_workers = min(3, max(1, int(num_workers)))
        self.core0_deadline_s = float(core0_deadline_s)
        self.sync_wait_limit_s = float(sync_wait_limit_s)
        self.bridge: SharedMemoryBridge | None = None
        self.seq_id = 0
        self.ghost_spawns: list[tuple[int, int]] = []
        self.pos_history: deque = deque(maxlen=6)
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False
        self.core0_nodes = 0

    def registerInitialState(self, state):
        pin_process_to_cores([0])
        self.dist_cache = get_maze_distance_cache(state)
        self.fsm.bind_state(state)
        self.seq_id = 0
        self.pos_history.clear()
        self.ghost_spawns = [
            (int(g.getPosition()[0]), int(g.getPosition()[1])) for g in state.getGhostStates()
        ]

        self.bridge = get_or_create_async_pool(self.num_workers)

        walls_grid = state.getWalls()
        width, height = walls_grid.width, walls_grid.height
        walls_mask = np.asarray(walls_grid.data, dtype=np.uint8)
        self.bridge.configure_layout(width, height, walls_mask, self.dist_cache.grid)

    def _fast_leaf_evaluate(self, state, root_food_coords) -> float:
        if state.isWin():
            return 500.0 + state.getScore()
        if state.isLose():
            return -500.0 + state.getScore()

        px, py = state.getPacmanPosition()
        ipx, ipy = int(px), int(py)
        dist_row = self.dist_cache.grid[ipx, ipy]
        val = float(state.getScore())
        num_food = state.getNumFood()

        if num_food > 0 and root_food_coords:
            food_data = state.getFood().data
            min_f = min(
                (int(dist_row[fx, fy]) for fx, fy in root_food_coords if food_data[fx][fy]),
                default=0,
            )
            val -= 1.8 * min_f
            val -= 4.5 * num_food

        capsules = state.getCapsules()
        if capsules:
            min_c = min(int(dist_row[int(cx), int(cy)]) for cx, cy in capsules)
            val -= 2.5 * min_c
            val -= 22.0 * len(capsules)

        for g in state.getGhostStates():
            gx, gy = g.getPosition()
            # Use exact fractional tie-breaker for half-speed scared ghosts!
            grid_d = int(dist_row[int(round(gx)), int(round(gy))])
            frac_d = abs(px - gx) + abs(py - gy)
            eff_d = frac_d if grid_d <= 2 else float(grid_d)

            if g.scaredTimer > 0:
                if g.scaredTimer > eff_d:
                    val += 120.0 / (eff_d + 0.5)
                else:
                    val += 40.0 / (eff_d + 1.0)
            else:
                if grid_d <= 1 or frac_d <= 1.1:
                    val -= 420.0
                elif grid_d == 2:
                    val -= 65.0
                elif grid_d == 3:
                    val -= 25.0

        return val

    def _core0_expectimax(self, state, agent_idx: int, depth: int, deadline: float, root_food_coords) -> float:
        self.core0_nodes += 1
        if deadline is not None and (self.core0_nodes & 15) == 0 and time.perf_counter() >= deadline:
            raise _Core0Timeout

        if state.isWin() or state.isLose() or depth == 0:
            return self._fast_leaf_evaluate(state, root_food_coords)

        num_agents = state.getNumAgents()
        next_agent = (agent_idx + 1) % num_agents
        next_depth = depth - 1 if next_agent == 0 else depth
        legal = state.getLegalActions(agent_idx)
        if not legal:
            return self._fast_leaf_evaluate(state, root_food_coords)

        if agent_idx == 0:
            actions = [a for a in legal if a != "Stop"]
            if not actions:
                return self._fast_leaf_evaluate(state, root_food_coords)
            best = float("-inf")
            for a in actions:
                v = self._core0_expectimax(
                    state.generateSuccessor(0, a), next_agent, next_depth, deadline, root_food_coords
                )
                if v > best:
                    best = v
            return best

        if num_agents > 3:
            px, py = state.getPacmanPosition()
            gx, gy = state.getGhostPosition(agent_idx)
            if int(self.dist_cache.grid[int(px), int(py), int(gx), int(gy)]) > 7:
                return self._core0_expectimax(
                    state.generateSuccessor(agent_idx, legal[0]),
                    next_agent,
                    next_depth,
                    deadline,
                    root_food_coords,
                )

        prob = 1.0 / len(legal)
        exp_val = 0.0
        for a in legal:
            exp_val += prob * self._core0_expectimax(
                state.generateSuccessor(agent_idx, a), next_agent, next_depth, deadline, root_food_coords
            )
        return exp_val

    def get_action(self, state):
        t_start = time.perf_counter()
        self.core0_nodes = 0
        self.timed_out = False

        cur_pos = state.getPacmanPosition()
        legal = [a for a in state.getLegalPacmanActions() if a != "Stop"]
        if not legal:
            return "Stop"

        if self.dist_cache is None or self.bridge is None:
            self.registerInitialState(state)

        # 1. Dispatch snapshot to SharedMemory for Cores 1-3
        self.seq_id += 1
        self.bridge.write_state_snapshot(state, self.seq_id, self.ghost_spawns)

        if len(legal) == 1:
            self.pos_history.append(cur_pos)
            self.last_completed_depth = 2
            self.nodes_expanded = 4
            return legal[0]

        # 2. Compute ModeFSM + Anti-Oscillation Hysteresis + Core-0 Exact Anchor
        mode = self.fsm.determine_mode(state)
        root_food_coords = state.getFood().asList()
        dist_row = self.dist_cache.grid[int(cur_pos[0]), int(cur_pos[1])]

        min_active_ghost_d = min(
            (
                int(dist_row[int(g.getPosition()[0]), int(g.getPosition()[1])])
                for g in state.getGhostStates()
                if g.scaredTimer <= 1
            ),
            default=99,
        )

        candidates = []
        next_positions = {}
        anti_osc_bonus = {}

        for action in legal:
            successor = state.generatePacmanSuccessor(action)
            npos = successor.getPacmanPosition()
            next_positions[action] = npos
            bonus = self.fsm.compute_soft_guidance(state, action, successor, mode)

            # Anti-Oscillation Penalty: discourage stepping back onto recent positions
            # when no active ghost is forcing an emergency retreat (min_active_ghost_d > 3)
            osc_pen = 0.0
            if min_active_ghost_d > 3 and len(self.pos_history) >= 1:
                if npos == self.pos_history[-1]:
                    osc_pen -= 18.0
                if len(self.pos_history) >= 3 and npos == self.pos_history[-3]:
                    osc_pen -= 12.0
            # Immediate reward for eating a pellet or scared ghost on the very next step
            if successor.getNumFood() < state.getNumFood():
                osc_pen += 8.0
            if successor.getScore() - state.getScore() >= 150:
                osc_pen += 80.0

            anti_osc_bonus[action] = osc_pen
            candidates.append((bonus + osc_pen, action, successor))

        candidates.sort(key=lambda item: item[0], reverse=True)

        # Guaranteed Depth-1 safety evaluation on Core 0
        anchor_values = {}
        for total_bonus, action, successor in candidates:
            anchor_values[action] = (
                self._core0_expectimax(successor, 1, 1, None, root_food_coords) + total_bonus
            )
        self.last_completed_depth = 1

        # Depth-2 Anchor on Core 0
        c0_deadline = t_start + self.core0_deadline_s
        try:
            d2_values = {}
            for total_bonus, action, successor in candidates:
                d2_values[action] = (
                    self._core0_expectimax(successor, 1, 2, c0_deadline, root_food_coords)
                    + total_bonus
                )
            anchor_values = d2_values
            self.last_completed_depth = 2
        except _Core0Timeout:
            self.timed_out = True

        # 3. Poll SharedMemory up to sync_wait_limit_s (16 ms) for all legal actions to reach d=3
        wait_deadline = t_start + self.sync_wait_limit_s
        async_res = self.bridge.read_action_guidances(self.seq_id)

        while time.perf_counter() < wait_deadline:
            async_res = self.bridge.read_action_guidances(self.seq_id)
            acts = async_res["actions"]
            if len(acts) >= len(legal) and all(
                acts.get(ACTION_TO_IDX[a], (0,))[0] >= 3 for a in legal
            ):
                break
            time.sleep(0.0001)

        # 4. Uniform-Horizon Fusion (Prevents Cross-Depth Skew Oscillation!)
        acts_map = async_res["actions"]
        self.nodes_expanded = self.core0_nodes + async_res["total_nodes"]

        all_have_d3 = len(acts_map) >= len(legal) and all(
            acts_map.get(ACTION_TO_IDX[a], (0,))[0] >= 3 for a in legal
        )
        all_have_d2 = len(acts_map) >= len(legal) and all(
            acts_map.get(ACTION_TO_IDX[a], (0,))[0] >= 2 for a in legal
        )

        if all_have_d3:
            self.last_completed_depth = 3
        elif all_have_d2 or self.last_completed_depth >= 2:
            self.last_completed_depth = 2

        best_action = candidates[0][1]
        best_score = float("-inf")

        for total_bonus, action, _ in candidates:
            a_idx = ACTION_TO_IDX.get(action, -1)
            c0_val = anchor_values[action]

            if all_have_d3 and a_idx in acts_map:
                # All legal moves reached depth 3: compare fairly at uniform horizon!
                _, q_d2, q_deep, _ = acts_map[a_idx]
                worker_blended = (0.45 * q_d2 + 0.55 * q_deep) + total_bonus
                final_val = 0.50 * c0_val + 0.50 * worker_blended
            elif all_have_d2 and a_idx in acts_map:
                # All legal moves reached depth 2: compare using uniform depth-2 values
                _, q_d2, _, _ = acts_map[a_idx]
                final_val = 0.65 * c0_val + 0.35 * (q_d2 + total_bonus)
            else:
                final_val = c0_val

            if final_val > best_score:
                best_score = final_val
                best_action = action

        self.pos_history.append(cur_pos)
        return best_action

    def getAction(self, state):
        return self.get_action(state)

    def final(self, state):
        if self.bridge is not None:
            self.bridge.set_status(STATUS_EPISODE_DONE)