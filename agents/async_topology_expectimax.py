"""E5: Topology-Bounded Asynchronous Multi-Core Expectimax Agent for Edge Deployment.

Uses a Persistent Multi-Core Worker Pool (Cores 1, 2, 3) and a Lock-Free SharedMemory
Bridge so worker processes are spawned ONCE per session rather than per episode.
"""

import atexit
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

# Global Persistent Multi-Core Pool agar proses pekerja tidak di-respawn tiap episode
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
    worker_depths = [2, 3, 4][:num_workers]
    new_workers = []

    for w_i, target_d in enumerate(worker_depths):
        core_id = w_i + 1
        p = ctx.Process(
            target=strategic_worker_loop,
            args=(
                w_i,
                core_id,
                target_d,
                bridge.state_shm.name,
                bridge.guide_shm.name,
                num_workers,
                0.014,
            ),
            daemon=True,
        )
        p.start()
        new_workers.append(p)

    _GLOBAL_ASYNC_POOL["bridge"] = bridge
    _GLOBAL_ASYNC_POOL["workers"] = new_workers
    _GLOBAL_ASYNC_POOL["num_workers"] = num_workers

    # Tunggu 1 kali saja di awal sesi sampai ketiga proses worker siap di RAM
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


class AsyncTopologyExpectimaxAgent:
    """E5 (Main Edge Contribution): Lock-Free Asynchronous Multi-Core FSM-Expectimax."""

    __slots__ = (
        "fsm",
        "dist_cache",
        "num_workers",
        "staleness_decay",
        "max_staleness",
        "sync_window_s",
        "bridge",
        "seq_id",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
    )

    def __init__(
        self,
        num_workers: int = 3,
        staleness_decay: float = 0.70,
        max_staleness: int = 2,
        sync_window_s: float = 0.0045,
    ):
        self.fsm = ModeFSM()
        self.dist_cache = None
        self.num_workers = min(3, max(1, int(num_workers)))
        self.staleness_decay = float(staleness_decay)
        self.max_staleness = int(max_staleness)
        # Jendela mikro 4.5 ms bagi Core 1-3 untuk menyuplai Q-values sebelum Core 0 memutuskan
        self.sync_window_s = float(sync_window_s)
        self.bridge: SharedMemoryBridge | None = None
        self.seq_id = 0
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

    def registerInitialState(self, state):
        pin_process_to_cores([0])
        self.dist_cache = get_maze_distance_cache(state)
        self.fsm.bind_state(state)
        self.seq_id = 0

        self.bridge = get_or_create_async_pool(self.num_workers)

        walls_grid = state.getWalls()
        width, height = walls_grid.width, walls_grid.height
        walls_mask = np.asarray(walls_grid.data, dtype=np.uint8)
        self.bridge.configure_layout(width, height, walls_mask, self.dist_cache.grid)

    def _tactical_reflex_evaluate(self, state, root_food_coords) -> float:
        if state.isWin():
            return 500.0 + state.getScore()
        if state.isLose():
            return -500.0 + state.getScore()

        px, py = state.getPacmanPosition()
        dist_row = self.dist_cache.grid[int(px), int(py)]
        val = float(state.getScore())
        num_food = state.getNumFood()

        if num_food > 0 and root_food_coords:
            food_data = state.getFood().data
            min_f = min(
                (int(dist_row[fx, fy]) for fx, fy in root_food_coords if food_data[fx][fy]),
                default=0,
            )
            val -= 1.5 * min_f
            val -= 4.0 * num_food

        capsules = state.getCapsules()
        if capsules:
            min_c = min(int(dist_row[int(cx), int(cy)]) for cx, cy in capsules)
            val -= 2.0 * min_c
            val -= 20.0 * len(capsules)

        for g in state.getGhostStates():
            gx, gy = g.getPosition()
            g_dist = int(dist_row[int(gx), int(gy)])
            if g.scaredTimer > 0:
                val += 50.0 / (g_dist + 1.0)
            else:
                if g_dist <= 1:
                    val -= 400.0
                elif g_dist <= 3:
                    val -= 80.0 / g_dist

        return val

    def get_action(self, state):
        t_start = time.perf_counter()
        legal = [a for a in state.getLegalPacmanActions() if a != "Stop"]
        if not legal:
            return "Stop"

        if self.dist_cache is None or self.bridge is None:
            self.registerInitialState(state)

        # 1. Publikasikan snapshot terbaru ke SharedMemory agar Core 1, 2, 3 langsung bekerja!
        self.seq_id += 1
        self.bridge.write_state_snapshot(state, self.seq_id)

        if len(legal) == 1:
            self.last_completed_depth = 2
            self.nodes_expanded = 4
            self.timed_out = False
            return legal[0]

        # 2. Sementara Core 1-3 menghitung di latar belakang, Core 0 menghitung FSM & Reflex O(1)
        mode = self.fsm.determine_mode(state)
        root_food_coords = state.getFood().asList()

        fsm_bonuses = {}
        tactical_scores = {}
        for action in legal:
            successor = state.generatePacmanSuccessor(action)
            bonus = self.fsm.compute_soft_guidance(state, action, successor, mode)
            reflex_val = self._tactical_reflex_evaluate(successor, root_food_coords)
            fsm_bonuses[action] = bonus
            tactical_scores[action] = reflex_val + bonus

        # 3. Poll SharedMemory secara non-blocking dalam jendela mikro (maks 4.5 ms)
        # Begitu Core 1 (d=2) dan Core 2 (d=3) selesai (biasanya < 1.8 ms!), langsung ambil hasilnya!
        poll_deadline = t_start + self.sync_window_s
        guidance = None
        while time.perf_counter() < poll_deadline:
            guidance = self.bridge.read_latest_guidance(
                current_seq_id=self.seq_id, max_staleness=self.max_staleness
            )
            if guidance is not None and guidance["staleness"] == 0 and guidance["depth"] >= 3:
                break
            time.sleep(0.0001)

        if guidance is None:
            guidance = self.bridge.read_latest_guidance(
                current_seq_id=self.seq_id, max_staleness=self.max_staleness
            )

        # 4. Fusi Keputusan Taktikal (Core 0) + Strategis (Cores 1-3)
        if guidance is not None:
            q_vec = guidance["q_values"]
            staleness = guidance["staleness"]
            weight = self.staleness_decay ** staleness
            self.last_completed_depth = guidance["depth"]
            self.nodes_expanded = guidance["nodes"]
            self.timed_out = staleness > 0

            best_action = legal[0]
            best_total = float("-inf")
            for action in legal:
                a_idx = ACTION_TO_IDX.get(action, -1)
                if a_idx >= 0 and q_vec[a_idx] > -1e8:
                    strat_val = q_vec[a_idx] + fsm_bonuses[action]
                    fused_val = (1.0 - 0.75 * weight) * tactical_scores[action] + (0.75 * weight) * strat_val
                else:
                    fused_val = tactical_scores[action]

                if fused_val > best_total:
                    best_total = fused_val
                    best_action = action
            return best_action

        self.last_completed_depth = 1
        self.nodes_expanded = len(legal)
        self.timed_out = True
        return max(legal, key=lambda a: tactical_scores[a])

    def getAction(self, state):
        return self.get_action(state)

    def final(self, state):
        if self.bridge is not None:
            self.bridge.set_status(STATUS_EPISODE_DONE)