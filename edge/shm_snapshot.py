"""Lock-Free Shared Memory State Snapshotter & Root-Action Parallel Guidance Buffer."""

from multiprocessing import shared_memory
import numpy as np

ACTION_TO_IDX = {"North": 0, "South": 1, "East": 2, "West": 3}
IDX_TO_ACTION = ("North", "South", "East", "West")
ACTION_DELTAS = ((0, 1), (0, -1), (1, 0), (-1, 0))
REVERSE_ACTION_IDX = (1, 0, 3, 2)  # North<->South, East<->West

STATUS_RUNNING = 0
STATUS_EPISODE_DONE = 1
STATUS_TERMINATE = -1

MAX_GRID_W = 32
MAX_GRID_H = 32
MAX_GHOSTS = 8
MAX_CAPSULES = 8


class SharedMemoryBridge:
    """Fixed-capacity C-contiguous SharedMemory bridge for Root-Action Parallel Expectimax.
    
    Guidance Buffer Layout (4 Action Slots x 8 float64):
    Each cardinal action a_idx in {0:North, 1:South, 2:East, 3:West} has its own dedicated row:
      slot[a_idx] = [seq_id, completed_depth, q_d2, q_deep, nodes_expanded, worker_id, elapsed_ms, 0.0]
    Because each action index is assigned to a specific worker, writes are 100% conflict-free.
    """

    def __init__(
        self,
        num_workers: int = 3,
        create: bool = True,
        state_shm_name: str = None,
        guide_shm_name: str = None,
    ):
        self.num_workers = int(num_workers)
        self._is_owner = bool(create)

        # Header (8 int64 = 64 bytes)
        self.header_bytes = 64
        # Entities: Pacman (2 int16) + Ghosts (MAX_GHOSTS * 6 int16: gx, gy, st, spawn_x, spawn_y, dir_idx)
        # + Capsules (MAX_CAPSULES * 2 int16)
        self.entity_count = 2 + (MAX_GHOSTS * 6) + (MAX_CAPSULES * 2)
        self.entity_bytes = self.entity_count * 2
        self.grid_offset = ((self.header_bytes + self.entity_bytes + 63) // 64) * 64

        self.mask_bytes = (MAX_GRID_W * MAX_GRID_H) * 2
        self.dist_offset = self.grid_offset + self.mask_bytes
        self.dist_bytes = (MAX_GRID_W * MAX_GRID_H * MAX_GRID_W * MAX_GRID_H) * 2
        self.total_state_bytes = self.dist_offset + self.dist_bytes

        # 4 Action Slots (North, South, East, West) x 8 float64
        self.guide_bytes = 4 * 8 * 8

        if create:
            self.state_shm = shared_memory.SharedMemory(create=True, size=self.total_state_bytes)
            self.guide_shm = shared_memory.SharedMemory(create=True, size=self.guide_bytes)
        else:
            self.state_shm = shared_memory.SharedMemory(name=state_shm_name, create=False)
            self.guide_shm = shared_memory.SharedMemory(name=guide_shm_name, create=False)

        self.header_view = np.ndarray((8,), dtype=np.int64, buffer=self.state_shm.buf, offset=0)
        self.entity_view = np.ndarray(
            (self.entity_count,), dtype=np.int16, buffer=self.state_shm.buf, offset=self.header_bytes
        )
        self.food_view = np.ndarray(
            (MAX_GRID_W, MAX_GRID_H), dtype=np.uint8, buffer=self.state_shm.buf, offset=self.grid_offset
        )
        self.walls_view = np.ndarray(
            (MAX_GRID_W, MAX_GRID_H),
            dtype=np.uint8,
            buffer=self.state_shm.buf,
            offset=self.grid_offset + (MAX_GRID_W * MAX_GRID_H),
        )
        self.dist_view = np.ndarray(
            (MAX_GRID_W, MAX_GRID_H, MAX_GRID_W, MAX_GRID_H),
            dtype=np.int16,
            buffer=self.state_shm.buf,
            offset=self.dist_offset,
        )
        self.guide_view = np.ndarray(
            (4, 8), dtype=np.float64, buffer=self.guide_shm.buf, offset=0
        )

        if create:
            self.header_view[:] = 0
            self.entity_view[:] = 0
            self.food_view[:] = 0
            self.walls_view[:] = 1
            self.guide_view[:] = 0.0
            self.guide_view[:, 0] = -1.0

    def configure_layout(self, width: int, height: int, walls_mask: np.ndarray, dist_grid: np.ndarray):
        self.header_view[0] = 1
        self.header_view[4] = int(width)
        self.header_view[5] = int(height)
        self.walls_view[:] = 1
        self.walls_view[:width, :height] = walls_mask.astype(np.uint8)
        self.dist_view[:width, :height, :width, :height] = dist_grid.astype(np.int16)
        self.guide_view[:, 0] = -1.0
        self.header_view[0] = 0

    def write_state_snapshot(self, state, seq_id: int, ghost_spawns: list[tuple[int, int]]) -> None:
        self.header_view[0] = (seq_id << 1) | 1  # Odd = writing

        w = int(self.header_view[4])
        h = int(self.header_view[5])

        px, py = state.getPacmanPosition()
        self.entity_view[0] = int(px)
        self.entity_view[1] = int(py)

        ghosts = state.getGhostStates()
        num_g = min(len(ghosts), MAX_GHOSTS)
        idx = 2
        for g_i in range(num_g):
            g = ghosts[g_i]
            gx, gy = g.getPosition()
            sp_x, sp_y = ghost_spawns[g_i] if g_i < len(ghost_spawns) else (int(gx), int(gy))
            dir_str = g.getDirection() if hasattr(g, "getDirection") else "Stop"
            dir_idx = ACTION_TO_IDX.get(dir_str, -1)
            self.entity_view[idx] = int(gx)
            self.entity_view[idx + 1] = int(gy)
            self.entity_view[idx + 2] = int(g.scaredTimer)
            self.entity_view[idx + 3] = int(sp_x)
            self.entity_view[idx + 4] = int(sp_y)
            self.entity_view[idx + 5] = int(dir_idx)
            idx += 6

        capsules = state.getCapsules()
        num_c = min(len(capsules), MAX_CAPSULES)
        c_base = 2 + (MAX_GHOSTS * 6)
        for c_i in range(num_c):
            cx, cy = capsules[c_i]
            self.entity_view[c_base + c_i * 2] = int(cx)
            self.entity_view[c_base + c_i * 2 + 1] = int(cy)

        self.food_view[:w, :h] = np.asarray(state.getFood().data, dtype=np.uint8)

        self.header_view[1] = STATUS_RUNNING
        self.header_view[2] = int(state.getScore())
        self.header_view[3] = int(state.getNumFood())
        self.header_view[6] = num_g
        self.header_view[7] = num_c

        self.header_view[0] = seq_id << 1  # Even = write complete

    def read_state_snapshot(self) -> tuple:
        seq_before = int(self.header_view[0])
        status = int(self.header_view[1])
        if status != STATUS_RUNNING:
            return status, -1, None

        if (seq_before & 1) == 1 or seq_before == 0:
            return STATUS_RUNNING, -1, None

        score = int(self.header_view[2])
        num_food = int(self.header_view[3])
        w = int(self.header_view[4])
        h = int(self.header_view[5])
        num_g = int(self.header_view[6])
        num_c = int(self.header_view[7])

        entities = self.entity_view.copy()
        food = self.food_view[:w, :h].copy()

        seq_after = int(self.header_view[0])
        if seq_before != seq_after:
            return STATUS_RUNNING, -1, None

        true_seq_id = seq_before >> 1
        px, py = int(entities[0]), int(entities[1])

        ghost_list = []
        for g_i in range(num_g):
            base = 2 + g_i * 6
            ghost_list.append(
                (
                    int(entities[base]),
                    int(entities[base + 1]),
                    int(entities[base + 2]),
                    int(entities[base + 3]),
                    int(entities[base + 4]),
                    int(entities[base + 5]),
                )
            )

        c_base = 2 + (MAX_GHOSTS * 6)
        capsules = []
        for c_i in range(num_c):
            capsules.append((int(entities[c_base + c_i * 2]), int(entities[c_base + c_i * 2 + 1])))

        snapshot = {
            "px": px,
            "py": py,
            "width": w,
            "height": h,
            "ghosts": ghost_list,
            "capsules": capsules,
            "food": food,
            "num_food": num_food,
            "score": score,
        }
        return STATUS_RUNNING, true_seq_id, snapshot

    def write_action_guidance(
        self,
        action_idx: int,
        seq_id: int,
        completed_depth: int,
        q_d2: float,
        q_deep: float,
        nodes: int,
        worker_id: int,
        elapsed_ms: float,
    ) -> None:
        """Writes iterative-deepening result for a single root action."""
        slot = self.guide_view[action_idx]
        slot[1] = float(completed_depth)
        slot[2] = float(q_d2)
        slot[3] = float(q_deep)
        slot[4] = float(nodes)
        slot[5] = float(worker_id)
        slot[6] = float(elapsed_ms)
        slot[0] = float(seq_id)  # Commit seq_id last

    def read_action_guidances(self, current_seq_id: int) -> dict:
        """Reads all completed root-action evaluations matching current_seq_id."""
        results = {}
        total_nodes = 0
        max_depth = 2
        for a_idx in range(4):
            slot = self.guide_view[a_idx]
            comp_seq = int(slot[0])
            if comp_seq == current_seq_id:
                d = int(slot[1])
                q_d2 = float(slot[2])
                q_deep = float(slot[3])
                nodes = int(slot[4])
                total_nodes += nodes
                if d > max_depth:
                    max_depth = d
                results[a_idx] = (d, q_d2, q_deep, nodes)
        return {
            "actions": results,
            "total_nodes": total_nodes,
            "max_depth": max_depth,
        }

    def set_status(self, status_code: int) -> None:
        self.header_view[1] = int(status_code)

    def close_and_unlink(self) -> None:
        for shm in (self.state_shm, self.guide_shm):
            try:
                shm.close()
                if self._is_owner:
                    shm.unlink()
            except Exception:
                pass