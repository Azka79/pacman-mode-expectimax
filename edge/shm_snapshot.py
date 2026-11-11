"""Lock-Free Shared Memory State Snapshotter & Persistent Strategic Guidance Buffer."""

from multiprocessing import shared_memory
import numpy as np

ACTION_TO_IDX = {"North": 0, "South": 1, "East": 2, "West": 3}
IDX_TO_ACTION = ("North", "South", "East", "West")
ACTION_DELTAS = ((0, 1), (0, -1), (1, 0), (-1, 0))

STATUS_RUNNING = 0
STATUS_EPISODE_DONE = 1
STATUS_TERMINATE = -1

MAX_GRID_W = 32
MAX_GRID_H = 32
MAX_GHOSTS = 8
MAX_CAPSULES = 8


class SharedMemoryBridge:
    """Fixed-capacity C-contiguous SharedMemory bridge supporting all Pac-Man layouts
    without reallocating shared memory or respawning worker processes across episodes.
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

        # Header (8 int64 = 64 bytes):
        # [0]: seqlock_id, [1]: status, [2]: score, [3]: num_food,
        # [4]: width, [5]: height, [6]: num_ghosts, [7]: num_capsules
        self.header_bytes = 64
        # Entities: Pacman (2 int16) + Ghosts (MAX_GHOSTS * 3 int16) + Capsules (MAX_CAPSULES * 2 int16)
        self.entity_count = 2 + (MAX_GHOSTS * 3) + (MAX_CAPSULES * 2)
        self.entity_bytes = self.entity_count * 2
        self.grid_offset = ((self.header_bytes + self.entity_bytes + 63) // 64) * 64

        # Food mask (32x32 uint8 = 1024B) + Walls mask (32x32 uint8 = 1024B)
        self.mask_bytes = (MAX_GRID_W * MAX_GRID_H) * 2
        self.dist_offset = self.grid_offset + self.mask_bytes
        # Precomputed 4D BFS Distance LUT (32x32x32x32 int16 = 2,097,152 bytes = 2 MB)
        self.dist_bytes = (MAX_GRID_W * MAX_GRID_H * MAX_GRID_W * MAX_GRID_H) * 2
        self.total_state_bytes = self.dist_offset + self.dist_bytes

        # Guidance Buffer: per worker 8 float64 [seq_id, depth, nodes, Q_N, Q_S, Q_E, Q_W, dt_ms]
        self.guide_bytes = self.num_workers * 8 * 8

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
            (self.num_workers, 8), dtype=np.float64, buffer=self.guide_shm.buf, offset=0
        )

        if create:
            self.header_view[:] = 0
            self.entity_view[:] = 0
            self.food_view[:] = 0
            self.walls_view[:] = 1
            self.guide_view[:] = 0.0
            self.guide_view[:, 0] = -1.0

    def configure_layout(self, width: int, height: int, walls_mask: np.ndarray, dist_grid: np.ndarray):
        """Dipanggil 1 kali di awal episode untuk memuat topologi dinding & matriks jarak BFS."""
        self.header_view[0] = 1  # Odd seqlock
        self.header_view[4] = int(width)
        self.header_view[5] = int(height)
        self.walls_view[:] = 1
        self.walls_view[:width, :height] = walls_mask.astype(np.uint8)
        self.dist_view[:width, :height, :width, :height] = dist_grid.astype(np.int16)
        self.guide_view[:, 0] = -1.0
        self.header_view[0] = 0

    def write_state_snapshot(self, state, seq_id: int) -> None:
        """[TACTICAL CORE 0] Menulis GameState ke SharedMemory dalam < 0.03 ms dengan Seqlock."""
        self.header_view[0] = (seq_id << 1) | 1  # Ganjil = sedang menulis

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
            self.entity_view[idx] = int(gx)
            self.entity_view[idx + 1] = int(gy)
            self.entity_view[idx + 2] = int(g.scaredTimer)
            idx += 3

        capsules = state.getCapsules()
        num_c = min(len(capsules), MAX_CAPSULES)
        c_base = 2 + (MAX_GHOSTS * 3)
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

        self.header_view[0] = seq_id << 1  # Genap = selesai menulis

    def read_state_snapshot(self) -> tuple:
        """[STRATEGIC CORES 1-3] Membaca snapshot state secara atomik dengan verifikasi Seqlock."""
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
            base = 2 + g_i * 3
            ghost_list.append((int(entities[base]), int(entities[base + 1]), int(entities[base + 2])))

        c_base = 2 + (MAX_GHOSTS * 3)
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

    def write_strategic_guidance(
        self, worker_id: int, seq_id: int, depth: int, nodes: int, q_values: np.ndarray, elapsed_ms: float
    ) -> None:
        slot = self.guide_view[worker_id]
        slot[3:7] = q_values
        slot[1] = float(depth)
        slot[2] = float(nodes)
        slot[7] = float(elapsed_ms)
        slot[0] = float(seq_id)

    def read_latest_guidance(self, current_seq_id: int, max_staleness: int = 2) -> dict | None:
        best_q = None
        best_depth = 0
        best_age = 999
        total_nodes = 0
        exact_match_count = 0

        for w_i in range(self.num_workers):
            slot = self.guide_view[w_i]
            comp_seq = int(slot[0])
            if comp_seq <= 0:
                continue
            age = current_seq_id - comp_seq
            if 0 <= age <= max_staleness:
                if age == 0:
                    exact_match_count += 1
                depth = int(slot[1])
                nodes = int(slot[2])
                total_nodes += nodes
                if (age < best_age) or (age == best_age and depth > best_depth):
                    best_depth = depth
                    best_age = age
                    best_q = slot[3:7].copy()

        if best_q is None:
            return None

        return {
            "q_values": best_q,
            "depth": best_depth,
            "staleness": best_age,
            "nodes": total_nodes,
            "fresh_workers": exact_match_count,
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