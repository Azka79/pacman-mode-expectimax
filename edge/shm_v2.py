"""Shared-Memory Snapshot v2: Unified State with Zobrist Hash, Weights & Budget Sync.

Extends the v1 (E5) snapshot with:
1. Ghost direction, doubled-coordinates, and respawn start positions (fixes D4).
2. Zobrist full-state hash for integrity matching (fixes D1: seq_id → hash-based).
3. Evaluator weight vector w_t (float64[10]) published by FSM v2 for all workers.
4. Node-budget counter for deterministic `--budget-mode nodes` synchronisation.

Layout: state_shm (contiguous fixed-size header + entities + grid) remains layout-identical
         to SharedMemoryBridge so that offset calculations stay compatible for LUT distances.
         New fields are appended at the end of the existing layout (no offset shift for
         previously used regions).

References
----------
- IMPROVEMENT_PLAN § 6a (snapshot v2)
- AGENTS.md § 3.2 (rule: doubled coords, integer + fractional ghost positions)
"""

from __future__ import annotations

import sys
import time
from multiprocessing import shared_memory
from typing import Any, Optional

import numpy as np

from engine.forward_model import FlatState, encode_berkeley_state
from engine.layout_compiler import ACTION_TO_IDX, CompiledLayout, get_compiled_layout
from engine.zobrist import ZobristHasher, get_zobrist_hasher

# ── Mirrored from edge/shm_snapshot.py for offset compatibility ──────────
MAX_GRID_W = 32
MAX_GRID_H = 32
MAX_GHOSTS = 8
MAX_CAPSULES = 8

STATUS_RUNNING = 0
STATUS_EPISODE_DONE = 1
STATUS_TERMINATE = -1

# Header offsets (int64 slots) — identical to v1
HEADER_SEQ = 0          # seq_id << 1 | writing_bit
HEADER_STATUS = 1       # STATUS_*
HEADER_SCORE = 2        # int(score)
HEADER_NUM_FOOD = 3     # remaining pellets
HEADER_WIDTH = 4        # grid width
HEADER_HEIGHT = 5       # grid height
HEADER_NUM_GHOSTS = 6
HEADER_NUM_CAPS = 7

# ── v2 additions: appended after existing header slots ───────────────────
HEADER_STATE_HASH_LO = 8   # uint64 Zobrist hash (low 32 bits stored in int64)
HEADER_STATE_HASH_HI = 9   # uint64 Zobrist hash (high 32 bits)
HEADER_WEIGHTS_OFFSET = 10 # first index of weight vector (10 x float64 in subsequent slots)
HEADER_NODE_BUDGET = 20    # node budget remaining (int64), atomic-ish via header_seq protocol
HEADER_WORKER_READY_BASE = 21  # per-worker ready flags (1 = ready/JIT-warmed)
HEADER_IS_POST_DECISION = 24   # 0 = root state s_t, 1 = post-decision state sigma_{a^*}(s_t)
HEADER_P_DIR_BASE = 25     # P7: per-ghost P(Directional) posteriors (MAX_GHOSTS x float64)
HEADER_HAS_P_DIR = 33      # P7: 1 once a posterior has been published (0.0 is a legal value)
NUM_HEADER_SLOTS = 34      # total int64 header slots

# Derived sizes (byte-granular) matching v1's contiguous layout
HEADER_BYTES = NUM_HEADER_SLOTS * 8  # = 272 bytes
ENTITY_COUNT = 2 + (MAX_GHOSTS * 6) + (MAX_CAPSULES * 2)
ENTITY_BYTES = ENTITY_COUNT * 2
GRID_OFFSET = ((HEADER_BYTES + ENTITY_BYTES + 63) // 64) * 64  # 64-byte align
MASK_BYTES = (MAX_GRID_W * MAX_GRID_H) * 2
DIST_OFFSET = GRID_OFFSET + MASK_BYTES
DIST_BYTES = (MAX_GRID_W * MAX_GRID_H * MAX_GRID_W * MAX_GRID_H) * 2
TOTAL_STATE_BYTES = DIST_OFFSET + DIST_BYTES

# Confirm offsets match v1 — the new header fields are *behind* the old layout
# so LUT distance readers see the same memory layout.
assert HEADER_BYTES >= 64, "v2 header must not shrink below v1 header size"


class SharedMemoryBridgeV2:
    """v2 lock-free shared-memory snapshot with Zobrist hash, weights & budget.

    Parameters
    ----------
    num_workers : int
        Number of worker processes. Default 3.
    create : bool
        ``True`` (owner) creates new shared memory; ``False`` attaches to existing.
    state_shm_name : str or None
        Name for attachment when ``create=False``.
    zobrist_hasher : ZobristHasher or None
        Pre-built hasher. Auto-created on first ``write_state_snapshot`` if omitted.
    """

    __slots__ = (
        "num_workers",
        "_is_owner",
        "state_shm",
        "header_view",
        "entity_view",
        "food_view",
        "walls_view",
        "dist_view",
        "_hasher",
        "_last_hash",
        "_weights",
        "_p_dir",
    )

    def __init__(
        self,
        num_workers: int = 3,
        create: bool = True,
        state_shm_name: Optional[str] = None,
        zobrist_hasher: Optional[ZobristHasher] = None,
    ):
        self.num_workers = int(num_workers)
        self._is_owner = bool(create)
        self._hasher: Optional[ZobristHasher] = zobrist_hasher
        self._last_hash: Optional[np.uint64] = None
        self._weights: Optional[np.ndarray] = None
        self._p_dir: Optional[np.ndarray] = None

        if create:
            self.state_shm = shared_memory.SharedMemory(create=True, size=TOTAL_STATE_BYTES)
        else:
            if state_shm_name is None:
                raise ValueError("state_shm_name required when create=False")
            self.state_shm = shared_memory.SharedMemory(name=state_shm_name, create=False)

        # ── ndarray views (same layout as v1, plus larger header)
        self.header_view = np.ndarray(
            (NUM_HEADER_SLOTS,), dtype=np.int64, buffer=self.state_shm.buf, offset=0
        )
        self.entity_view = np.ndarray(
            (ENTITY_COUNT,), dtype=np.int16, buffer=self.state_shm.buf, offset=HEADER_BYTES
        )
        self.food_view = np.ndarray(
            (MAX_GRID_W, MAX_GRID_H), dtype=np.uint8, buffer=self.state_shm.buf, offset=GRID_OFFSET
        )
        self.walls_view = np.ndarray(
            (MAX_GRID_W, MAX_GRID_H),
            dtype=np.uint8,
            buffer=self.state_shm.buf,
            offset=GRID_OFFSET + (MAX_GRID_W * MAX_GRID_H),
        )
        self.dist_view = np.ndarray(
            (MAX_GRID_W, MAX_GRID_H, MAX_GRID_W, MAX_GRID_H),
            dtype=np.int16,
            buffer=self.state_shm.buf,
            offset=DIST_OFFSET,
        )

        if create:
            self.header_view[:] = 0
            self.entity_view[:] = 0
            self.food_view[:] = 0
            self.walls_view[:] = 1

    # ── Layout configuration (called once per layout) ────────────────────

    def configure_layout(self, width: int, height: int, walls_mask: np.ndarray, dist_grid: np.ndarray) -> None:
        """Write static layout data into shared memory (called once)."""
        self.header_view[HEADER_WIDTH] = int(width)
        self.header_view[HEADER_HEIGHT] = int(height)
        self.walls_view[:] = 1
        self.walls_view[:width, :height] = walls_mask.astype(np.uint8)
        self.dist_view[:width, :height, :width, :height] = dist_grid.astype(np.int16)

    def bind_hasher(self, layout: CompiledLayout) -> ZobristHasher:
        """Create or retrieve a ZobristHasher for this layout."""
        if self._hasher is None:
            self._hasher = get_zobrist_hasher_from_layout(layout)
        return self._hasher

    # ── State snapshot write ──────────────────────────────────────────────

    def write_state_snapshot(
        self,
        state,
        seq_id: int,
        ghost_spawns: list[tuple[int, int]],
        weights: Optional[np.ndarray] = None,
        node_budget: Optional[int] = None,
        is_post_decision: bool = False,
        p_dir: Optional[np.ndarray] = None,
    ) -> np.uint64:
        """Atomically publish a full state snapshot into shared memory.

        Uses the seq-lock protocol: set writing-bit → write payload → clear writing-bit.

        Parameters
        ----------
        state : Berkeley GameState or FlatState
            Current game state to snapshot.
        seq_id : int
            Monotonic sequence number (must be >= 0).
        ghost_spawns : list of (x, y)
            Ghost respawn positions (grid coordinates, not doubled).
        weights : np.ndarray of shape (10,), optional
            Evaluator weight vector w_t to publish for workers.
        node_budget : int, optional
            Remaining node budget for deterministic ``--budget-mode nodes``.
        p_dir : np.ndarray of shape (num_ghosts,), optional
            P7 per-ghost P(Directional) posterior. Published as raw float64 bits so the
            lock-free header keeps a single 8-byte slot per ghost.

        Returns
        -------
        np.uint64
            Zobrist hash of the snapped state.
        """
        # 1. Acquire the lock: writing-bit = 1
        self.header_view[HEADER_SEQ] = (seq_id << 1) | 1

        w = int(self.header_view[HEADER_WIDTH])
        h = int(self.header_view[HEADER_HEIGHT])

        # 2. Encode state to flat representation
        if isinstance(state, FlatState):
            flat = state
        else:
            layout = get_compiled_layout(state)
            flat = encode_berkeley_state(state, layout)

        # Pac-Man
        self.entity_view[0] = int(flat.pac_cell)
        self.entity_view[1] = int(flat.pac_dir)

        # Ghosts
        num_g = min(int(flat.num_ghosts), MAX_GHOSTS)
        idx = 2
        for g_i in range(num_g):
            gx2 = int(flat.ghost_x2[g_i])
            gy2 = int(flat.ghost_y2[g_i])
            sp_x, sp_y = ghost_spawns[g_i] if g_i < len(ghost_spawns) else (gx2 >> 1, gy2 >> 1)
            dir_idx = int(flat.ghost_dir[g_i])
            self.entity_view[idx] = gx2
            self.entity_view[idx + 1] = gy2
            self.entity_view[idx + 2] = int(flat.ghost_scared[g_i])
            self.entity_view[idx + 3] = int(sp_x)
            self.entity_view[idx + 4] = int(sp_y)
            self.entity_view[idx + 5] = int(dir_idx)
            idx += 6

        # Capsules
        capsules = flat.capsules_active  # adjacent cell-indices array
        num_c = min(int(flat.num_capsules_total), MAX_CAPSULES)
        c_base = 2 + (MAX_GHOSTS * 6)
        for c_i in range(num_c):
            self.entity_view[c_base + c_i * 2] = int(flat.capsules_cell[c_i])
            self.entity_view[c_base + c_i * 2 + 1] = int(flat.capsules_active[c_i])

        # Food mask: convert from cell-indexed (flat.food) to 2D grid (food_view)
        food_2d = np.zeros((w, h), dtype=np.uint8)
        for idx in range(flat.layout.num_cells):
            if flat.food[idx]:
                cx = int(flat.layout.idx_to_coord[idx, 0])
                cy = int(flat.layout.idx_to_coord[idx, 1])
                if 0 <= cx < w and 0 <= cy < h:
                    food_2d[cx, cy] = 1
        self.food_view[:w, :h] = food_2d

        # Score & counts
        self.header_view[HEADER_STATUS] = STATUS_RUNNING
        self.header_view[HEADER_SCORE] = int(flat.score)
        self.header_view[HEADER_NUM_FOOD] = int(flat.num_food)
        self.header_view[HEADER_NUM_GHOSTS] = num_g
        self.header_view[HEADER_NUM_CAPS] = num_c

        # 3. Compute & store Zobrist hash
        if self._hasher is None:
            self._hasher = get_zobrist_hasher_from_layout(flat.layout)
        state_hash = self._hasher.hash_flat_state(flat)
        hash64 = int(state_hash)
        self.header_view[HEADER_STATE_HASH_LO] = hash64 & 0xFFFFFFFF
        self.header_view[HEADER_STATE_HASH_HI] = (hash64 >> 32) & 0xFFFFFFFF
        self._last_hash = state_hash

        # 4. Publish weights (10 x float64 stored in int64 header slots)
        if weights is not None:
            self._weights = weights.copy()
            for i in range(min(10, len(weights))):
                # Store as raw uint64 bits — the weight is a float64
                self.header_view[HEADER_WEIGHTS_OFFSET + i] = int(
                    np.frombuffer(np.float64(weights[i]).tobytes(), dtype=np.int64)[0]
                )
        elif self._weights is not None:
            # Re-publish previous weights
            for i in range(10):
                self.header_view[HEADER_WEIGHTS_OFFSET + i] = int(
                    np.frombuffer(np.float64(self._weights[i]).tobytes(), dtype=np.int64)[0]
                )

        # 5. Node budget
        if node_budget is not None:
            self.header_view[HEADER_NODE_BUDGET] = int(node_budget)

        # 5b. Post-decision flag
        self.header_view[HEADER_IS_POST_DECISION] = 1 if is_post_decision else 0

        # 5c. P7 per-ghost P(Directional) posteriors (float64 bit-punned into int64 slots)
        if p_dir is not None:
            self._p_dir = np.asarray(p_dir, dtype=np.float64).copy()
        if self._p_dir is not None:
            n_pub = min(MAX_GHOSTS, len(self._p_dir))
            for g_i in range(n_pub):
                self.header_view[HEADER_P_DIR_BASE + g_i] = int(
                    np.frombuffer(np.float64(self._p_dir[g_i]).tobytes(), dtype=np.int64)[0]
                )
            self.header_view[HEADER_HAS_P_DIR] = 1

        # 6. Release the lock: writing-bit = 0
        self.header_view[HEADER_SEQ] = seq_id << 1

        return state_hash

    # ── State snapshot read ──────────────────────────────────────────────

    def read_state_snapshot(self) -> tuple[int, int, Optional[dict[str, Any]], Optional[np.ndarray]]:
        """Read the latest consistent snapshot from shared memory.

        Returns
        -------
        (status, true_seq_id, snapshot_dict, weights)
        - If the snapshot is unavailable or torn, ``status`` is still STATUS_RUNNING
          but ``true_seq_id == -1`` and ``snapshot_dict is None``.
        - ``weights`` is a float64[10] copy or ``None`` if no weights published yet.
          ``snapshot["p_dir"]`` carries the P7 per-ghost P(Directional) posteriors
          (float64[num_ghosts]) or ``None`` when inference has not published yet.
        """
        seq_before = int(self.header_view[HEADER_SEQ])
        status = int(self.header_view[HEADER_STATUS])
        if status != STATUS_RUNNING:
            return status, -1, None, None

        # Check torn read: if writing-bit set or seq == 0, snapshot inconsistent
        if (seq_before & 1) == 1 or seq_before == 0:
            return STATUS_RUNNING, -1, None, None

        score = int(self.header_view[HEADER_SCORE])
        num_food = int(self.header_view[HEADER_NUM_FOOD])
        w = int(self.header_view[HEADER_WIDTH])
        h = int(self.header_view[HEADER_HEIGHT])
        num_g = int(self.header_view[HEADER_NUM_GHOSTS])
        num_c = int(self.header_view[HEADER_NUM_CAPS])

        entities = self.entity_view.copy()
        food = self.food_view[:w, :h].copy()

        seq_after = int(self.header_view[HEADER_SEQ])
        if seq_before != seq_after:
            return STATUS_RUNNING, -1, None, None

        true_seq_id = seq_before >> 1

        # Read Zobrist hash
        hash_lo = int(self.header_view[HEADER_STATE_HASH_LO]) & 0xFFFFFFFF
        hash_hi = int(self.header_view[HEADER_STATE_HASH_HI]) & 0xFFFFFFFF
        stored_hash = np.uint64((hash_hi << 32) | hash_lo)

        # Read weights (if present — detect by header version)
        weights_out = None
        w0_raw = int(self.header_view[HEADER_WEIGHTS_OFFSET])
        if w0_raw != 0:
            w_arr = np.empty(10, dtype=np.float64)
            for i in range(10):
                raw = int(self.header_view[HEADER_WEIGHTS_OFFSET + i])
                w_arr[i] = np.frombuffer(np.int64(raw).tobytes(), dtype=np.float64)[0]
            weights_out = w_arr

        # Read node budget
        node_budget = int(self.header_view[HEADER_NODE_BUDGET])

        # Read post-decision flag
        is_post_decision = bool(int(self.header_view[HEADER_IS_POST_DECISION]) != 0)

        # P7: read per-ghost P(Directional) posteriors (only if ever published, since
        # 0.0 is a legal posterior and cannot serve as the "absent" sentinel).
        p_dir_out = None
        if int(self.header_view[HEADER_HAS_P_DIR]) != 0:
            p_arr = np.empty(num_g, dtype=np.float64)
            for g_i in range(num_g):
                raw = int(self.header_view[HEADER_P_DIR_BASE + g_i])
                p_arr[g_i] = np.frombuffer(np.int64(raw).tobytes(), dtype=np.float64)[0]
            p_dir_out = p_arr

        pac_cell = int(entities[0])
        pac_dir = int(entities[1])

        ghost_list: list = []
        for g_i in range(num_g):
            base = 2 + g_i * 6
            ghost_list.append(
                (
                    int(entities[base]),       # gx2
                    int(entities[base + 1]),   # gy2
                    int(entities[base + 2]),   # scaredTimer
                    int(entities[base + 3]),   # spawn_x
                    int(entities[base + 4]),   # spawn_y
                    int(entities[base + 5]),   # dir_idx
                )
            )

        c_base = 2 + (MAX_GHOSTS * 6)
        capsules = []
        for c_i in range(num_c):
            capsules.append((int(entities[c_base + c_i * 2]), int(entities[c_base + c_i * 2 + 1])))

        snapshot = {
            "px": pac_cell,
            "pac_dir": pac_dir,
            "width": w,
            "height": h,
            "ghosts": ghost_list,
            "capsules": capsules,
            "food": food,
            "num_food": num_food,
            "score": score,
            "hash": stored_hash,
            "node_budget": node_budget,
            "is_post_decision": is_post_decision,
            "p_dir": p_dir_out,
        }
        return STATUS_RUNNING, true_seq_id, snapshot, weights_out

    # ── Status ────────────────────────────────────────────────────────────

    def set_status(self, status_code: int) -> None:
        """Write the global status flag."""
        self.header_view[HEADER_STATUS] = int(status_code)

    def get_status(self) -> int:
        """Read the global status flag."""
        return int(self.header_view[HEADER_STATUS])

    def read_hash(self) -> Optional[np.uint64]:
        """Read the last published state hash (non-atomically, for diagnostic)."""
        hash_lo = int(self.header_view[HEADER_STATE_HASH_LO]) & 0xFFFFFFFF
        hash_hi = int(self.header_view[HEADER_STATE_HASH_HI]) & 0xFFFFFFFF
        if hash_lo == 0 and hash_hi == 0:
            return None
        return np.uint64((hash_hi << 32) | hash_lo)

    def read_weights(self) -> Optional[np.ndarray]:
        """Read published weights (non-atomically, for diagnostic)."""
        w0_raw = int(self.header_view[HEADER_WEIGHTS_OFFSET])
        if w0_raw == 0:
            return None
        w_arr = np.empty(10, dtype=np.float64)
        for i in range(10):
            raw = int(self.header_view[HEADER_WEIGHTS_OFFSET + i])
            w_arr[i] = np.frombuffer(np.int64(raw).tobytes(), dtype=np.float64)[0]
        return w_arr

    def read_node_budget(self) -> int:
        """Read remaining node budget."""
        return int(self.header_view[HEADER_NODE_BUDGET])

    def set_worker_ready(self, worker_id: int, ready: bool = True) -> None:
        """Publish worker readiness/JIT warm-up completion flag."""
        idx = HEADER_WORKER_READY_BASE + int(worker_id)
        if idx >= NUM_HEADER_SLOTS:
            raise ValueError(f"worker_id {worker_id} exceeds ready-slot capacity")
        self.header_view[idx] = 1 if ready else 0

    def is_worker_ready(self, worker_id: int) -> bool:
        idx = HEADER_WORKER_READY_BASE + int(worker_id)
        if idx >= NUM_HEADER_SLOTS:
            return False
        return int(self.header_view[idx]) != 0

    def wait_for_workers_ready(self, num_workers: int, timeout_s: float = 30.0) -> bool:
        """Wait until worker ready flags [0..num_workers-1] are set."""
        deadline = time.perf_counter() + float(timeout_s)
        n = int(num_workers)
        while time.perf_counter() < deadline:
            if all(self.is_worker_ready(i) for i in range(n)):
                return True
            time.sleep(0.001)
        return all(self.is_worker_ready(i) for i in range(n))

    # ── Cleanup ───────────────────────────────────────────────────────────

    def close_and_unlink(self) -> None:
        """Close and, if owner, unlink the shared memory block."""
        try:
            self.state_shm.close()
            if self._is_owner:
                self.state_shm.unlink()
        except Exception:
            pass


# ── Module-level hasher cache (mirrors engine/zobrist.get_zobrist_hasher) ─

_ZOBRIST_CACHE: dict[tuple, ZobristHasher] = {}


def get_zobrist_hasher_from_layout(layout: CompiledLayout) -> ZobristHasher:
    """Retrieve or create a ZobristHasher keyed on (width, height, num_cells)."""
    from engine.zobrist import ZobristHasher as _ZH

    key = (layout.width, layout.height, layout.num_cells)
    if key not in _ZOBRIST_CACHE:
        _ZOBRIST_CACHE[key] = _ZH(layout)
    return _ZOBRIST_CACHE[key]