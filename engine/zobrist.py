"""Deterministic 64-Bit Zobrist Hashing for Full States and Post-Decision States (Phase P1 & P6)."""

import numpy as np
from engine.layout_compiler import CompiledLayout, get_compiled_layout

_ZOBRIST_CACHE: dict[tuple, "ZobristHasher"] = {}


class ZobristHasher:
    """Computes 64-bit Zobrist hashes for FlatState and Post-Decision states."""

    __slots__ = (
        "num_cells",
        "width2",
        "height2",
        "pac_table",
        "food_table",
        "cap_table",
        "ghost_pos_table",
        "ghost_dir_table",
        "ghost_timer_table",
        "action_salt",
    )

    def __init__(self, layout: CompiledLayout, max_ghosts: int = 8, max_capsules: int = 16, seed: int = 20260511):
        rng = np.random.default_rng(seed)
        self.num_cells = layout.num_cells
        self.width2 = layout.width * 2 + 2
        self.height2 = layout.height * 2 + 2

        self.pac_table = rng.integers(1, np.iinfo(np.uint64).max, size=(self.num_cells,), dtype=np.uint64)
        self.food_table = rng.integers(1, np.iinfo(np.uint64).max, size=(self.num_cells,), dtype=np.uint64)
        self.cap_table = rng.integers(1, np.iinfo(np.uint64).max, size=(max_capsules,), dtype=np.uint64)
        self.ghost_pos_table = rng.integers(
            1, np.iinfo(np.uint64).max, size=(max_ghosts, self.width2, self.height2), dtype=np.uint64
        )
        self.ghost_dir_table = rng.integers(
            1, np.iinfo(np.uint64).max, size=(max_ghosts, 6), dtype=np.uint64
        )
        self.ghost_timer_table = rng.integers(
            1, np.iinfo(np.uint64).max, size=(max_ghosts, 64), dtype=np.uint64
        )
        self.action_salt = rng.integers(1, np.iinfo(np.uint64).max, size=(6,), dtype=np.uint64)

    def hash_flat_state(self, flat_state) -> np.uint64:
        h = np.uint64(0)
        h ^= self.pac_table[int(flat_state.pac_cell)]

        # Hash active food bits
        food_indices = np.nonzero(flat_state.food)[0]
        for f_idx in food_indices:
            h ^= self.food_table[int(f_idx)]

        # Hash active capsules
        for c_i in range(flat_state.num_capsules_total):
            if flat_state.capsules_active[c_i]:
                h ^= self.cap_table[c_i]

        # Hash ghosts (doubled coords, direction, scaredTimer)
        for g_i in range(flat_state.num_ghosts):
            gx2 = int(flat_state.ghost_x2[g_i])
            gy2 = int(flat_state.ghost_y2[g_i])
            gdir = int(flat_state.ghost_dir[g_i])
            gtimer = min(63, int(flat_state.ghost_scared[g_i]))
            h ^= self.ghost_pos_table[g_i, gx2, gy2]
            h ^= self.ghost_dir_table[g_i, gdir]
            h ^= self.ghost_timer_table[g_i, gtimer]

        return h

    def hash_post_decision(self, state_hash: np.uint64, action_idx: int) -> np.uint64:
        """Hashes (s_t, a) post-decision state before ghost chance transitions."""
        return np.uint64(state_hash) ^ self.action_salt[int(action_idx)]


def get_zobrist_hasher(state) -> ZobristHasher:
    layout = get_compiled_layout(state)
    key = (layout.width, layout.height, layout.num_cells)
    if key not in _ZOBRIST_CACHE:
        _ZOBRIST_CACHE[key] = ZobristHasher(layout)
    return _ZOBRIST_CACHE[key]