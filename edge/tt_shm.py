"""Lock-Free Shared-Memory Transposition Table with XOR Checksum (Phase P6, § 6b).

Design (Hyatt-style lock-free, no mutex)
-----------------------------------------
Each entry is 16 bytes packed as two uint64 slots::

    slot[0] = hash_hi ^ (packed_data)     # XOR checksum — verifies torn reads
    slot[1] = packed_data                  # data payload

``packed_data`` (64 bits) encodes::

    Bits 0–15   : value_to_go (int16 fixed-point, 1/128 units ≈ 0.0078 pt resolution)
    Bits 16–23  : depth (uint8, max 255)
    Bits 24–25  : best_action_idx (2 bits, 0–3 → N/S/E/W)
    Bits 26     : flag_exact (1 bit, 0 = alpha-bound, 1 = exact)
    Bits 27–31  : age (5 bits, wraps every 32 search iterations)
    Bits 32–63  : hash_lo (32 bits of the full Zobrist hash)

Read procedure
--------------
1. Read packed = slot[1].
2. Read checksum = slot[0].
3. If (hash_hi ^ packed) == checksum, the entry is consistent (no torn read).
4. Reconstruct full hash from (hash_hi << 32) | hash_lo extracted from packed.

Write procedure (atomic on x86-64 for aligned 64-bit stores)
--------------
1. Compute packed_data = encode(...) — this includes hash_lo.
2. Compute checksum = hash_hi ^ packed_data.
3. Store slot[0] = checksum (order doesn't matter because XOR makes torn reads
   detectable, not silent corruption: a stale slot[0] + new slot[1] will mismatch).
4. Store slot[1] = packed_data.

Replacement policy: "deepest wins" — if incoming depth > stored depth, replace;
else if equal depth, keep existing (age tiebreaker not used because age wraps).

Value-to-go semantics
---------------------
The TT stores **value-to-go** (Phi-based, path-independent), NOT total evaluation.
``value_to_go = E(s; w) - cumulative_score`` so that the same state reached via
different paths (different cumulative scores) yields a reusable entry.

References
----------
- IMPROVEMENT_PLAN § 6b, § Point 3.3 and 3.4
- AGENTS.md § 3.5 (hash-based, age-gated, value-to-go only)
- R. Hyatt, "Lockless transposition tables" (1996)
"""

from __future__ import annotations

import sys
from multiprocessing import shared_memory
from typing import Optional, Tuple

import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────

TT_ENTRY_BYTES = 16  # 2 × uint64
TT_INDEX_BITS = 18   # 2^18 = 262 144 entries = 4 MB
TT_NUM_ENTRIES = 1 << TT_INDEX_BITS
TT_TOTAL_BYTES = TT_NUM_ENTRIES * TT_ENTRY_BYTES  # 4 194 304 bytes

# Fixed-point scaling: 1/128 ≈ 0.0078 pt resolution, range = [-256, +255.992]
VALUE_SCALE = 128.0
VALUE_MAX = 32767
VALUE_MIN = -32768

PACK_SHIFT_DEPTH = 16
PACK_SHIFT_ACTION = 24
PACK_SHIFT_EXACT = 26
PACK_SHIFT_AGE = 27
PACK_SHIFT_HASH_LO = 32

PACK_MASK_DEPTH = 0xFF       # 8 bits
PACK_MASK_ACTION = 0x3       # 2 bits
PACK_MASK_EXACT = 0x1        # 1 bit
PACK_MASK_AGE = 0x1F         # 5 bits
PACK_MASK_HASH_LO = 0xFFFFFFFF  # 32 bits

# Default age for new entries
DEFAULT_AGE = 0


def _pack(value_to_go: float, depth: int, best_action: int,
          flag_exact: bool, age: int, hash_lo: int) -> int:
    """Pack fields into a single uint64.

    Parameters
    ----------
    value_to_go : float
        Path-independent leaf evaluation (Phi). Clipped to [-256, +255.992].
    depth : int
        Search depth completed (0–255).
    best_action : int
        Best action index (0=North, 1=South, 2=East, 3=West).
    flag_exact : bool
        True = exact value, False = alpha-bound.
    age : int
        Search iteration age (mod 32).
    hash_lo : int
        Lower 32 bits of the Zobrist hash.

    Returns
    -------
    int
        Packed uint64 as a Python int (for NumPy int64 storage).
    """
    # Clamp & quantise value_to_go
    vi = int(round(value_to_go * VALUE_SCALE))
    vi = max(VALUE_MIN, min(VALUE_MAX, vi))
    vi_unsigned = vi & 0xFFFF  # 16 bits, two's complement

    depth_bits = min(255, max(0, int(depth))) & PACK_MASK_DEPTH
    action_bits = (int(best_action) & PACK_MASK_ACTION) << PACK_SHIFT_ACTION
    exact_bit = (1 if flag_exact else 0) << PACK_SHIFT_EXACT
    age_bits = (int(age) & PACK_MASK_AGE) << PACK_SHIFT_AGE
    hash_lo_bits = (int(hash_lo) & PACK_MASK_HASH_LO) << PACK_SHIFT_HASH_LO

    packed = (
        vi_unsigned
        | (depth_bits << PACK_SHIFT_DEPTH)
        | action_bits
        | exact_bit
        | age_bits
        | hash_lo_bits
    )
    return packed


def _unpack(packed: int) -> dict:
    """Unpack a uint64 payload into its constituent fields.

    Returns
    -------
    dict with keys: value_to_go, depth, best_action, flag_exact, age, hash_lo.
    """
    # Clamp to unsigned 64-bit
    packed = int(packed) & 0xFFFFFFFFFFFFFFFF

    vi_unsigned = packed & 0xFFFF
    # Sign-extend 16-bit two's complement
    if vi_unsigned >= 0x8000:
        vi = vi_unsigned - 0x10000
    else:
        vi = vi_unsigned
    value_to_go = float(vi) / VALUE_SCALE

    depth = (packed >> PACK_SHIFT_DEPTH) & PACK_MASK_DEPTH
    best_action = (packed >> PACK_SHIFT_ACTION) & PACK_MASK_ACTION
    flag_exact = bool((packed >> PACK_SHIFT_EXACT) & PACK_MASK_EXACT)
    age = (packed >> PACK_SHIFT_AGE) & PACK_MASK_AGE
    hash_lo = (packed >> PACK_SHIFT_HASH_LO) & PACK_MASK_HASH_LO

    return {
        "value_to_go": value_to_go,
        "depth": depth,
        "best_action": best_action,
        "flag_exact": flag_exact,
        "age": age,
        "hash_lo": hash_lo,
    }


def _index(hash64: int) -> int:
    """Extract table index from the lower ``TT_INDEX_BITS`` of the hash."""
    return (hash64 & (TT_NUM_ENTRIES - 1))


def _hash_hi(hash64: int) -> int:
    """Return the upper 32 bits of the hash for XOR checksum."""
    return (hash64 >> 32) & 0xFFFFFFFF


def _hash_lo(hash64: int) -> int:
    """Return the lower 32 bits of the hash."""
    return hash64 & 0xFFFFFFFF


class TranspositionTableSHM:
    """Lock-free shared-memory transposition table (4 MB, 2^18 entries).

    Parameters
    ----------
    create : bool
        ``True`` (owner) creates shared memory; ``False`` attaches to existing.
    shm_name : str or None
        Name for attachment when ``create=False``.
    """

    __slots__ = ("_is_owner", "_shm", "_data", "num_entries",)

    def __init__(self, create: bool = True, shm_name: Optional[str] = None):
        self._is_owner = bool(create)
        self.num_entries = TT_NUM_ENTRIES

        if create:
            self._shm = shared_memory.SharedMemory(create=True, size=TT_TOTAL_BYTES)
        else:
            if shm_name is None:
                raise ValueError("shm_name required when create=False")
            self._shm = shared_memory.SharedMemory(name=shm_name, create=False)

        # View as uint64 pairs: shape (TT_NUM_ENTRIES, 2); slot[0]=checksum, slot[1]=packed
        self._data = np.ndarray(
            (TT_NUM_ENTRIES, 2),
            dtype=np.uint64,
            buffer=self._shm.buf,
            offset=0,
        )

        # Zero-initialise when owner (all entries empty/invalid)
        if create:
            self.clear()

    def clear(self) -> None:
        """Reset every entry to zero (empty)."""
        self._data[:] = 0

    # ── Probe ─────────────────────────────────────────────────────────────

    def probe(self, zobrist_hash: np.uint64) -> Optional[dict]:
        """Look up a state in the transposition table.

        Parameters
        ----------
        zobrist_hash : np.uint64
            Full 64-bit Zobrist hash of the state.

        Returns
        -------
        dict or None
            Unpacked entry if found and consistent, else None.
        """
        hash64 = int(zobrist_hash) & 0xFFFFFFFFFFFFFFFF
        idx = _index(hash64)

        # Read both slots
        checksum = int(self._data[idx, 0])
        packed = int(self._data[idx, 1])

        # Empty entry (both zero) → miss
        if packed == 0 and checksum == 0:
            return None
        if packed == 0:
            return None

        # Verify XOR consistency: (hash_hi ^ packed) == checksum
        hh = _hash_hi(hash64)
        if (hh ^ packed) != checksum:
            return None  # Torn read or collision, treat as miss

        # Verify full hash: hash_lo matches
        unpacked = _unpack(packed)
        if unpacked["hash_lo"] != _hash_lo(hash64):
            return None  # Hash collision (different state mapped to same slot)

        return unpacked

    # ── Store ──────────────────────────────────────────────────────────────

    def store(
        self,
        zobrist_hash: np.uint64,
        value_to_go: float,
        depth: int,
        best_action: int,
        flag_exact: bool = True,
        age: int = DEFAULT_AGE,
    ) -> None:
        """Write an entry into the transposition table.

        Follows "deepest wins" replacement: if the existing entry has greater or
        equal depth this write is skipped (production would replace on equal depth
        when the new result is exact and old was bound; we accept the simpler rule
        for correctness-first).

        Parameters
        ----------
        zobrist_hash : np.uint64
            Full 64-bit Zobrist hash.
        value_to_go : float
            Path-independent value (Phi) from search.
        depth : int
            Completed search depth.
        best_action : int
            Best action index.
        flag_exact : bool
            Whether the value is exact (True) or a bound (False).
        age : int
            Search age counter (mod 32).
        """
        hash64 = int(zobrist_hash) & 0xFFFFFFFFFFFFFFFF
        idx = _index(hash64)
        hh = _hash_hi(hash64)
        hl = _hash_lo(hash64)

        # Read existing entry to decide replacement
        existing_checksum = int(self._data[idx, 0])
        existing_packed = int(self._data[idx, 1])

        if existing_packed != 0 and existing_checksum != 0:
            # Verify existing entry is consistent before comparison
            if (hh ^ existing_packed) == existing_checksum:
                old = _unpack(existing_packed)
                if old["hash_lo"] == hl:
                    if int(old["depth"]) > depth:
                        # Existing entry is strictly deeper — skip
                        return
                    if depth == old["depth"] and not (flag_exact and not old["flag_exact"]):
                        # Equal depth, but only replace if new is exact and old was bound
                        return

        # Pack and write
        packed = _pack(value_to_go, depth, best_action, flag_exact, age, hl)
        checksum = hh ^ packed

        # Write slot[1] first, then slot[0] — the XOR verification catches torn reads
        self._data[idx, 1] = np.uint64(packed)
        self._data[idx, 0] = np.uint64(checksum)

    # ── Statistics ────────────────────────────────────────────────────────

    def stats(self) -> dict:
        """Return diagnostic statistics about table occupancy."""
        total = self.num_entries
        nz = int(np.sum(self._data[:, 1] != 0))
        # Estimate age histogram
        age_hist = {}
        for packed_val in self._data[:, 1]:
            if int(packed_val) != 0:
                unpacked = _unpack(int(packed_val))
                a = unpacked["age"]
                age_hist[a] = age_hist.get(a, 0) + 1
        return {
            "total_entries": total,
            "occupied": nz,
            "occupancy_pct": 100.0 * nz / max(1, total),
            "age_histogram": age_hist,
        }

    # ── Context manager ───────────────────────────────────────────────────

    def close_and_unlink(self) -> None:
        """Close and, if owner, unlink shared memory."""
        try:
            self._shm.close()
            if self._is_owner:
                self._shm.unlink()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_and_unlink()


# ── Helper: compute value-to-go from cumulative score + Phi ───────────────

def make_value_to_go(total_eval: float, cumulative_score: int) -> float:
    """Strip cumulative score to get path-independent value-to-go.

    ``E(s; w) = cumulative_score + Phi(s; w)``, so
    ``value_to_go = Phi(s; w) = E(s; w) - cumulative_score``.

    Parameters
    ----------
    total_eval : float
        Full evaluation from ``evaluate_state_njit`` or ``UnifiedEvaluator.evaluate_flat``.
    cumulative_score : int
        Score accumulated so far at this state.

    Returns
    -------
    float
        Path-independent value-to-go for TT storage.
    """
    return total_eval - float(cumulative_score)


def reconstruct_total_eval(value_to_go: float, cumulative_score: int) -> float:
    """Reconstruct full evaluation: E(s; w) = value_to_go + cumulative_score.

    Parameters
    ----------
    value_to_go : float
        Path-independent value retrieved from TT.
    cumulative_score : int
        Current score at the state being probed.

    Returns
    -------
    float
        Full evaluation ``E(s; w)`` consistent with the search that wrote the entry.
    """
    return value_to_go + float(cumulative_score)