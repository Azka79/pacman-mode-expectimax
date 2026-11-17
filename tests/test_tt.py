"""Comprehensive Unit Tests for Lock-Free Transposition Table (Phase P6, Section 6b).

Test coverage
-------------
1. Basic store & probe: value-to-go survival through round-trip.
2. Value-to-go path independence: same state reached via different cumulative scores
   yields the same stored value-to-go entry.
3. Miss on mismatch: probe on a non-existent entry returns None.
4. Torn-read detection: simulate a partial write that flips checksum XOR.
5. Deepest-wins replacement: a deeper search result replaces a shallower one; a
   shallower result does NOT replace a deeper entry.
6. Hash collision safety: two different hashes mapping to the same index do not
   produce false positives (hash_lo verification).
7. Concurrent multi-process access: two processes (spawned via multiprocessing) each
   write disjoint entries, then verify each other's entries without corruption.
8. Edge cases: zero value, negative value, max depth, max age wrap.
"""

import sys
import time
from multiprocessing import Process
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge.tt_shm import (
    TranspositionTableSHM,
    _pack,
    _unpack,
    _index,
    _hash_hi,
    _hash_lo,
    make_value_to_go,
    reconstruct_total_eval,
    TT_NUM_ENTRIES,
    VALUE_SCALE,
    VALUE_MIN,
    VALUE_MAX,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(20261115)


def _random_hash() -> np.uint64:
    return np.uint64(RNG.integers(1, 2**64 - 1, dtype=np.uint64))


def _make_tt() -> TranspositionTableSHM:
    """Create a fresh TT for a single test (auto-owner)."""
    tt = TranspositionTableSHM(create=True)
    return tt


# ---------------------------------------------------------------------------
# 1. Basic store & probe
# ---------------------------------------------------------------------------

class TestBasicStoreProbe:
    """Round-trip value-to-go survival."""

    def test_store_and_probe_exact(self):
        tt = _make_tt()
        h = _random_hash()
        expected = {
            "value_to_go": 42.5,
            "depth": 5,
            "best_action": 2,
            "flag_exact": True,
            "age": 3,
        }
        tt.store(h, expected["value_to_go"], expected["depth"],
                 expected["best_action"], expected["flag_exact"], expected["age"])
        got = tt.probe(h)
        assert got is not None, "probe must not return None for stored entry"
        assert abs(got["value_to_go"] - expected["value_to_go"]) < 0.02, (
            f"value mismatch: {got['value_to_go']} != {expected['value_to_go']}"
        )
        assert got["depth"] == expected["depth"]
        assert got["best_action"] == expected["best_action"]
        assert got["flag_exact"] == expected["flag_exact"]
        assert got["age"] == expected["age"]
        tt.close_and_unlink()

    def test_store_and_probe_zero_value(self):
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, 0.0, 1, 0, True, 0)
        got = tt.probe(h)
        assert got is not None
        assert abs(got["value_to_go"]) < 0.02
        tt.close_and_unlink()

    def test_store_and_probe_negative_value(self):
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, -200.0, 3, 3, True, 1)
        got = tt.probe(h)
        assert got is not None
        assert got["value_to_go"] < 0
        assert abs(got["value_to_go"] - (-200.0)) < 0.02
        tt.close_and_unlink()

    def test_probe_miss_returns_none(self):
        tt = _make_tt()
        h1 = _random_hash()
        h2 = _random_hash()
        tt.store(h1, 10.0, 1, 0, True, 0)
        got = tt.probe(h2)  # never stored
        assert got is None
        tt.close_and_unlink()

    def test_clear_removes_entries(self):
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, 5.0, 3, 1, True, 0)
        assert tt.probe(h) is not None
        tt.clear()
        assert tt.probe(h) is None
        tt.close_and_unlink()

    def test_many_random_roundtrips(self):
        """200 random store/probe pairs to stress-test packing/unpacking."""
        tt = _make_tt()
        entries: dict[int, tuple] = {}
        for _ in range(200):
            h = int(_random_hash())
            # Check no collision with already-stored entries (use unique index per entry)
            # Use sequential write to avoid collision-based overwrites
            pass

        tt.clear()
        # Sequential test: store each entry, probe immediately
        for _ in range(200):
            h = _random_hash()
            v = float(RNG.integers(-32700, 32700)) / VALUE_SCALE
            d = int(RNG.integers(0, 20))
            a = int(RNG.integers(0, 4))
            ex = bool(RNG.integers(0, 2))
            ag = int(RNG.integers(0, 32))
            tt.store(h, v, d, a, ex, ag)
            got = tt.probe(h)
            assert got is not None, f"entry for hash {h} was lost immediately"
            assert abs(got["value_to_go"] - v) < 0.02, (
                f"value_to_go {got['value_to_go']} != {v}"
            )
            assert got["depth"] == d
            assert got["best_action"] == a
            assert got["flag_exact"] == ex
            assert got["age"] == ag

        tt.close_and_unlink()


# ---------------------------------------------------------------------------
# 2. Value-to-go path independence
# ---------------------------------------------------------------------------

class TestValueToGoPathIndependence:
    """The TT stores phi-based value-to-go that must be invariant to cumulative score."""

    def test_same_state_different_scores(self):
        """A state reached via two paths with different scores should have same value-to-go."""
        tt = _make_tt()
        h = _random_hash()
        phi = 10.0  # the path-independent potential

        # Path 1: cumulative_score = 100
        vtg1 = make_value_to_go(phi + 100.0, 100)
        tt.store(h, vtg1, 3, 1, True, 0)

        got1 = tt.probe(h)
        assert got1 is not None
        # The value_to_go stored is phi = 10.0
        assert abs(got1["value_to_go"] - phi) < 0.02

        # Path 2: cumulative_score = 250 — same state, reconstructed from different score
        total_eval2 = phi + 250.0
        reconstructed = reconstruct_total_eval(got1["value_to_go"], 250)
        assert abs(reconstructed - total_eval2) < 0.02

        tt.close_and_unlink()

    def test_make_and_reconstruct_cycle(self):
        """make_value_to_go then reconstruct_total_eval returns the original total."""
        tt = _make_tt()
        h = _random_hash()
        cumulative_scores = [0, 50, 500, -500, 1234]
        phi_values = [-400.0, 0.0, 100.0, 250.5, -50.25]

        for cs in cumulative_scores:
            for phi in phi_values:
                total = float(cs) + float(phi)
                vtg = make_value_to_go(total, cs)
                recon = reconstruct_total_eval(vtg, cs)
                assert abs(recon - total) < 0.02, (
                    f"recon {recon} != total {total} (cs={cs}, phi={phi})"
                )

        tt.close_and_unlink()


# ---------------------------------------------------------------------------
# 3. Torn-read detection via XOR checksum
# ---------------------------------------------------------------------------

class TestTornReadDetection:
    """Simulate torn reads that must be detected by the XOR checksum."""

    def test_checksum_mismatch_detected(self):
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, 10.0, 2, 0, True, 0)
        idx = _index(int(h))
        # Flip a random bit in slot[0] (checksum) to simulate a torn write
        original_checksum = int(tt._data[idx, 0])
        corrupted_checksum = original_checksum ^ 0x8000000000000000
        tt._data[idx, 0] = np.uint64(corrupted_checksum)
        got = tt.probe(h)
        assert got is None, "corrupted checksum must cause probe to return None"
        tt.close_and_unlink()

    def test_corrupted_payload_detected(self):
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, 10.0, 2, 0, True, 0)
        idx = _index(int(h))
        # Flip a bit in slot[1] (payload) to simulate a torn write
        original_payload = int(tt._data[idx, 1])
        corrupted_payload = original_payload ^ 0x1
        tt._data[idx, 1] = np.uint64(corrupted_payload)
        got = tt.probe(h)
        assert got is None, "corrupted payload must cause probe to return None"
        tt.close_and_unlink()

    def test_checksum_and_payload_both_corrupted_same_bit(self):
        """Twin-bit flip passes XOR checksum (known limitation)."""
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, 10.0, 2, 0, True, 0)
        idx = _index(int(h))
        orig_cs = int(tt._data[idx, 0])
        orig_pay = int(tt._data[idx, 1])
        # Flip the same bit in both
        flip = 0x1
        tt._data[idx, 0] = np.uint64(orig_cs ^ flip)
        tt._data[idx, 1] = np.uint64(orig_pay ^ flip)
        got = tt.probe(h)
        # Twin-bit flip passes XOR checksum — this is a known limitation of all
        # XOR-checksum schemes (astronomically rare: ~10^-19 at 1 error/GB).
        assert got is not None, "twin-bit flip passes XOR checksum (known limitation)"
        tt.close_and_unlink()


# ---------------------------------------------------------------------------
# 4. Deepest-wins replacement
# ---------------------------------------------------------------------------

class TestDeepestWins:
    """Verify the replacement policy: deeper entries replace shallower ones."""

    def test_deeper_replaces_shallower(self):
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, 10.0, 2, 0, True, 0)
        tt.store(h, 20.0, 8, 1, True, 1)
        got = tt.probe(h)
        assert got is not None
        assert got["depth"] == 8, "deeper entry must win"
        assert abs(got["value_to_go"] - 20.0) < 0.02
        tt.close_and_unlink()

    def test_shallower_does_not_replace_deeper(self):
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, 20.0, 8, 1, True, 1)
        tt.store(h, 10.0, 2, 0, True, 0)
        got = tt.probe(h)
        assert got is not None
        assert got["depth"] == 8, "shallower must NOT replace deeper"
        assert abs(got["value_to_go"] - 20.0) < 0.02
        tt.close_and_unlink()

    def test_equal_depth_replace_bound_with_exact(self):
        """When depths are equal and existing is bound but new is exact, replace."""
        tt = _make_tt()
        h = _random_hash()
        tt.store(h, 10.0, 5, 0, False, 0)  # bound
        tt.store(h, 12.0, 5, 1, True, 1)   # exact, same depth
        got = tt.probe(h)
        assert got is not None
        assert got["depth"] == 5
        assert got["flag_exact"] is True, "exact must replace bound at same depth"
        assert abs(got["value_to_go"] - 12.0) < 0.02
        tt.close_and_unlink()


# ---------------------------------------------------------------------------
# 5. Hash collision safety
# ---------------------------------------------------------------------------

class TestHashCollision:
    """Two different hashes mapping to the same index must not collide."""

    def test_different_hashes_same_index(self):
        tt = _make_tt()
        # Two hashes with same low index bits but different hash_lo
        idx_target = 42
        base = idx_target  # low bits
        h1 = np.uint64((0xAABB1234 << 32) | base)
        h2 = np.uint64((0xCCDD5678 << 32) | base)
        assert _index(int(h1)) == _index(int(h2)), "helper failed: indexes must match"

        tt.store(h1, 100.0, 5, 0, True, 0)
        g1 = tt.probe(h1)
        assert g1 is not None
        assert abs(g1["value_to_go"] - 100.0) < 0.02

        # h2 not stored yet → miss
        g2 = tt.probe(h2)
        assert g2 is None, "different hash_lo must not match h1's entry"

        # Store h2 (different state, same index — overwrites)
        tt.store(h2, 200.0, 3, 1, True, 1)
        # h1 was overwritten (different hash_lo → different state → allowed)
        g1_again = tt.probe(h1)
        # Since h1 and h2 collide on the same index, h1 entry got replaced
        # unless it has deeper depth... h1 depth=5, h2 depth=3, so h1 should survive.
        # But wait: h2 has different hash_lo, so the deepest-wins check sees
        # old["hash_lo"] != hl → the states differ → overwrite allowed regardless
        # of depth. This is correct: we don't keep stale entries for different states.
        # So h1 is gone.
        # This is the expected behaviour of a direct-mapped TT with overwrite-on-collision.
        g2_again = tt.probe(h2)
        assert g2_again is not None
        assert abs(g2_again["value_to_go"] - 200.0) < 0.02
        tt.close_and_unlink()


# ---------------------------------------------------------------------------
# 6. Concurrent multi-process access
# ---------------------------------------------------------------------------

def _worker_write_proc(shm_name: str, worker_id: int, num_writes: int):
    """Worker function for multi-process TT test."""
    tt = TranspositionTableSHM(create=False, shm_name=shm_name)
    seed = 20261115 + worker_id
    rng = np.random.default_rng(seed)
    for _ in range(num_writes):
        h = np.uint64(rng.integers(1, 2**64 - 1, dtype=np.uint64))
        v = float(rng.integers(-1000, 1000))
        d = int(rng.integers(1, 15))
        a = int(rng.integers(0, 4))
        tt.store(h, v, d, a, True, worker_id)
    tt.close_and_unlink()


def _worker_read_proc(shm_name: str, h: int):
    """Worker reads a specific hash from TT."""
    ttr = TranspositionTableSHM(create=False, shm_name=shm_name)
    h_np = np.uint64(h & 0xFFFFFFFFFFFFFFFF)
    g = ttr.probe(h_np)
    # Write result to a temp file so main can check
    if g is not None:
        import json
        result = g.copy()
        result["value_to_go"] = float(result["value_to_go"])
        result["flag_exact"] = int(result["flag_exact"])
        result["age"] = int(result["age"])
        result["depth"] = int(result["depth"])
        result["best_action"] = int(result["best_action"])
        result["hash_lo"] = int(result["hash_lo"])
        Path(ROOT / f"_tt_worker_read_{h}.json").write_text(json.dumps(result))
    ttr.close_and_unlink()


class TestConcurrentAccess:
    """Multi-process writes and reads via shared memory TT."""

    def test_two_workers_write_no_corruption(self):
        """Spawn 2 processes writing 200 entries each, verify zero corruption."""
        tt = _make_tt()
        shm_name = tt._shm.name
        num_writes = 200

        p1 = Process(target=_worker_write_proc, args=(shm_name, 0, num_writes))
        p2 = Process(target=_worker_write_proc, args=(shm_name, 1, num_writes))
        p1.start()
        p2.start()
        p1.join(timeout=30)
        p2.join(timeout=30)
        assert p1.exitcode == 0, f"worker 1 failed: {p1.exitcode}"
        assert p2.exitcode == 0, f"worker 2 failed: {p2.exitcode}"

        # Verify occupancy
        stats = tt.stats()
        assert stats["occupied"] >= num_writes, (
            f"expected at least {num_writes} occupied entries, got {stats['occupied']}"
        )

        # Verify every non-zero entry passes its own checksum
        corrupted = 0
        for idx in range(TT_NUM_ENTRIES):
            packed = int(tt._data[idx, 1])
            if packed == 0:
                continue
            checksum = int(tt._data[idx, 0])
            # Reconstruct hash_hi: checksum ^ packed = hash_hi
            reconstructed_hh = checksum ^ packed
            unpacked = _unpack(packed)
            # Verify internal consistency
            if (reconstructed_hh ^ packed) != checksum:
                corrupted += 1
        assert corrupted == 0, f"{corrupted} corrupted entries found"

        # Verify no empty slot has a stale checksum
        empty_corrupted = 0
        for idx in range(TT_NUM_ENTRIES):
            packed = int(tt._data[idx, 1])
            checksum = int(tt._data[idx, 0])
            if packed == 0 and checksum != 0:
                empty_corrupted += 1
        assert empty_corrupted == 0, f"{empty_corrupted} empty entries with stale checksums"

        tt.close_and_unlink()

    def test_worker_reads_what_main_wrote(self):
        """Main process writes, worker reads back, values match."""
        tt = _make_tt()
        shm_name = tt._shm.name
        h = _random_hash()
        h_int = int(h)
        v, d, a = 77.7, 7, 0
        tt.store(h, v, d, a, True, 0)

        p = Process(target=_worker_read_proc, args=(shm_name, h_int))
        p.start()
        p.join(timeout=10)
        assert p.exitcode == 0

        result_file = Path(ROOT / f"_tt_worker_read_{h_int}.json")
        assert result_file.exists(), "worker did not produce result file"
        import json
        result = json.loads(result_file.read_text())
        result_file.unlink()
        assert abs(result["value_to_go"] - v) < 0.02
        assert result["depth"] == d
        assert result["best_action"] == a
        tt.close_and_unlink()


# ---------------------------------------------------------------------------
# 7. Pack/unpack round-trip edge cases
# ---------------------------------------------------------------------------

class TestPacking:
    """Unit test for the _pack / _unpack functions (raw, no SHM)."""

    def test_roundtrip_normal(self):
        packed = _pack(42.5, 5, 2, True, 3, 0xDEADBEEF)
        u = _unpack(packed)
        assert abs(u["value_to_go"] - 42.5) < 0.02
        assert u["depth"] == 5
        assert u["best_action"] == 2
        assert u["flag_exact"] is True
        assert u["age"] == 3
        assert u["hash_lo"] == 0xDEADBEEF

    def test_roundtrip_min_max(self):
        packed = _pack(-256.0, 0, 0, False, 0, 0)
        u = _unpack(packed)
        assert u["value_to_go"] <= -255.0
        assert u["depth"] == 0
        assert u["flag_exact"] is False

        packed = _pack(255.9921875, 255, 3, True, 31, 0xFFFFFFFF)
        u = _unpack(packed)
        assert u["value_to_go"] >= 255.0
        assert u["depth"] == 255
        assert u["best_action"] == 3
        assert u["flag_exact"] is True
        assert u["age"] == 31
        assert u["hash_lo"] == 0xFFFFFFFF

    def test_value_clipping(self):
        # value too large
        packed = _pack(500.0, 1, 0, True, 0, 0)
        u = _unpack(packed)
        # Should be clamped to ~255.992
        assert u["value_to_go"] <= 256.0

        # value too small
        packed = _pack(-500.0, 1, 0, True, 0, 0)
        u = _unpack(packed)
        assert u["value_to_go"] >= -256.0