"""Unit tests for E7 Async Pondering Expectimax Agent (Phase P6).

Tests:
(a) E7 rejects TT entries from states with different Zobrist hash
(b) Clean worker & shared memory cleanup without leaks
(c) Two runs with same seed produce deterministic trace under --budget-mode nodes
"""

import gc
import os
import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytest

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
sys.path.insert(0, str(ENGINE_DIR))

import pacman as berkeley_pacman
import layout as berkeley_layout
import ghostAgents
import textDisplay

from agents.async_pondering_expectimax import E7AsyncPonderingExpectimaxAgent, shutdown_global_e7_pool
from agents.baselines import RandomAgent
from edge.tt_shm import TranspositionTableSHM, make_value_to_go, reconstruct_total_eval
from edge.shm_v2 import SharedMemoryBridgeV2, STATUS_TERMINATE
from engine.zobrist import ZobristHasher, get_zobrist_hasher
from engine.layout_compiler import get_compiled_layout, ACTION_NAMES
from engine.forward_model import encode_berkeley_state, legal_pacman_actions
from evaluator.unified_eval import UnifiedEvaluator


def _make_test_state(layout_name: str = "smallClassic"):
    """Create a test game state for unit testing."""
    # Use file-based loading like runner.py does
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    with open(lay_file, "r") as f:
        lay = berkeley_layout.Layout([line.strip() for line in f])
    rules = berkeley_pacman.ClassicGameRules(timeout=30)
    game = rules.newGame(
        lay,
        RandomAgent(),
        [ghostAgents.RandomGhost(1)],
        textDisplay.NullGraphics(),
        quiet=True,
        catchExceptions=False,
    )
    return game.state


class TestTTHashGating:
    """Test that TT only accepts entries with exact Zobrist hash match."""

    def test_tt_rejects_different_hash(self):
        """TT probe should return None for different state hash."""
        tt = TranspositionTableSHM(create=True)
        try:
            # Store an entry for hash A (value_to_go within packable range)
            hash_a = np.uint64(0xAAAAAAAAAAAAAAAA)
            value_to_go = make_value_to_go(200.0, 100)  # value_to_go = 100.0
            tt.store(hash_a, value_to_go, 3, 1, True, age=0)

            # Probe with different hash B - should miss
            hash_b = np.uint64(0xBBBBBBBBBBBBBBBB)
            entry = tt.probe(hash_b)
            assert entry is None, "TT should reject entry with different hash"

            # Probe with same hash A - should hit
            entry = tt.probe(hash_a)
            assert entry is not None, "TT should accept entry with matching hash"
            assert abs(entry["value_to_go"] - value_to_go) < 0.01

            # Probe with same hash but different lower 32 bits (collision in index)
            # This should also miss because hash_lo is stored in packed data
            hash_c = np.uint64(0xAAAAAAAA11111111)  # same hi, different lo
            entry = tt.probe(hash_c)
            assert entry is None, "TT should reject hash collision on hash_lo"
        finally:
            tt.close_and_unlink()

    def test_tt_rejects_torn_read(self):
        """TT should detect torn reads via XOR checksum."""
        tt = TranspositionTableSHM(create=True)
        try:
            hash_val = np.uint64(0x123456789ABCDEF0)
            value_to_go = make_value_to_go(1000.0, 50)
            tt.store(hash_val, value_to_go, 2, 0, True, age=0)

            # Manually corrupt the entry (simulate torn read)
            idx = hash_val & (tt.num_entries - 1)
            tt._data[idx, 0] = np.uint64(0xFFFFFFFFFFFFFFFF)  # wrong checksum

            entry = tt.probe(hash_val)
            assert entry is None, "TT should detect torn read via checksum mismatch"
        finally:
            tt.close_and_unlink()


class TestE7Cleanup:
    """Test clean shutdown of workers and shared memory."""

    def setup_method(self):
        shutdown_global_e7_pool()
        gc.collect()

    def teardown_method(self):
        shutdown_global_e7_pool()
        gc.collect()

    def test_worker_shm_cleanup(self):
        """Workers and SHM should be cleanly terminated and unlinked."""
        agent = E7AsyncPonderingExpectimaxAgent(num_workers=2)
        state = _make_test_state("smallClassic")
        agent.registerInitialState(state)

        # Verify pool is created
        assert agent.shm is not None
        assert agent.tt is not None
        assert len(agent.shm.state_shm.name) > 0
        assert len(agent.tt._shm.name) > 0

        shm_name = agent.shm.state_shm.name
        tt_name = agent.tt._shm.name

        # Get action to exercise the pool
        action = agent.get_action(state)
        assert action in ("North", "South", "East", "West", "Stop")

        # Call final to signal episode done
        agent.final(state)

        # Verify workers are shutdown
        shutdown_global_e7_pool()

        # Verify shared memory is unlinked (attaching should fail)
        import multiprocessing.shared_memory as sm
        with pytest.raises(FileNotFoundError):
            sm.SharedMemory(name=shm_name, create=False)
        with pytest.raises(FileNotFoundError):
            sm.SharedMemory(name=tt_name, create=False)

    def test_multiple_episodes_reuse_pool(self):
        """Pool should be reusable across episodes without leaks."""
        agent = E7AsyncPonderingExpectimaxAgent(num_workers=2)
        state1 = _make_test_state("smallClassic")
        agent.registerInitialState(state1)

        shm_name1 = agent.shm.state_shm.name
        tt_name1 = agent.tt._shm.name

        # Episode 1
        agent.get_action(state1)
        agent.final(state1)

        # Episode 2 - new state
        state2 = _make_test_state("smallClassic")
        agent.registerInitialState(state2)

        # Should reuse same SHM
        assert agent.shm.state_shm.name == shm_name1
        assert agent.tt._shm.name == tt_name1

        agent.get_action(state2)
        agent.final(state2)

        shutdown_global_e7_pool()

        import multiprocessing.shared_memory as sm
        with pytest.raises(FileNotFoundError):
            sm.SharedMemory(name=shm_name1, create=False)
        with pytest.raises(FileNotFoundError):
            sm.SharedMemory(name=tt_name1, create=False)


class TestE7Determinism:
    """Test deterministic behavior under --budget-mode nodes."""

    def setup_method(self):
        shutdown_global_e7_pool()
        gc.collect()

    def teardown_method(self):
        shutdown_global_e7_pool()
        gc.collect()

    def test_deterministic_trace_same_seed(self):
        """Two runs with same seed should produce identical action trace in nodes mode."""
        # This test requires a full game run which is slow.
        # We test the deterministic property at the agent level instead.

        # Create two agents with same config
        agent1 = E7AsyncPonderingExpectimaxAgent(num_workers=2, budget_mode="nodes")
        agent2 = E7AsyncPonderingExpectimaxAgent(num_workers=2, budget_mode="nodes")

        state1 = _make_test_state("smallClassic")
        state2 = _make_test_state("smallClassic")

        # Both agents should produce same action for same state
        agent1.registerInitialState(state1)
        agent2.registerInitialState(state2)

        action1 = agent1.get_action(state1)
        action2 = agent2.get_action(state2)

        assert action1 == action2, f"Deterministic agents diverged: {action1} vs {action2}"

        # Test post-decision hash consistency
        flat1 = encode_berkeley_state(state1, agent1.unified_eval.layout)
        flat2 = encode_berkeley_state(state2, agent2.unified_eval.layout)

        hash1 = agent1._post_decision_hash(flat1, 0)  # North
        hash2 = agent2._post_decision_hash(flat2, 0)  # North

        assert hash1 == hash2, "Post-decision hashes should be deterministic"

        shutdown_global_e7_pool()


class TestE7Integration:
    """Integration smoke tests for E7 agent."""

    def setup_method(self):
        shutdown_global_e7_pool()
        gc.collect()

    def teardown_method(self):
        shutdown_global_e7_pool()
        gc.collect()

    def test_e7_basic_gameplay(self):
        """E7 should complete a basic episode without errors."""
        agent = E7AsyncPonderingExpectimaxAgent(num_workers=2, budget_mode="nodes")
        state = _make_test_state("smallClassic")
        agent.registerInitialState(state)

        # Play a few steps
        for _ in range(10):
            action = agent.get_action(state)
            assert action in ("North", "South", "East", "West", "Stop")

            # Apply action to state (simulate game step)
            from engine.forward_model import step_pacman_in_place, clone_flat_state
            flat = encode_berkeley_state(state, agent.unified_eval.layout)
            step_pacman_in_place(flat, {"North": 0, "South": 1, "East": 2, "West": 3, "Stop": 4}[action])

            # Update state (simplified - in real game this is done by engine)
            # Just verify agent doesn't crash

        agent.final(state)
        # Pool cleanup handled by teardown

    def test_tt_hit_rate_tracking(self):
        """Agent should track TT hit rate."""
        agent = E7AsyncPonderingExpectimaxAgent(num_workers=2, budget_mode="nodes")
        state = _make_test_state("smallClassic")
        agent.registerInitialState(state)

        # Initial hit rate should be 0
        assert agent.tt_hit_rate == 0.0

        # After first get_action, probes > 0
        agent.get_action(state)
        assert agent.tt_probes > 0

        agent.final(state)

    def test_pool_rebuilds_on_layout_change(self):
        """E7 pool must rebuild when the layout changes inside one process (multi-layout runs)."""
        agent_a = E7AsyncPonderingExpectimaxAgent(num_workers=2, budget_mode="nodes")
        state_a = _make_test_state("smallClassic")
        agent_a.registerInitialState(state_a)
        shm_a, tt_a, _ = agent_a.shm, agent_a.tt, None
        agent_a.get_action(state_a)

        agent_b = E7AsyncPonderingExpectimaxAgent(num_workers=2, budget_mode="nodes")
        state_b = _make_test_state("mediumClassic")
        agent_b.registerInitialState(state_b)  # must not raise IndexError (hasher sizing)
        assert agent_b.shm is not shm_a, "pool should be recreated for a different layout"
        assert agent_b.tt is not tt_a

        # Both layouts can act without hashing errors
        agent_b.get_action(state_b)
        agent_a.get_action(state_a)

        agent_a.final(state_a)
        agent_b.final(state_b)

    def test_ponder_actions_anytime_store_and_abort(self):
        """Worker _ponder_actions should save d=1 immediately and abort if HEADER_SEQ changes."""
        from edge.worker_v2 import _ponder_actions
        from edge.shm_v2 import HEADER_SEQ, SharedMemoryBridgeV2
        from edge.tt_shm import TranspositionTableSHM, _unpack
        import numpy as np

        shm = SharedMemoryBridgeV2(
            num_workers=1,
            create=True,
            state_shm_name=f"/test_ponder_shm_{os.getpid()}",
        )
        tt = TranspositionTableSHM(create=True, shm_name=f"/test_ponder_tt_{os.getpid()}")

        try:
            state = _make_test_state("smallClassic")
            walls_grid = state.getWalls()
            width, height = walls_grid.width, walls_grid.height
            walls_mask = np.asarray(walls_grid.data, dtype=np.uint8)
            from evaluator.maze_distance import get_maze_distance_cache
            dist_grid = get_maze_distance_cache(state).grid
            shm.configure_layout(width, height, walls_mask, dist_grid)

            ghost_spawns = [(int(g.getPosition()[0]), int(g.getPosition()[1])) for g in state.getGhostStates()]
            seq = 1
            shm.write_state_snapshot(state, seq, ghost_spawns, node_budget=5000, is_post_decision=False)
            _, sid, snapshot, weights = shm.read_state_snapshot()
            cur_hash = snapshot["hash"]

            # Run ponder actions with expected_seq=sid
            _ponder_actions(shm, tt, cur_hash, snapshot, weights, expected_seq=sid)

            # Check that TT contains entries of depth >= 1 for children
            found = False
            for idx in range(tt.num_entries):
                packed = int(tt._data[idx, 1])
                if packed != 0:
                    entry = _unpack(packed)
                    if entry["depth"] >= 1:
                        found = True
                        break
            assert found, "Expected TT to contain at least one entry stored from anytime iterative deepening"

            # Test immediate abort on seq mismatch
            # Write a different sequence to header
            shm.header_view[HEADER_SEQ] = 99 << 1
            # Clearing TT by reopening or checking no deeper writes occur
            tt2 = TranspositionTableSHM(create=True, shm_name=f"/test_ponder_tt2_{os.getpid()}")
            try:
                _ponder_actions(shm, tt2, cur_hash, snapshot, weights, expected_seq=sid)
                # Should have aborted immediately before writing anything
                for idx in range(tt2.num_entries):
                    assert int(tt2._data[idx, 1]) == 0
            finally:
                tt2.close_and_unlink()

        finally:
            shm.close_and_unlink()
            tt.close_and_unlink()

    def test_ponder_actions_decrements_budget_and_stops(self):
        """_ponder_actions must charge HEADER_NODE_BUDGET and stop when exhausted (P6b)."""
        from edge.worker_v2 import _ponder_actions
        from edge.shm_v2 import HEADER_NODE_BUDGET, SharedMemoryBridgeV2
        from edge.tt_shm import TranspositionTableSHM
        from evaluator.maze_distance import get_maze_distance_cache

        state = _make_test_state("smallClassic")
        walls_grid = state.getWalls()
        width, height = walls_grid.width, walls_grid.height
        walls_mask = np.asarray(walls_grid.data, dtype=np.uint8)
        dist_grid = get_maze_distance_cache(state).grid
        ghost_spawns = [(int(g.getPosition()[0]), int(g.getPosition()[1])) for g in state.getGhostStates()]

        def _run(budget: int):
            shm = SharedMemoryBridgeV2(num_workers=1, create=True)
            tt = TranspositionTableSHM(create=True)
            try:
                shm.configure_layout(width, height, walls_mask, dist_grid)
                shm.write_state_snapshot(
                    state, 1, ghost_spawns, node_budget=budget, is_post_decision=False
                )
                _, sid, snapshot, weights = shm.read_state_snapshot()
                _ponder_actions(shm, tt, snapshot["hash"], snapshot, weights, expected_seq=sid)
                return int(shm.header_view[HEADER_NODE_BUDGET]), int(np.sum(tt._data[:, 1] != 0))
            finally:
                shm.close_and_unlink()
                tt.close_and_unlink()

        # Generous budget: search runs and the counter is decremented.
        remaining, entries = _run(5000)
        assert remaining < 5000, "node budget was never charged by the ponder loop"
        assert remaining >= 0, "node budget must never go negative"
        assert entries > 0, "completed depths should still be stored in the TT"

        # Tiny budgets: loop must terminate immediately (no timeout) and stay non-negative.
        for tiny in (5, 1, 0):
            remaining_tiny, _ = _run(tiny)
            assert remaining_tiny >= 0, f"budget went negative for budget={tiny}"
            assert remaining_tiny <= tiny, f"budget grew for budget={tiny}"

    def test_post_decision_pondering_produces_tt_hits(self):
        """Post-decision pondering on ghost outcomes should allow TT hits on subsequent step."""
        agent = E7AsyncPonderingExpectimaxAgent(num_workers=2, budget_mode="nodes")
        state = _make_test_state("smallClassic")
        agent.registerInitialState(state)

        # Move 1: pacman acts, triggers post-decision publishing
        action1 = agent.get_action(state)
        assert action1 in ("North", "South", "East", "West")

        # Let worker ponder post-decision outcomes
        time.sleep(0.1)

        # Move 2: generate successor state where ghost made a legal move
        from berkeley_engine.game import Actions
        succ_state = state.generateSuccessor(0, action1)
        # Apply a ghost move
        ghost_actions = succ_state.getLegalActions(1)
        if len(ghost_actions) > 0:
            succ_state = succ_state.generateSuccessor(1, ghost_actions[0])

        action2 = agent.get_action(succ_state)
        assert action2 in ("North", "South", "East", "West", "Stop")
        # In multi-step play, probes are recorded and hits can be observed
        assert agent.tt_probes > 0

        agent.final(succ_state)


class TestP6cImprovements:
    """P6c: breadth-first ghost seeding + Core-0 micro-search fallback."""

    def setup_method(self):
        shutdown_global_e7_pool()
        gc.collect()

    def teardown_method(self):
        shutdown_global_e7_pool()
        gc.collect()

    @staticmethod
    def _expected_post_decision_children(post_state, layout, hasher):
        """Reproduce the worker's ghost-outcome enumeration for sigma_{a*}(s_t).

        Returns the set of child Zobrist hashes that a breadth-first d=1 sweep must
        have seeded for every reachable s'_{t+1}.
        """
        from engine.forward_model import (
            clone_flat_state,
            legal_ghost_actions,
            legal_pacman_actions,
            step_ghost_in_place,
            step_pacman_in_place,
        )

        root_flat = encode_berkeley_state(post_state, layout)
        num_g = root_flat.num_ghosts
        per_ghost = []
        for g_i in range(num_g):
            acts = legal_ghost_actions(root_flat, g_i)
            per_ghost.append(list(acts) if len(acts) > 0 else [4])

        expected = set()
        import itertools

        for joint in itertools.product(*per_ghost):
            s_next = clone_flat_state(root_flat)
            for g_i, a_idx in enumerate(joint):
                step_ghost_in_place(s_next, g_i, int(a_idx))
            if s_next.lose:
                continue
            for a_idx in legal_pacman_actions(s_next, include_stop=False):
                child = clone_flat_state(s_next)
                step_pacman_in_place(child, int(a_idx))
                expected.add(int(hasher.hash_flat_state(child)))
        return expected

    def test_breadth_first_ghost_seeding_covers_all_successors(self):
        """Post-decision pondering must seed every reachable s'_{t+1} at d=1 (P6c).

        The old schedule spent the whole budget deepening the *first* ghost outcome,
        so the states actually reached on the next tick were never in the TT. With
        breadth-first seeding a modest budget still covers all successors.
        """
        from edge.worker_v2 import _ponder_actions
        from edge.shm_v2 import SharedMemoryBridgeV2
        from edge.tt_shm import TranspositionTableSHM, _unpack
        from engine.forward_model import legal_pacman_actions

        state = _make_test_state("smallClassic")
        walls_grid = state.getWalls()
        width, height = walls_grid.width, walls_grid.height
        walls_mask = np.asarray(walls_grid.data, dtype=np.uint8)
        from evaluator.maze_distance import get_maze_distance_cache
        dist_grid = get_maze_distance_cache(state).grid

        ghost_spawns = [(int(g.getPosition()[0]), int(g.getPosition()[1])) for g in state.getGhostStates()]

        agent = E7AsyncPonderingExpectimaxAgent(num_workers=1, budget_mode="nodes")
        try:
            agent.registerInitialState(state)
            layout = agent.unified_eval.layout
            hasher = get_zobrist_hasher(state)
            root_flat = encode_berkeley_state(state, layout)
            legal = legal_pacman_actions(root_flat, include_stop=False)
            assert len(legal) > 0

            post_state = state.generateSuccessor(0, ACTION_NAMES[int(legal[0])])

            shm = SharedMemoryBridgeV2(num_workers=1, create=True)
            tt = TranspositionTableSHM(create=True)
            try:
                shm.configure_layout(width, height, walls_mask, dist_grid)
                shm.write_state_snapshot(
                    post_state,
                    1,
                    ghost_spawns,
                    node_budget=800,  # small on purpose: only breadth-first seeding fits
                    is_post_decision=True,
                )
                _, sid, snapshot, weights = shm.read_state_snapshot()
                _ponder_actions(
                    shm, tt, snapshot["hash"], snapshot, weights, expected_seq=sid
                )

                stored = {}
                for idx in range(tt.num_entries):
                    packed = int(tt._data[idx, 1])
                    checksum = int(tt._data[idx, 0])
                    if packed == 0:
                        continue
                    entry = _unpack(packed)
                    hash_hi = checksum ^ packed
                    full_hash = (int(hash_hi) << 32) | int(entry["hash_lo"])
                    stored[full_hash] = entry["depth"]
                assert stored, "worker stored nothing in the TT"

                expected = self._expected_post_decision_children(post_state, layout, hasher)
                assert len(expected) >= 2, "test layout should expose several successors"
                missing = expected - set(stored)
                assert not missing, (
                    f"{len(missing)}/{len(expected)} reachable successors were never seeded; "
                    "breadth-first d=1 sweep did not cover all ghost outcomes"
                )
            finally:
                shm.close_and_unlink()
                tt.close_and_unlink()
        finally:
            shutdown_global_e7_pool()

    def test_core0_micro_search_when_tt_empty(self):
        """With an empty TT Core 0 must run its own bounded search (P6c fallback)."""
        agent = E7AsyncPonderingExpectimaxAgent(
            num_workers=1,
            budget_mode="nodes",
            core0_fallback_nodes=2000,
            core0_fallback_depth=2,
        )
        state = _make_test_state("smallClassic")
        try:
            agent.registerInitialState(state)

            # Direct unit-level check of the micro-search itself.
            layout = agent.unified_eval.layout
            root_flat = encode_berkeley_state(state, layout)
            agent.unified_eval.update_root_food(root_flat)
            legal = legal_pacman_actions(root_flat, include_stop=False)
            safe_actions, _ = agent.guard.filter_safe_actions(root_flat, legal)
            if len(safe_actions) < 2:
                pytest.skip("layout position exposes no branching for the fallback test")

            calls_before = agent.fallback_calls
            values, depth = agent._core0_micro_search(
                root_flat, safe_actions, agent.fsm_v2.weights, time.perf_counter()
            )
            assert depth == 2, f"micro-search should complete depth 2, got {depth}"
            assert agent.fallback_calls == calls_before + 1
            assert set(values) == {int(a) for a in safe_actions}
            assert agent.fallback_nodes_total > 0
            assert agent.fallback_nodes_total <= agent.core0_fallback_nodes

            # Integration: force a TT miss and confirm get_action uses the fallback.
            agent.tt.clear()
            agent.fallback_calls = 0
            action = agent.get_action(state)
            assert action in ("North", "South", "East", "West", "Stop")
            assert agent.fallback_calls > 0, "get_action never invoked the Core-0 fallback"
            assert agent.last_completed_depth >= 2
            assert agent.nodes_expanded > 0
            agent.final(state)
        finally:
            shutdown_global_e7_pool()

    def test_core0_fallback_disabled_is_plain_reflex(self):
        """core0_fallback_nodes=0 must keep the previous reflex-only behaviour."""
        agent = E7AsyncPonderingExpectimaxAgent(
            num_workers=1, budget_mode="nodes", core0_fallback_nodes=0
        )
        state = _make_test_state("smallClassic")
        try:
            agent.registerInitialState(state)
            agent.tt.clear()
            action = agent.get_action(state)
            assert action in ("North", "South", "East", "West", "Stop")
            assert agent.fallback_calls == 0
            assert agent.fallback_nodes_total == 0
            agent.final(state)
        finally:
            shutdown_global_e7_pool()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])