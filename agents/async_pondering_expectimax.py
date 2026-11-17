"""E7: Asynchronous Pondering Expectimax Agent (Phase P6).

Core 0 publishes state to SHM, workers run continuous pondering (iterative deepening
with value-aware horizon pruning), Core 0 probes TT by exact Zobrist hash match,
falls back to instant reflex (same evaluator), records tt_hit_rate, and cleanly
shuts down workers/SHM on episode end.
"""

import atexit
import time
import numpy as np
from evaluator.unified_eval import UnifiedEvaluator
from engine.layout_compiler import ACTION_NAMES, get_compiled_layout
from engine.forward_model import encode_berkeley_state, legal_pacman_actions
from fsm.mode_fsm_v2 import ModeFSMv2
from agents.oscillation_guard import OscillationGuard
from edge.cpu_affinity import pin_process_to_cores
from edge.shm_v2 import (
    SharedMemoryBridgeV2,
    STATUS_RUNNING,
    STATUS_EPISODE_DONE,
    STATUS_TERMINATE,
)
from edge.worker_v2 import ensure_worker_pool, shutdown_workers, PONDER_DEPTH
from edge.tt_shm import TranspositionTableSHM, make_value_to_go, reconstruct_total_eval
from engine.zobrist import ZobristHasher, get_zobrist_hasher
from agents.sync_topology_expectimax import search_root_depth_njit, HORIZON_EPSILON
from inference.ghost_belief import (
    GhostBeliefTracker,
    direction_name_to_idx,
    make_action_context,
)
from evaluator.tuned_weights import resolve_tuned_targets

_GLOBAL_E7_POOL = {
    "shm": None,
    "tt": None,
    "workers": [],
    "num_workers": 0,
    "hasher": None,
    "layout_key": None,
}


def get_or_create_e7_pool(
    num_workers: int = 3, layout_key: tuple | None = None
) -> tuple[SharedMemoryBridgeV2, TranspositionTableSHM, ZobristHasher]:
    global _GLOBAL_E7_POOL
    shm = _GLOBAL_E7_POOL["shm"]
    tt = _GLOBAL_E7_POOL["tt"]
    workers = _GLOBAL_E7_POOL["workers"]
    hasher = _GLOBAL_E7_POOL["hasher"]

    # The Zobrist hasher tables and TT entries are layout-specific (num_cells sizing),
    # so a layout change inside one process must rebuild the whole pool.
    if layout_key is not None and _GLOBAL_E7_POOL["layout_key"] != layout_key:
        shutdown_global_e7_pool()
        shm = None
        tt = None
        workers = []
        hasher = None

    if shm is not None and tt is not None and len(workers) == num_workers and all(w.is_alive() for w in workers):
        return shm, tt, hasher

    shutdown_global_e7_pool()

    shm = SharedMemoryBridgeV2(num_workers=num_workers, create=True)
    tt = TranspositionTableSHM(create=True)
    workers = ensure_worker_pool(num_workers, shm.state_shm.name, tt._shm.name)
    hasher = None

    _GLOBAL_E7_POOL["shm"] = shm
    _GLOBAL_E7_POOL["tt"] = tt
    _GLOBAL_E7_POOL["workers"] = workers
    _GLOBAL_E7_POOL["num_workers"] = num_workers
    _GLOBAL_E7_POOL["hasher"] = hasher
    _GLOBAL_E7_POOL["layout_key"] = layout_key

    time.sleep(0.2)
    return shm, tt, hasher


def shutdown_global_e7_pool():
    global _GLOBAL_E7_POOL
    shm = _GLOBAL_E7_POOL.get("shm")
    tt = _GLOBAL_E7_POOL.get("tt")
    workers = _GLOBAL_E7_POOL.get("workers", [])
    hasher = _GLOBAL_E7_POOL.get("hasher")

    if shm is not None:
        try:
            shm.set_status(STATUS_TERMINATE)
        except Exception:
            pass

    shutdown_workers()
    workers.clear()

    if shm is not None:
        shm.close_and_unlink()
        _GLOBAL_E7_POOL["shm"] = None

    if tt is not None:
        tt.close_and_unlink()
        _GLOBAL_E7_POOL["tt"] = None

    _GLOBAL_E7_POOL["hasher"] = None
    _GLOBAL_E7_POOL["layout_key"] = None


atexit.register(shutdown_global_e7_pool)


class E7AsyncPonderingExpectimaxAgent:
    """E7 (Phase P6): Core-0 reflex + asynchronous TT probe + worker pondering.

    - Publishes full snapshot (with Zobrist hash, weights, node budget) to SHM v2.
    - Lazy-SMP workers (edge/worker_v2.py) continuously run iterative deepening
      on the latest state and store value-to-go in lock-free TT (edge/tt_shm.py).
    - Core 0 computes instant reflex (depth-1 with unified evaluator) for all
      legal actions, then probes TT for each post-decision state by exact hash.
    - Only uses TT entries when Zobrist hash matches 100% (no seq_id, no decay).
    - Records tt_hit_rate for telemetry.
    - Cleanly shuts down workers and SHM on episode end.
    """

    __slots__ = (
        "num_workers",
        "shm",
        "tt",
        "hasher",
        "fsm_v2",
        "guard",
        "unified_eval",
        "ablate_flags",
        "use_horizon_pruning",
        "use_tt",
        "use_pondering",
        "ghost_spawns",
        "seq_id",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
        "tt_hits",
        "tt_probes",
        "tt_hits_total",
        "tt_probes_total",
        "budget_mode",
        "core0_fallback_nodes",
        "core0_fallback_ms",
        "core0_fallback_depth",
        "decision_deadline_ms",
        "fallback_calls",
        "fallback_nodes_total",
        "use_inference",
        "belief",
        "p_dir_vec",
    )

    def __init__(
        self,
        num_workers: int = 3,
        ablate: tuple[str, ...] = (),
        budget_mode: str = "time",
        core0_fallback_nodes: int = 3500,
        core0_fallback_ms: float = 7.0,
        core0_fallback_depth: int = 5,
        decision_deadline_ms: float = 10.0,
        weights_path=None,
        base_weights=None,
    ):
        """P8: `core0_fallback_depth` is raised from 2 to 5 so Core 0 can commit a
        deeper value when the worker TT is still shallow (P6c diagnosis: the depth-2
        ceiling, not TT coverage, was the binding limit). The node budget keeps
        `--budget-mode nodes` deterministic; the wall-clock guard is consulted only in
        "time" mode and stays below `decision_deadline_ms`.
        """
        if budget_mode not in ("time", "nodes"):
            raise ValueError(f"budget_mode must be 'time' or 'nodes', got {budget_mode!r}")
        self.budget_mode = budget_mode
        self.ablate_flags = set(ablate) if ablate else set()
        self.use_horizon_pruning = "no_horizon" not in self.ablate_flags
        # P9 ablations of the two async mechanisms, kept orthogonal so each can be
        # attributed on its own:
        #   no_tt        -> workers still ponder and publish, Core 0 never probes the
        #                   TT (pure reflex + bounded micro-search).
        #   no_pondering -> Core 0 still probes, but never hands snapshots to the
        #                   workers, so the TT stays cold and every probe misses.
        self.use_tt = "no_tt" not in self.ablate_flags
        self.use_pondering = "no_pondering" not in self.ablate_flags
        # Core-0 micro-search fallback (P6c): when no worker TT entry is usable, Core 0
        # runs a bounded search itself so the agent is not limited to reflex depth-1.
        self.core0_fallback_nodes = int(core0_fallback_nodes)
        self.core0_fallback_ms = float(core0_fallback_ms)
        self.core0_fallback_depth = max(1, int(core0_fallback_depth))
        self.decision_deadline_ms = float(decision_deadline_ms)
        self.fallback_calls = 0
        self.fallback_nodes_total = 0
        use_hyst = "no_hysteresis" not in self.ablate_flags
        use_guard = "no_guard" not in self.ablate_flags
        use_pocket = "no_pocket" not in self.ablate_flags

        self.num_workers = min(3, max(1, int(num_workers)))
        # P8: tuned weights (base evaluator vector + FSM mode targets) from one loader;
        # `no_tuning` restores the frozen defaults for the ablation.
        if "no_tuning" in self.ablate_flags:
            tuned_base, tuned_targets = None, None
        else:
            tuned_base, tuned_targets = resolve_tuned_targets(
                weights_path, base_weights=base_weights
            )
        self.fsm_v2 = ModeFSMv2(
            beta=0.30, min_dwell=3, use_hysteresis=use_hyst, targets=tuned_targets
        )
        self.guard = OscillationGuard(enabled=use_guard, pocket_filter_enabled=use_pocket)
        self.unified_eval = UnifiedEvaluator(weights=tuned_base)
        self.shm = None
        self.tt = None
        self.hasher = None
        self.ghost_spawns = []
        self.seq_id = 0
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False
        self.tt_hits = 0
        self.tt_probes = 0
        self.tt_hits_total = 0
        self.tt_probes_total = 0
        # P7 Bayesian ghost-type inference: per-ghost P(Directional) posterior feeds the
        # search kernel's chance model (mixture over {Random, Directional}).
        self.use_inference = "no_inference" not in self.ablate_flags
        self.belief = GhostBeliefTracker(0)
        self.p_dir_vec = np.zeros(0, dtype=np.float64)

    def registerInitialState(self, state):
        pin_process_to_cores([0])
        self.unified_eval.bind_state(state)
        self.fsm_v2.reset()
        self.guard.reset()
        self.seq_id = 0
        self.belief = GhostBeliefTracker(0)
        self.ghost_spawns = [
            (int(g.getPosition()[0]), int(g.getPosition()[1])) for g in state.getGhostStates()
        ]

        walls_grid = state.getWalls()
        width, height = walls_grid.width, walls_grid.height
        walls_mask = np.asarray(walls_grid.data, dtype=np.uint8)
        layout_key = (int(width), int(height), hash(walls_mask.tobytes()))

        self.shm, self.tt, _ = get_or_create_e7_pool(self.num_workers, layout_key=layout_key)
        # dist_grid is already a numpy array after bind_state
        dist_grid = self.unified_eval.layout.dist_grid if self.unified_eval.layout else None
        if dist_grid is None:
            from evaluator.maze_distance import get_maze_distance_cache
            dist_grid = get_maze_distance_cache(state).grid
        self.shm.configure_layout(width, height, walls_mask, dist_grid)

        self.hasher = self.shm.bind_hasher(self.unified_eval.layout)

        # Wait for worker pool JIT warm-up/readiness before game loop starts
        if self.num_workers > 0 and hasattr(self.shm, "wait_for_workers_ready"):
            self.shm.wait_for_workers_ready(self.num_workers, timeout_s=30.0)

        # Warm up Numba JIT on initial state
        flat0 = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(flat0)
        self.unified_eval.evaluate_flat(flat0, self.fsm_v2.weights)

        # P7: size the posterior vector to this layout's ghost count.
        self.belief.set_num_ghosts(int(flat0.num_ghosts))
        self.p_dir_vec = (
            self.belief.vector() if self.use_inference else np.zeros(0, dtype=np.float64)
        )

        # P6c: warm the shared search kernel too. The Core-0 fallback micro-search
        # calls it from the game loop; without this the first fallback pays the
        # one-off JIT compilation and blows past `decision_deadline_ms`.
        legal0 = legal_pacman_actions(flat0, include_stop=False)
        if len(legal0) > 0 and self.unified_eval.food_field is not None:
            for warm_depth in range(1, max(2, self.core0_fallback_depth) + 1):
                search_root_depth_njit(
                    flat0,
                    legal0,
                    warm_depth,
                    self.use_horizon_pruning,
                    500,
                    self.unified_eval.food_field,
                    self.fsm_v2.weights,
                    HORIZON_EPSILON,
                    self.p_dir_vec,
                    self.use_inference,
                )

        self.tt_hits = 0
        self.tt_probes = 0
        self.tt_hits_total = 0
        self.tt_probes_total = 0
        self.fallback_calls = 0
        self.fallback_nodes_total = 0

    def _post_decision_hash(self, flat, action_idx: int) -> np.uint64:
        """Compute Zobrist hash of the post-decision state after Pac-Man action."""
        from engine.forward_model import clone_flat_state, step_pacman_in_place
        child = clone_flat_state(flat)
        step_pacman_in_place(child, action_idx)
        return self.hasher.hash_flat_state(child)

    def get_action(self, state):
        t_start = time.perf_counter()
        self.tt_hits = 0
        self.tt_probes = 0

        if self.shm is None or self.tt is None or self.unified_eval.layout is None:
            self.registerInitialState(state)

        root_flat = encode_berkeley_state(state, self.unified_eval.layout)
        self.unified_eval.update_root_food(root_flat)
        self.guard.record_step(root_flat.pac_cell, root_flat.num_food)

        # 0. P7: Bayes-update the per-ghost posterior from the moves the ghosts just made
        #    (scored against the context we remembered at the end of the previous tick),
        #    so the chance model published below is the *current* belief.
        self._observe_ghosts(state)

        # 1. Publish snapshot to SHM for workers (seq-locked, includes hash & weights)
        self.seq_id += 1
        _, active_weights = self.fsm_v2.update(root_flat)
        if self.use_pondering:
            self.shm.write_state_snapshot(
                state,
                self.seq_id,
                self.ghost_spawns,
                weights=active_weights,
                node_budget=8500,
                p_dir=self.p_dir_vec if self.use_inference else None,
            )

        # 2. Legal actions
        legal_idx = legal_pacman_actions(root_flat, include_stop=False)
        if len(legal_idx) == 0:
            return "Stop"
        if len(legal_idx) == 1:
            self.last_completed_depth = 1
            self.nodes_expanded = 1
            chosen_idx = int(legal_idx[0])
            self._publish_post_decision(root_flat, chosen_idx, active_weights)
            self._remember_post_decision(root_flat, chosen_idx)
            return ACTION_NAMES[chosen_idx]

        # 3. Topological Safety Filter
        safe_actions, _ = self.guard.filter_safe_actions(root_flat, legal_idx)
        if len(safe_actions) == 1:
            self.last_completed_depth = 1
            self.nodes_expanded = len(legal_idx)
            chosen_idx = int(safe_actions[0])
            self._publish_post_decision(root_flat, chosen_idx, active_weights)
            self._remember_post_decision(root_flat, chosen_idx)
            return ACTION_NAMES[chosen_idx]

        # 4. OscillationGuard adjustments
        guard_adj = self.guard.compute_action_adjustments(root_flat, safe_actions)

        # 5. Instant reflex (depth-1) for all safe actions using unified evaluator
        reflex_values = {}
        post_hashes = {}
        post_scores = {}
        for a_raw in safe_actions:
            a_idx = int(a_raw)
            from engine.forward_model import clone_flat_state, step_pacman_in_place
            child = clone_flat_state(root_flat)
            step_pacman_in_place(child, a_idx)
            reflex_values[a_idx] = self.unified_eval.evaluate_flat(child, active_weights)
            post_hashes[a_idx] = self.hasher.hash_flat_state(child)
            post_scores[a_idx] = int(child.score)

        self.last_completed_depth = 1

        # 6. Probe TT for each post-decision state (exact hash match only).
        #    `no_tt` skips the probe entirely: the TT is still populated by the
        #    workers, it is just never consulted, so the ablation isolates the value
        #    of *using* pondered results rather than the cost of producing them.
        tt_values = {}
        tt_depths = {}
        if self.use_tt:
            for a_idx, h in post_hashes.items():
                self.tt_probes += 1
                entry = self.tt.probe(h)
                if entry is not None:
                    self.tt_hits += 1
                    tt_depths[a_idx] = int(entry["depth"])
                    # Reconstruct total eval: value_to_go + cumulative_score
                    tt_values[a_idx] = reconstruct_total_eval(entry["value_to_go"], post_scores[a_idx])
                else:
                    tt_values[a_idx] = None
                    tt_depths[a_idx] = 0
        else:
            for a_idx in post_hashes:
                tt_values[a_idx] = None
                tt_depths[a_idx] = 0
        self.tt_hits_total += self.tt_hits
        self.tt_probes_total += self.tt_probes

        # 6b. Core-0 micro-search fallback (P6c): if any safe action has no TT entry,
        # or only a shallower one than PONDER_DEPTH, Core 0 spends a strictly bounded
        # node/time budget on its own iterative deepening instead of falling back to
        # pure reflex. Node-bounded, so `--budget-mode nodes` stays deterministic.
        fallback_values, fallback_depth = {}, 0
        fb_nodes_before = self.fallback_nodes_total
        needs_fallback = any(
            tt_values[int(a)] is None or tt_depths[int(a)] < PONDER_DEPTH
            for a in safe_actions
        )
        if needs_fallback:
            fallback_values, fallback_depth = self._core0_micro_search(
                root_flat, safe_actions, active_weights, t_start
            )

        # 7. Select action: take the deepest available value per action (TT wins ties),
        #    then fall back to reflex for actions with neither.
        best_action_idx = int(safe_actions[0])
        best_total = float("-inf")
        for a_raw in safe_actions:
            a_idx = int(a_raw)
            tt_depth = tt_depths[a_idx]
            if tt_values[a_idx] is not None and tt_depth >= fallback_depth:
                search_val = tt_values[a_idx]
                used_depth = tt_depth
            elif a_idx in fallback_values:
                search_val = fallback_values[a_idx]
                used_depth = fallback_depth
            else:
                search_val = reflex_values[a_idx]
                used_depth = 1
            if used_depth > self.last_completed_depth:
                self.last_completed_depth = used_depth
            total_val = search_val + guard_adj[a_idx]
            if total_val > best_total:
                best_total = total_val
                best_action_idx = a_idx

        # Core 0 itself only expands nodes inside the bounded fallback micro-search;
        # reflex evaluation is not a node expansion.
        self.nodes_expanded = int(self.fallback_nodes_total - fb_nodes_before)

        # 8. Pondering: Publish post-decision state sigma_{a^*}(s_t) for worker ghost expansion
        self._publish_post_decision(root_flat, best_action_idx, active_weights)
        self._remember_post_decision(root_flat, best_action_idx)

        return ACTION_NAMES[best_action_idx]

    def _core0_micro_search(self, root_flat, safe_actions, active_weights, t_start):
        """Bounded Core-0 iterative deepening used only when the worker TT is not enough.

        P6c: a TT miss (or an entry shallower than PONDER_DEPTH) previously degraded the
        agent to pure reflex depth-1, so E7 never actually played deeper than E4/E6.
        Here Core 0 spends a small, explicitly capped budget on the same njit search the
        workers use, keeping the decision well inside `decision_deadline_ms`.

        Determinism: the node cap `core0_fallback_nodes` is honoured in both budget modes,
        and the wall-clock guard is only consulted in "time" mode (P5 `nodes` gate reads
        no clock at all).

        Returns (values_by_action, depth). Empty dict/0 when nothing completed.
        """
        if self.core0_fallback_nodes <= 0 or self.core0_fallback_depth <= 0:
            return {}, 0
        if self.unified_eval.food_field is None:
            return {}, 0

        if self.budget_mode == "time":
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if elapsed_ms >= self.decision_deadline_ms:
                return {}, 0

        self.fallback_calls += 1
        ordered_actions = np.asarray(safe_actions, dtype=np.int8)
        remaining = int(self.core0_fallback_nodes)
        values, best_depth = {}, 0

        for depth in range(2, self.core0_fallback_depth + 1):
            if remaining <= 0:
                break
            if self.budget_mode == "time":
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                if elapsed_ms >= self.decision_deadline_ms:
                    break

            q_values, nodes_used, cut_off = search_root_depth_njit(
                root_flat,
                ordered_actions,
                depth,
                self.use_horizon_pruning,
                remaining,
                self.unified_eval.food_field,
                active_weights,
                HORIZON_EPSILON,
                self.p_dir_vec if self.use_inference else np.zeros(0, dtype=np.float64),
                self.use_inference,
            )
            spent = max(1, int(nodes_used))
            remaining = max(0, remaining - spent)
            self.fallback_nodes_total += spent

            if cut_off or q_values is None:
                # Strict full-depth commit: discard partial results.
                break

            values = {int(k): float(v) for k, v in q_values.items()}
            best_depth = depth
            # Re-order next iteration best-first, mirroring the E6 search loop.
            if depth + 1 <= self.core0_fallback_depth:
                ordered_actions = np.asarray(
                    sorted(ordered_actions, key=lambda a: values.get(int(a), float("-inf")), reverse=True),
                    dtype=np.int8,
                )

        return values, best_depth

    def _publish_post_decision(self, root_flat, action_idx: int, active_weights) -> None:
        """Publish post-decision state sigma_{a^*}(s_t) to SHM for worker pondering."""
        if self.shm is None or not self.use_pondering:
            return
        from engine.forward_model import clone_flat_state, step_pacman_in_place
        post_flat = clone_flat_state(root_flat)
        step_pacman_in_place(post_flat, action_idx)
        self.seq_id += 1
        self.shm.write_state_snapshot(
            post_flat,
            self.seq_id,
            self.ghost_spawns,
            weights=active_weights,
            node_budget=8500,
            is_post_decision=True,
            p_dir=self.p_dir_vec if self.use_inference else None,
        )

    # ── P7 ghost-type inference plumbing ───────────────────────────────────
    def _observe_ghosts(self, state) -> None:
        """Bayes-update the posterior from the ghosts' actual moves this tick."""
        if not self.use_inference or self.belief.num_ghosts <= 0:
            return
        if self.belief.last_context() is None:
            return
        try:
            ghost_states = state.getGhostStates()
        except Exception:
            return
        n = min(len(ghost_states), self.belief.num_ghosts)
        for g_i in range(n):
            gs = ghost_states[g_i]
            pos = gs.getPosition()
            self.belief.observe(
                g_i,
                int(round(float(pos[0]) * 2.0)),
                int(round(float(pos[1]) * 2.0)),
                direction_name_to_idx(gs.configuration.direction),
            )
        self.p_dir_vec = self.belief.vector()

    def _remember_post_decision(self, root_flat, action_idx: int) -> None:
        """Store sigma_a(s_t) so the next tick can score the ghosts' real moves."""
        if not self.use_inference:
            return
        self.belief.remember_context(make_action_context(root_flat, int(action_idx)))

    def getAction(self, state):
        return self.get_action(state)

    def final(self, state):
        # Signal episode done to workers
        if self.shm is not None:
            self.shm.set_status(STATUS_EPISODE_DONE)

    @property
    def tt_hit_rate(self) -> float:
        """Episode-cumulative TT probe hit rate (0.0 before any probe)."""
        if self.tt_probes_total == 0:
            return 0.0
        return self.tt_hits_total / float(self.tt_probes_total)