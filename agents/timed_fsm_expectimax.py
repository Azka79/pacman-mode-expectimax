"""E2T — E2's rule-FSM expectimax placed under the same real-time budget as E6.

Reviewer objection addressed here: comparing E2 (unbounded fixed-depth ``d=2``)
against E6 (22 ms / 8,500-node iterative deepening) is not a fair comparison,
because the two agents are not spending the same amount of time. E2T keeps the
*exact* E2 decision substrate and only changes how much search it is allowed:

  * ``fsm.mode_fsm.ModeFSM`` (v1 rules + root soft guidance) — identical to E2;
  * ``evaluator.manual_evaluator.ManualHeuristicEvaluator`` — identical to E2;
  * no Numba flat forward model, no 2-core pocket peeling filter, no oscillation
    guard, no value-aware interaction-horizon pruning, no ghost-type inference.

The single change is the search schedule: E2's fixed depth is replaced by
strict full-depth iterative deepening ``d = 1..8`` under ``deadline_s = 0.022``
(the E6 budget). A depth whose pass does not finish inside the deadline is
discarded entirely (strict commit), except depth 1 which is always completed so
a legal action is always returned.

Budget protocol (P5):
    ``budget_mode="time"``   -> wall-clock deadline of 22 ms;
    ``budget_mode="nodes"``  -> ``max_nodes_per_move = 8500`` only, no clock read,
                                so the decision trace is reproducible seed-for-seed.

This agent is a *control arm*: it isolates "how much does E6's search machinery
buy when E2's heuristics are given the same time?" from "how much does the
heuristics/search quality difference buy?".

Telemetry caveat: E2T deliberately spends the full 22 ms per move, so the edge
metric ``decision_misses`` (Core-0 decision latency above ``T_d = 10 ms``) equals
the number of moves. That deadline belongs to the multi-core architecture's
tactical loop, not to this control arm, which is bounded by the shared 22 ms search
budget / 40 ms frame instead.
"""

import time

from evaluator.manual_evaluator import ManualHeuristicEvaluator
from evaluator.maze_distance import get_maze_distance_cache
from fsm.mode_fsm import ModeFSM

#: Same real-time envelope as E6 (agents/sync_topology_expectimax.py) and B6/B7.
E2T_DEADLINE_S = 0.022
#: Same node budget as E6's `nodes` mode, for deterministic traces.
E2T_NODE_BUDGET = 8500
#: Iterative-deepening ceiling (the deadline/budget normally binds long before).
E2T_MAX_DEPTH = 8
#: Clock poll period: one `perf_counter()` read every 8 expanded nodes
#: (bitmasked, same idea as E3's 16-node poll but tighter so the overshoot past
#: the 22 ms envelope stays small in pure Python).
E2T_CLOCK_POLL_MASK = 7


class SearchTimeout(Exception):
    """Raised when an iterative-deepening pass exceeds its deadline or node budget."""


class E2TimedFSMExpectimaxAgent:
    """E2 (ModeFSM v1 + ManualHeuristicEvaluator) with 22 ms iterative deepening.

    Deliberately *not* a subclass of E2's ``FSMGuidedExpectimaxAgent``: the fixed
    depth-2 entry point in ``agents/fsm_expectimax.py`` is a frozen baseline for
    the E2 rows of the paper, so E2T is a separate module rather than a flag on it.
    """

    __slots__ = (
        "evaluator",
        "fsm",
        "max_depth",
        "deadline_s",
        "max_nodes_per_move",
        "budget_mode",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
    )

    def __init__(
        self,
        evaluator=None,
        max_depth: int = E2T_MAX_DEPTH,
        deadline_s: float = E2T_DEADLINE_S,
        max_nodes_per_move: int = E2T_NODE_BUDGET,
        budget_mode: str = "time",
    ):
        if budget_mode not in ("time", "nodes"):
            raise ValueError(f"budget_mode must be 'time' or 'nodes', got {budget_mode!r}")
        self.evaluator = evaluator if evaluator is not None else ManualHeuristicEvaluator()
        self.fsm = ModeFSM()
        self.max_depth = max(1, int(max_depth))
        self.deadline_s = float(deadline_s)
        self.max_nodes_per_move = max(1, int(max_nodes_per_move))
        self.budget_mode = budget_mode
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

    # -- lifecycle --------------------------------------------------------
    def registerInitialState(self, state):
        get_maze_distance_cache(state)
        if hasattr(self.evaluator, "bind_state"):
            self.evaluator.bind_state(state)
        self.fsm.bind_state(state)
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

    # -- decision ---------------------------------------------------------
    def get_action(self, state):
        start = time.perf_counter()
        # `nodes` mode must never branch on the wall clock (P5 determinism gate).
        deadline = None if self.budget_mode == "nodes" else start + self.deadline_s
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        legal = [a for a in state.getLegalPacmanActions() if a != "Stop"]
        if not legal:
            return "Stop"
        if len(legal) == 1:
            self.last_completed_depth = 1
            return legal[0]

        if self.fsm.dist_cache is None:
            self.fsm.bind_state(state)

        # ---- identical to E2: mode rules + root soft guidance ordering ----
        mode = self.fsm.determine_mode(state)
        candidates = []
        for action in legal:
            successor = state.generatePacmanSuccessor(action)
            bonus = self.fsm.compute_soft_guidance(state, action, successor, mode)
            candidates.append((bonus, action, successor))
        candidates.sort(key=lambda item: item[0], reverse=True)

        # Depth 1 is always completed (bounded by 4 x 3^num_ghosts leaf evaluations),
        # so an action is available even if every deeper pass is discarded.
        best_action, _ = self._search_root_at_depth(candidates, 1, None, None)
        self.last_completed_depth = 1

        # ---- strict full-depth iterative deepening under the E6 budget ----
        for depth in range(2, self.max_depth + 1):
            if deadline is not None and time.perf_counter() >= deadline:
                self.timed_out = True
                break

            node_limit = None
            if self.budget_mode == "nodes":
                remaining = self.max_nodes_per_move - self.nodes_expanded
                if remaining <= 0:
                    self.timed_out = True
                    break
                node_limit = self.nodes_expanded + remaining

            try:
                action, _ = self._search_root_at_depth(candidates, depth, deadline, node_limit)
            except SearchTimeout:
                # Partial pass is discarded: never commit a half-searched depth.
                self.timed_out = True
                break

            best_action = action
            self.last_completed_depth = depth

        return best_action

    # Berkeley's Agent interface.
    def getAction(self, state):
        return self.get_action(state)

    # -- search -----------------------------------------------------------
    def _search_root_at_depth(self, candidates, depth, deadline, node_limit):
        best_value = float("-inf")
        best_action = candidates[0][1]
        action_values = {}

        for guidance_bonus, action, successor in candidates:
            if deadline is not None and time.perf_counter() >= deadline:
                raise SearchTimeout
            value = self._expectimax(successor, 1, depth, deadline, node_limit) + guidance_bonus
            action_values[action] = value
            if value > best_value:
                best_value = value
                best_action = action

        return best_action, action_values

    def _expectimax(self, state, agent_index, depth, deadline, node_limit):
        self.nodes_expanded += 1
        if node_limit is not None and self.nodes_expanded > node_limit:
            raise SearchTimeout
        if deadline is not None and (self.nodes_expanded & E2T_CLOCK_POLL_MASK) == 0:
            if time.perf_counter() >= deadline:
                raise SearchTimeout

        if state.isWin() or state.isLose() or depth == 0:
            return self.evaluator.evaluate(state)

        num_agents = state.getNumAgents()
        next_agent = (agent_index + 1) % num_agents
        next_depth = depth - 1 if next_agent == 0 else depth
        legal = state.getLegalActions(agent_index)
        if not legal:
            return self.evaluator.evaluate(state)

        if agent_index == 0:
            actions = [a for a in legal if a != "Stop"]
            if not actions:
                return self.evaluator.evaluate(state)
            best = float("-inf")
            for action in actions:
                value = self._expectimax(
                    state.generateSuccessor(0, action),
                    next_agent,
                    next_depth,
                    deadline,
                    node_limit,
                )
                if value > best:
                    best = value
            return best

        probability = 1.0 / len(legal)
        expected_value = 0.0
        for action in legal:
            expected_value += probability * self._expectimax(
                state.generateSuccessor(agent_index, action),
                next_agent,
                next_depth,
                deadline,
                node_limit,
            )
        return expected_value


__all__ = [
    "E2TimedFSMExpectimaxAgent",
    "SearchTimeout",
    "E2T_DEADLINE_S",
    "E2T_NODE_BUDGET",
    "E2T_MAX_DEPTH",
    "E2T_CLOCK_POLL_MASK",
]
