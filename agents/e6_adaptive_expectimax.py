"""E6: FSM-guided adaptive Expectimax with the proven manual evaluator.

The agent keeps E2's FSM soft-guidance and manual leaf evaluator, while
adding iterative deepening under the configured internal time deadline.
"""

import time

from config import INTERNAL_DEADLINE_S
from evaluator.manual_evaluator import ManualHeuristicEvaluator
from evaluator.maze_distance import get_maze_distance_cache
from fsm.mode_fsm import ModeFSM


class SearchTimeout(Exception):
    """Raised when the current iterative-deepening pass exceeds its deadline."""


class E6AdaptiveExpectimaxAgent:
    __slots__ = (
        "evaluator",
        "fsm",
        "max_depth",
        "internal_deadline_s",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
    )

    def __init__(self, evaluator=None, max_depth: int = 6, internal_deadline_s: float = 0.030):
        # E2's evaluator is deliberately retained; learned weights are not used.
        self.evaluator = evaluator if evaluator is not None else ManualHeuristicEvaluator()
        self.fsm = ModeFSM()
        self.max_depth = max(1, int(max_depth))
        # A 30 ms internal target leaves 10 ms for wrapper/runtime overhead.
        self.internal_deadline_s = min(float(internal_deadline_s), INTERNAL_DEADLINE_S)
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

    def registerInitialState(self, state):
        get_maze_distance_cache(state)
        if hasattr(self.evaluator, "bind_state"):
            self.evaluator.bind_state(state)
        self.fsm.bind_state(state)

    def get_action(self, state):
        start = time.perf_counter()
        deadline = start + self.internal_deadline_s
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False

        legal = [a for a in state.getLegalPacmanActions() if a != "Stop"]
        if not legal:
            return "Stop"
        if len(legal) == 1:
            return legal[0]

        mode = self.fsm.determine_mode(state)

        # Match E2's root candidates and FSM guidance before searching.
        candidates = []
        for action in legal:
            successor = state.generatePacmanSuccessor(action)
            bonus = self.fsm.compute_soft_guidance(state, action, successor, mode)
            candidates.append((bonus, action, successor))
        candidates.sort(key=lambda item: item[0], reverse=True)

        # Safe fallback if the first iteration cannot finish in time.
        best_action = candidates[0][1]

        for depth in range(1, self.max_depth + 1):
            try:
                iteration_action = self._search_root_at_depth(
                    candidates, depth, deadline
                )
            except SearchTimeout:
                self.timed_out = True
                break

            # Commit only a fully completed iteration.
            best_action = iteration_action
            self.last_completed_depth = depth

        return best_action

    @staticmethod
    def _check_deadline(deadline):
        if time.perf_counter() >= deadline:
            raise SearchTimeout

    def _search_root_at_depth(self, candidates, depth, deadline):
        best_value = float("-inf")
        best_action = candidates[0][1]

        for guidance_bonus, action, successor in candidates:
            self._check_deadline(deadline)
            value = self._expectimax(successor, 1, depth, deadline)
            value += guidance_bonus
            if value > best_value:
                best_value = value
                best_action = action

        return best_action

    def _expectimax(self, state, agent_index, depth, deadline):
        self._check_deadline(deadline)
        self.nodes_expanded += 1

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
                self._check_deadline(deadline)
                value = self._expectimax(
                    state.generateSuccessor(0, action),
                    next_agent,
                    next_depth,
                    deadline,
                )
                if value > best:
                    best = value
            return best

        # Berkeley RandomGhost chooses uniformly among its legal actions.
        probability = 1.0 / len(legal)
        expected_value = 0.0
        for action in legal:
            self._check_deadline(deadline)
            expected_value += probability * self._expectimax(
                state.generateSuccessor(agent_index, action),
                next_agent,
                next_depth,
                deadline,
            )
        return expected_value
