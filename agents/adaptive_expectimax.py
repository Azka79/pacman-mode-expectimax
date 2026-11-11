"""Main Contributions: Mode-Guided Real-Time Adaptive Expectimax Agents (E3 & E4).

Progression from Fixed-Depth Baseline (E1 -> E2 -> E3 -> E4):
- E1: Fixed-Depth Expectimax (d=2) without FSM.
- E2: Fixed-Depth Expectimax (d=2) with 4-State ModeFSM Soft-Guidance.
- E3 (formerly E6): ModeFSM + Iterative Deepening Adaptive Expectimax (25 ms budget).
- E4 (formerly E7): ModeFSM + Fast O(1) 2D-Slice Evaluation + Topology-Bounded Adaptive Expectimax.
"""

import time
from config import INTERNAL_DEADLINE_S
from evaluator.manual_evaluator import ManualHeuristicEvaluator
from evaluator.maze_distance import get_maze_distance_cache
from fsm.mode_fsm import ModeFSM


class SearchTimeout(Exception):
    """Raised when the current iterative-deepening pass exceeds its deadline."""


class E3AdaptiveExpectimaxAgent:
    """E3 (Main Contribution 1): FSM-guided real-time adaptive Expectimax."""
    __slots__ = (
        "evaluator",
        "fsm",
        "max_depth",
        "internal_deadline_s",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
    )

    def __init__(self, evaluator=None, max_depth: int = 6, internal_deadline_s: float = 0.025):
        self.evaluator = evaluator if evaluator is not None else ManualHeuristicEvaluator()
        self.fsm = ModeFSM()
        self.max_depth = max(1, int(max_depth))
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

        candidates = []
        for action in legal:
            successor = state.generatePacmanSuccessor(action)
            bonus = self.fsm.compute_soft_guidance(state, action, successor, mode)
            candidates.append((bonus, action, successor))
        candidates.sort(key=lambda item: item[0], reverse=True)

        best_action = candidates[0][1]

        for depth in range(1, self.max_depth + 1):
            try:
                iteration_action = self._search_root_at_depth(candidates, depth, deadline)
            except SearchTimeout:
                self.timed_out = True
                break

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


class E4FastBoundedExpectimaxAgent:
    """E4 (Main Contribution 2): FSM + Fast O(1) Slice Manual Heuristic + 
    Topology-Bounded Adaptive Expectimax (d <= 3 on compact mazes, d <= 4 on large mazes).
    """
    __slots__ = (
        "fsm",
        "dist_cache",
        "max_depth",
        "internal_deadline_s",
        "last_completed_depth",
        "nodes_expanded",
        "timed_out",
        "effective_max_depth",
    )

    def __init__(self, max_depth: int = 6, internal_deadline_s: float = 0.0248):
        self.fsm = ModeFSM()
        self.dist_cache = None
        self.max_depth = max(1, int(max_depth))
        self.internal_deadline_s = min(float(internal_deadline_s), INTERNAL_DEADLINE_S)
        self.last_completed_depth = 0
        self.nodes_expanded = 0
        self.timed_out = False
        self.effective_max_depth = self.max_depth

    def registerInitialState(self, state):
        self.dist_cache = get_maze_distance_cache(state)
        self.fsm.bind_state(state)
        if self.dist_cache.height <= 8:
            self.effective_max_depth = min(self.max_depth, 3)
        else:
            self.effective_max_depth = min(self.max_depth, 4)

    def _fast_manual_evaluate(self, state, root_food_coords) -> float:
        if state.isWin():
            return 500.0 + state.getScore()
        if state.isLose():
            return -500.0 + state.getScore()

        px, py = state.getPacmanPosition()
        dist_row = self.dist_cache.grid[int(px), int(py)]

        val = float(state.getScore())
        num_food = state.getNumFood()

        if num_food > 0 and root_food_coords:
            food_data = state.getFood().data
            min_f = min(
                (int(dist_row[fx, fy]) for fx, fy in root_food_coords if food_data[fx][fy]),
                default=0
            )
            val -= 1.5 * min_f
            val -= 4.0 * num_food

        capsules = state.getCapsules()
        if capsules:
            min_c = min(int(dist_row[int(cx), int(cy)]) for cx, cy in capsules)
            val -= 2.0 * min_c
            val -= 20.0 * len(capsules)

        for g in state.getGhostStates():
            gx, gy = g.getPosition()
            g_dist = int(dist_row[int(gx), int(gy)])
            if g.scaredTimer > 0:
                val += 50.0 / (g_dist + 1.0)
            else:
                if g_dist <= 1:
                    val -= 400.0
                elif g_dist <= 3:
                    val -= 80.0 / g_dist

        return val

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

        if self.dist_cache is None:
            self.registerInitialState(state)

        mode = self.fsm.determine_mode(state)
        root_food_coords = state.getFood().asList()

        candidates = []
        for action in legal:
            successor = state.generatePacmanSuccessor(action)
            bonus = self.fsm.compute_soft_guidance(state, action, successor, mode)
            candidates.append((bonus, action, successor))
        candidates.sort(key=lambda item: item[0], reverse=True)

        best_action = candidates[0][1]

        for depth in range(1, self.effective_max_depth + 1):
            try:
                iteration_action = self._search_root_at_depth(
                    candidates, depth, deadline, root_food_coords
                )
            except SearchTimeout:
                self.timed_out = True
                break

            best_action = iteration_action
            self.last_completed_depth = depth

        return best_action

    @staticmethod
    def _check_deadline(deadline):
        if time.perf_counter() >= deadline:
            raise SearchTimeout

    def _search_root_at_depth(self, candidates, depth, deadline, root_food_coords):
        best_value = float("-inf")
        best_action = candidates[0][1]

        for guidance_bonus, action, successor in candidates:
            self._check_deadline(deadline)
            value = self._expectimax(successor, 1, depth, deadline, root_food_coords)
            value += guidance_bonus
            if value > best_value:
                best_value = value
                best_action = action

        return best_action

    def _expectimax(self, state, agent_index, depth, deadline, root_food_coords):
        self._check_deadline(deadline)
        self.nodes_expanded += 1

        if state.isWin() or state.isLose() or depth == 0:
            return self._fast_manual_evaluate(state, root_food_coords)

        num_agents = state.getNumAgents()
        next_agent = (agent_index + 1) % num_agents
        next_depth = depth - 1 if next_agent == 0 else depth
        legal = state.getLegalActions(agent_index)
        if not legal:
            return self._fast_manual_evaluate(state, root_food_coords)

        if agent_index == 0:
            actions = [a for a in legal if a != "Stop"]
            if not actions:
                return self._fast_manual_evaluate(state, root_food_coords)

            best = float("-inf")
            for action in actions:
                self._check_deadline(deadline)
                value = self._expectimax(
                    state.generateSuccessor(0, action),
                    next_agent,
                    next_depth,
                    deadline,
                    root_food_coords,
                )
                if value > best:
                    best = value
            return best

        probability = 1.0 / len(legal)
        expected_value = 0.0
        for action in legal:
            self._check_deadline(deadline)
            expected_value += probability * self._expectimax(
                state.generateSuccessor(agent_index, action),
                next_agent,
                next_depth,
                deadline,
                root_food_coords,
            )
        return expected_value


# Backward-compatibility aliases
E6AdaptiveExpectimaxAgent = E3AdaptiveExpectimaxAgent
E7FastAdaptiveExpectimaxAgent = E4FastBoundedExpectimaxAgent