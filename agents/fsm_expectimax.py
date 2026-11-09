from fsm.mode_fsm import ModeFSM
from evaluator.manual_evaluator import ManualHeuristicEvaluator
from evaluator.maze_distance import get_maze_distance_cache


class FSMGuidedExpectimaxAgent:  # P1 / E2 (jika use_fsm=True), E1 (jika use_fsm=False)
    __slots__ = ('evaluator', 'fsm', 'depth', 'use_fsm')

    def __init__(self, evaluator=None, depth: int = 2, use_fsm: bool = True):
        self.evaluator = evaluator if evaluator is not None else ManualHeuristicEvaluator()
        self.fsm = ModeFSM()
        self.depth = depth
        self.use_fsm = use_fsm

    def registerInitialState(self, state):
        get_maze_distance_cache(state)
        if hasattr(self.evaluator, 'bind_state'):
            self.evaluator.bind_state(state)
        if self.use_fsm:
            self.fsm.bind_state(state)

    def get_action(self, state):
        legal = [a for a in state.getLegalPacmanActions() if a != 'Stop']
        if not legal:
            return 'Stop'
        if len(legal) == 1:
            return legal[0]

        mode = self.fsm.determine_mode(state) if self.use_fsm else None

        # Hitung successor di root dan urutkan berdasarkan Soft Guidance
        candidates = []
        for a in legal:
            succ = state.generatePacmanSuccessor(a)
            bonus = self.fsm.compute_soft_guidance(state, a, succ, mode) if self.use_fsm else 0.0
            candidates.append((bonus, a, succ))

        if self.use_fsm:
            candidates.sort(key=lambda item: item[0], reverse=True)

        best_val = -float('inf')
        best_action = candidates[0][1]

        for bonus, a, succ in candidates:
            exp_val = self._expectimax(succ, 1, self.depth)
            total_val = exp_val + bonus
            if total_val > best_val:
                best_val = total_val
                best_action = a

        return best_action

    def _expectimax(self, state, agent_idx: int, depth: int) -> float:
        if state.isWin() or state.isLose() or depth == 0:
            return self.evaluator.evaluate(state)

        num_agents = state.getNumAgents()
        next_agent = (agent_idx + 1) % num_agents
        next_depth = depth - 1 if next_agent == 0 else depth
        legal = state.getLegalActions(agent_idx)
        if not legal:
            return self.evaluator.evaluate(state)

        if agent_idx == 0:
            valid = [a for a in legal if a != 'Stop']
            if not valid:
                return self.evaluator.evaluate(state)
            return max(
                self._expectimax(state.generateSuccessor(0, a), next_agent, next_depth)
                for a in valid
            )
        else:
            prob = 1.0 / len(legal)
            return sum(
                prob * self._expectimax(state.generateSuccessor(agent_idx, a), next_agent, next_depth)
                for a in legal
            )