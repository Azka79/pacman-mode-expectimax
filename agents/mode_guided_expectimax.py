import time
from fsm.mode_fsm import ModeFSM
from evaluator.manual_evaluator import ManualHeuristicEvaluator
from evaluator.train_linear import LearnedLinearEvaluator
from evaluator.maze_distance import get_maze_distance_cache
from config import INTERNAL_DEADLINE_S


class SearchTimeout(Exception):
    pass


class ModeGuidedAdaptiveExpectimaxAgent:  # P3 / E5 (Metode Final yang Diusulkan)
    __slots__ = ('evaluator', 'fsm', 'use_fsm', 'adaptive', 'fixed_depth', 'max_depth')

    def __init__(self, evaluator=None, use_fsm: bool = True, 
                 adaptive: bool = True, fixed_depth: int = 2, max_depth: int = 6):
        self.evaluator = evaluator if evaluator is not None else LearnedLinearEvaluator()
        self.fsm = ModeFSM()
        self.use_fsm = use_fsm
        self.adaptive = adaptive
        self.fixed_depth = fixed_depth
        self.max_depth = max_depth

    def registerInitialState(self, state):
        get_maze_distance_cache(state)
        if hasattr(self.evaluator, 'bind_state'):
            self.evaluator.bind_state(state)
        if self.use_fsm:
            self.fsm.bind_state(state)

    def get_action(self, state):
        t_start = time.perf_counter()
        deadline = t_start + INTERNAL_DEADLINE_S

        legal = [a for a in state.getLegalPacmanActions() if a != 'Stop']
        if not legal:
            return 'Stop'
        if len(legal) == 1:
            return legal[0]

        mode = self.fsm.determine_mode(state) if self.use_fsm else None

        # Bangun list kandidat aksi di root
        candidates = []
        for a in legal:
            succ = state.generatePacmanSuccessor(a)
            guidance_bonus = self.fsm.compute_soft_guidance(state, a, succ, mode) if self.use_fsm else 0.0
            candidates.append((guidance_bonus, a, succ))

        # Soft guidance sorting: urutkan dari bonus tertinggi ke terendah
        if self.use_fsm:
            candidates.sort(key=lambda item: item[0], reverse=True)

        ordered_actions = [item[1] for item in candidates]
        best_action = ordered_actions[0]

        # Jika tidak adaptive (Fixed Depth murni)
        if not self.adaptive:
            return self._search_root_at_depth(state, candidates, mode, self.fixed_depth, float('inf'))

        # Adaptive Iterative Deepening dengan Hard Time Cutoff
        for d in range(1, self.max_depth + 1):
            try:
                best_action = self._search_root_at_depth(state, candidates, mode, d, deadline)
            except SearchTimeout:
                # Jika waktu habis di tengah kedalaman d, keluar dan gunakan hasil d-1 terbaik
                break

        return best_action

    def _search_root_at_depth(self, state, candidates: list, mode, depth: int, deadline: float) -> str:
        best_val = -float('inf')
        best_act = candidates[0][1]

        for guidance_bonus, a, succ in candidates:
            if time.perf_counter() >= deadline:
                raise SearchTimeout()
            
            val = self._expectimax(succ, 1, depth, deadline)
            total_val = val + guidance_bonus

            if total_val > best_val:
                best_val = total_val
                best_act = a

        return best_act

    def _expectimax(self, state, agent_idx: int, depth: int, deadline: float) -> float:
        if time.perf_counter() >= deadline:
            raise SearchTimeout()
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
            best = -float('inf')
            for a in valid:
                val = self._expectimax(state.generateSuccessor(0, a), next_agent, next_depth, deadline)
                if val > best:
                    best = val
            return best
        else:
            prob = 1.0 / len(legal)
            total = 0.0
            for a in legal:
                total += prob * self._expectimax(
                    state.generateSuccessor(agent_idx, a), next_agent, next_depth, deadline
                )
            return total