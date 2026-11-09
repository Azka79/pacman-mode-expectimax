import random
from evaluator.maze_distance import get_maze_distance_cache
from evaluator.manual_evaluator import ManualHeuristicEvaluator


class RandomAgent:  # B1
    def get_action(self, state):
        legal = [a for a in state.getLegalPacmanActions() if a != 'Stop']
        return random.choice(legal) if legal else 'Stop'


class GreedyAgent:  # B2 (1-step score lookahead with tie-breaking)
    def get_action(self, state):
        legal = [a for a in state.getLegalPacmanActions() if a != 'Stop']
        if not legal:
            return 'Stop'
        random.shuffle(legal)
        return max(legal, key=lambda a: state.generatePacmanSuccessor(a).getScore())


class ReflexAgent:  # B3 (1-step heuristic lookahead using BFS distance)
    __slots__ = ('evaluator',)

    def __init__(self):
        self.evaluator = ManualHeuristicEvaluator()

    def registerInitialState(self, state):
        self.evaluator.bind_state(state)

    def get_action(self, state):
        legal = [a for a in state.getLegalPacmanActions() if a != 'Stop']
        if not legal:
            return 'Stop'
        random.shuffle(legal)
        return max(legal, key=lambda a: self.evaluator.evaluate(state.generatePacmanSuccessor(a)))


class BehaviorTreeAgent:  # B4 (Hierarchical Selector-Sequence BT)
    __slots__ = ('dist_cache',)

    def __init__(self):
        self.dist_cache = None

    def registerInitialState(self, state):
        self.dist_cache = get_maze_distance_cache(state)

    def get_action(self, state):
        if self.dist_cache is None:
            self.registerInitialState(state)

        legal = [a for a in state.getLegalPacmanActions() if a != 'Stop']
        if not legal:
            return 'Stop'

        pac_pos = state.getPacmanPosition()
        ghosts = state.getGhostStates()

        # Branch 1: Evade Active Ghost (jika jarak BFS <= 3)
        active_ghosts = [g for g in ghosts if g.scaredTimer == 0]
        if active_ghosts:
            min_active = min(self.dist_cache.get_distance(pac_pos, g.getPosition()) for g in active_ghosts)
            if min_active <= 3:
                return max(
                    legal,
                    key=lambda a: min(
                        self.dist_cache.get_distance(
                            state.generatePacmanSuccessor(a).getPacmanPosition(), g.getPosition()
                        ) for g in active_ghosts
                    )
                )

        # Branch 2: Chase Scared Ghost (jika scaredTimer > 2 dan jarak <= 6)
        scared_ghosts = [g for g in ghosts if g.scaredTimer > 2]
        if scared_ghosts:
            min_scared = min(self.dist_cache.get_distance(pac_pos, g.getPosition()) for g in scared_ghosts)
            if min_scared <= 6:
                return min(
                    legal,
                    key=lambda a: min(
                        self.dist_cache.get_distance(
                            state.generatePacmanSuccessor(a).getPacmanPosition(), g.getPosition()
                        ) for g in scared_ghosts
                    )
                )

        # Branch 3: Forage Nearest Pellet
        food_list = state.getFood().asList()
        if food_list:
            target_food = min(food_list, key=lambda f: self.dist_cache.get_distance(pac_pos, f))
            return min(
                legal,
                key=lambda a: self.dist_cache.get_distance(
                    state.generatePacmanSuccessor(a).getPacmanPosition(), target_food
                )
            )

        return random.choice(legal)


class FixedExpectimaxAgent:  # B5 & E1
    __slots__ = ('evaluator', 'depth')

    def __init__(self, evaluator=None, depth: int = 2):
        self.evaluator = evaluator if evaluator is not None else ManualHeuristicEvaluator()
        self.depth = depth

    def registerInitialState(self, state):
        if hasattr(self.evaluator, 'bind_state'):
            self.evaluator.bind_state(state)

    def get_action(self, state):
        legal = [a for a in state.getLegalPacmanActions() if a != 'Stop']
        if not legal:
            return 'Stop'
        return max(
            legal,
            key=lambda a: self._expectimax(state.generatePacmanSuccessor(a), 1, self.depth)
        )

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