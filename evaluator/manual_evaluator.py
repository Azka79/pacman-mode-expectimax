from evaluator.maze_distance import get_maze_distance_cache

class ManualHeuristicEvaluator:
    __slots__ = ('dist_cache',)

    def __init__(self, dist_cache=None):
        self.dist_cache = dist_cache

    def bind_state(self, state):
        if self.dist_cache is None:
            self.dist_cache = get_maze_distance_cache(state)

    def evaluate(self, state) -> float:
        if state.isWin():
            return 500.0 + state.getScore()
        if state.isLose():
            return -500.0 + state.getScore()

        if self.dist_cache is None:
            self.bind_state(state)

        pac_pos = state.getPacmanPosition()
        food_list = state.getFood().asList()
        ghost_states = state.getGhostStates()
        capsules = state.getCapsules()

        val = float(state.getScore())

        if food_list:
            min_food_dist = min(self.dist_cache.get_distance(pac_pos, f) for f in food_list)
            val -= 1.5 * min_food_dist
            val -= 4.0 * len(food_list)

        if capsules:
            min_cap_dist = min(self.dist_cache.get_distance(pac_pos, c) for c in capsules)
            val -= 2.0 * min_cap_dist
            val -= 20.0 * len(capsules)

        for g in ghost_states:
            g_dist = self.dist_cache.get_distance(pac_pos, g.getPosition())
            if g.scaredTimer > 0:
                val += 50.0 / (g_dist + 1.0)
            else:
                if g_dist <= 1:
                    val -= 400.0
                elif g_dist <= 3:
                    val -= 80.0 / g_dist

        return val