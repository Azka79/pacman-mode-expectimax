import numpy as np
from evaluator.maze_distance import get_maze_distance_cache

FEATURE_NAMES = [
    "bias_w0",
    "f1_min_active_ghost_dist",
    "f2_min_pellet_dist",
    "f3_min_scared_ghost_dist",
    "f4_remaining_pellets_ratio",
    "f5_legal_actions_ratio",
    "f6_remaining_capsules_ratio",
    "f7_max_scared_timer_ratio",
    "f8_dead_end_indicator"
]


class StateFeatureExtractor:
    __slots__ = ('dist_cache', 'max_dist', 'init_food', 'init_caps')

    def __init__(self):
        self.dist_cache = None
        self.max_dist = 1.0
        self.init_food = 1.0
        self.init_caps = 1.0

    def bind_state(self, state):
        self.dist_cache = get_maze_distance_cache(state)
        self.max_dist = float(self.dist_cache.width + self.dist_cache.height)
        self.init_food = float(max(1, state.getNumFood()))
        self.init_caps = float(max(1, len(state.getCapsules())))

    def extract(self, state) -> np.ndarray:
        if self.dist_cache is None:
            self.bind_state(state)

        pac_pos = state.getPacmanPosition()
        ghosts = state.getGhostStates()
        inv_max_dist = 1.0 / self.max_dist

        min_active = 999
        min_scared = 999
        max_scared_timer = 0

        for g in ghosts:
            d = self.dist_cache.get_distance(pac_pos, g.getPosition())
            st = g.scaredTimer
            if st > 0:
                if d < min_scared:
                    min_scared = d
                if st > max_scared_timer:
                    max_scared_timer = st
            else:
                if d < min_active:
                    min_active = d

        f1 = (min_active * inv_max_dist) if min_active < 999 else 1.0

        food_list = state.getFood().asList()
        if food_list:
            min_f = min(self.dist_cache.get_distance(pac_pos, fd) for fd in food_list)
            f2 = min_f * inv_max_dist
        else:
            f2 = 0.0

        f3 = (min_scared * inv_max_dist) if min_scared < 999 else 1.0
        f4 = state.getNumFood() / self.init_food

        legal_count = sum(1 for a in state.getLegalPacmanActions() if a != 'Stop')
        f5 = legal_count * 0.25
        f6 = len(state.getCapsules()) / self.init_caps
        f7 = max_scared_timer * 0.025  # 1 / 40.0
        f8 = 1.0 if legal_count <= 1 else 0.0

        return np.array([1.0, f1, f2, f3, f4, f5, f6, f7, f8], dtype=np.float32)