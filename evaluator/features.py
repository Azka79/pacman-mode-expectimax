import numpy as np
from evaluator.maze_distance import get_maze_distance_cache

FEATURE_NAMES = [
    "bias_w0",
    "f1_active_ghost_danger",
    "f2_nearest_pellet_proximity",
    "f3_scared_ghost_proximity",
    "f4_eaten_pellets_progress",
    "f5_legal_actions_ratio",
    "f6_capsule_proximity",
    "f7_max_scared_timer_ratio",
    "f8_dead_end_trap_risk"
]


class StateFeatureExtractor:
    __slots__ = ('dist_cache', 'init_food', 'init_caps')

    def __init__(self):
        self.dist_cache = None
        self.init_food = 1.0
        self.init_caps = 1.0

    def bind_state(self, state):
        self.dist_cache = get_maze_distance_cache(state)
        self.init_food = float(max(1, state.getNumFood()))
        self.init_caps = float(max(1, len(state.getCapsules())))

    def extract(self, state) -> np.ndarray:
        if self.dist_cache is None:
            self.bind_state(state)

        pac_pos = state.getPacmanPosition()
        ghosts = state.getGhostStates()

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

        # f1: Potensial bahaya hantu aktif (non-linear inverse distance)
        if min_active <= 1:
            f1 = 1.0
        elif min_active <= 5:
            f1 = 1.0 / float(min_active)
        else:
            f1 = 0.0

        # f2: Kedekatan ke pellet terdekat (1 / (d + 1))
        food_list = state.getFood().asList()
        if food_list:
            min_f = min(self.dist_cache.get_distance(pac_pos, fd) for fd in food_list)
            f2 = 1.0 / (float(min_f) + 1.0)
        else:
            f2 = 1.0

        # f3: Kedekatan ke hantu scared
        f3 = (1.0 / (float(min_scared) + 1.0)) if (min_scared < 999 and max_scared_timer > 1) else 0.0

        # f4: Rasio progres pellet yang sudah dimakan [0 -> 1]
        f4 = 1.0 - (float(state.getNumFood()) / self.init_food)

        # f5: Mobilitas (jumlah aksi legal)
        legal_count = sum(1 for a in state.getLegalPacmanActions() if a != 'Stop')
        f5 = legal_count * 0.25

        # f6: Kedekatan ke kapsul saat ada kapsul tersedia
        capsules = state.getCapsules()
        if capsules:
            min_c = min(self.dist_cache.get_distance(pac_pos, c) for c in capsules)
            f6 = 1.0 / (float(min_c) + 1.0)
        else:
            f6 = 0.0

        # f7: Sisa waktu scared
        f7 = max_scared_timer * 0.025

        # f8: Risiko terjebak di jalan buntu saat ada hantu aktif di sekitar (d <= 5)
        f8 = 1.0 if (legal_count <= 1 and min_active <= 5) else 0.0

        return np.array([1.0, f1, f2, f3, f4, f5, f6, f7, f8], dtype=np.float32)