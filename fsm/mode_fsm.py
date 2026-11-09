from enum import IntEnum
from evaluator.maze_distance import get_maze_distance_cache

class PacmanMode(IntEnum):
    EAT_PELLETS = 0
    FLEE_GHOST = 1
    CHASE_GHOST = 2
    RAID_POWER = 3


class ModeFSM:
    __slots__ = ('dist_cache', 'threat_radius', 'raid_radius', 'chase_radius', 'mode_counts')

    def __init__(self, threat_radius: int = 3, raid_radius: int = 5, chase_radius: int = 6):
        self.dist_cache = None
        self.threat_radius = threat_radius
        self.raid_radius = raid_radius
        self.chase_radius = chase_radius
        self.mode_counts = {m: 0 for m in PacmanMode}

    def bind_state(self, state):
        self.dist_cache = get_maze_distance_cache(state)
        self.mode_counts = {m: 0 for m in PacmanMode}

    def determine_mode(self, state) -> PacmanMode:
        if self.dist_cache is None:
            self.bind_state(state)

        pac_pos = state.getPacmanPosition()
        ghosts = state.getGhostStates()
        capsules = state.getCapsules()

        min_active_dist = 999
        min_scared_dist = 999

        for g in ghosts:
            d = self.dist_cache.get_distance(pac_pos, g.getPosition())
            if g.scaredTimer > 2:
                if d < min_scared_dist:
                    min_scared_dist = d
            else:
                if d < min_active_dist:
                    min_active_dist = d

        # Aturan Transisi FSM
        if min_active_dist <= self.threat_radius:
            if capsules:
                min_cap = min(self.dist_cache.get_distance(pac_pos, c) for c in capsules)
                if min_cap <= 2 and min_cap < min_active_dist:
                    mode = PacmanMode.RAID_POWER
                else:
                    mode = PacmanMode.FLEE_GHOST
            else:
                mode = PacmanMode.FLEE_GHOST
        elif min_active_dist <= self.raid_radius and capsules:
            min_cap = min(self.dist_cache.get_distance(pac_pos, c) for c in capsules)
            mode = PacmanMode.RAID_POWER if min_cap <= 4 else PacmanMode.EAT_PELLETS
        elif min_scared_dist <= self.chase_radius:
            mode = PacmanMode.CHASE_GHOST
        else:
            mode = PacmanMode.EAT_PELLETS

        self.mode_counts[mode] += 1
        return mode

    def compute_soft_guidance(self, state, action: str, next_state, mode: PacmanMode) -> float:
        next_pos = next_state.getPacmanPosition()
        ghosts = next_state.getGhostStates()
        legal_next = [a for a in next_state.getLegalPacmanActions() if a != 'Stop']

        if mode == PacmanMode.FLEE_GHOST:
            active_dists = [
                self.dist_cache.get_distance(next_pos, g.getPosition())
                for g in ghosts if g.scaredTimer == 0
            ]
            min_d = min(active_dists) if active_dists else 10
            # Penalti jalan buntu (dead-end) saat dikejar & insentif menjauh
            dead_end_penalty = -40.0 if len(legal_next) <= 1 else 0.0
            return (min_d * 6.0) + dead_end_penalty

        if mode == PacmanMode.RAID_POWER:
            caps = state.getCapsules()
            if not caps:
                return 0.0
            min_cap_d = min(self.dist_cache.get_distance(next_pos, c) for c in caps)
            return -min_cap_d * 8.0

        if mode == PacmanMode.CHASE_GHOST:
            scared_dists = [
                self.dist_cache.get_distance(next_pos, g.getPosition())
                for g in ghosts if g.scaredTimer > 0
            ]
            if not scared_dists:
                return 0.0
            return -min(scared_dists) * 10.0

        # Mode EAT_PELLETS
        food_list = state.getFood().asList()
        if not food_list:
            return 0.0
        min_food_d = min(self.dist_cache.get_distance(next_pos, f) for f in food_list)
        return -min_food_d * 1.5