import time
from evaluator.maze_distance import get_maze_distance_cache
from evaluator.manual_evaluator import ManualHeuristicEvaluator
from fsm.mode_fsm import ModeFSM, PacmanMode

try:
    from laya import Router
except ImportError:
    Router = None

# Singleton instance agar Router(preload=True) hanya dimuat 1 kali ke RAM/VRAM
_GLOBAL_LAYA_ROUTER = None
_GLOBAL_LAYA_MODE_CACHE = {}

def get_laya_router():
    global _GLOBAL_LAYA_ROUTER
    if _GLOBAL_LAYA_ROUTER is None:
        if Router is None:
            raise ImportError("Package 'laya' belum terinstal. Jalankan: pip install laya")
        _GLOBAL_LAYA_ROUTER = Router(preload=True)
    return _GLOBAL_LAYA_ROUTER


class LayaDirectActionAgent:
    """Baseline Laya AI Murni: Menggunakan laya.Router untuk memilih aksi legal
    secara langsung + evaluasi bahaya ('noul') dari kondisi sekitar Pac-Man.
    """
    __slots__ = ("dist_cache", "router", "cache", "noul_danger_flags")

    def __init__(self):
        self.dist_cache = None
        self.router = get_laya_router()
        self.cache = {}
        self.noul_danger_flags = 0

    def registerInitialState(self, state):
        self.dist_cache = get_maze_distance_cache(state)

    def _build_state_summary(self, state, legal_actions: list) -> tuple:
        px, py = state.getPacmanPosition()
        dist_row = self.dist_cache.grid[int(px), int(py)]
        food_data = state.getFood().data
        food_list = state.getFood().asList()
        capsules = state.getCapsules()
        ghosts = state.getGhostStates()

        # Ringkas konsekuensi tiap aksi legal menggunakan jarak BFS O(1)
        action_Report = []
        sig_parts = []
        for a in legal_actions:
            succ = state.generatePacmanSuccessor(a)
            nx, ny = succ.getPacmanPosition()
            succ_dist = self.dist_cache.grid[int(nx), int(ny)]

            # Jarak ke hantu aktif & scared dari posisi setelah melangkah
            active_d = min(
                (int(succ_dist[int(g.getPosition()[0]), int(g.getPosition()[1])])
                 for g in ghosts if g.scaredTimer == 0),
                default=99
            )
            scared_d = min(
                (int(succ_dist[int(g.getPosition()[0]), int(g.getPosition()[1])])
                 for g in ghosts if g.scaredTimer > 1),
                default=99
            )
            food_d = min(
                (int(succ_dist[fx, fy]) for fx, fy in food_list if food_data[fx][fy]),
                default=0
            ) if food_list else 0
            cap_d = min(
                (int(succ_dist[int(cx), int(cy)]) for cx, cy in capsules),
                default=99
            ) if capsules else 99
            ate_food = succ.getNumFood() < state.getNumFood()

            # Quantize untuk cache key agar inferensi berulang jauh lebih cepat
            sig_parts.append((a, min(active_d, 8), min(scared_d, 8), min(food_d, 10), ate_food))
            action_Report.append(
                f"Move {a}: active_ghost_dist={active_d}, scared_ghost_dist={scared_d}, "
                f"nearest_pellet_dist={food_d}, capsule_dist={cap_d}, eats_pellet_now={ate_food}."
            )

        body_text = (
            f"Pac-Man tactical state. Remaining pellets: {state.getNumFood()}. "
            + " ".join(action_Report)
        )
        return tuple(sig_parts), {"body": body_text}

    def get_action(self, state):
        legal = [a for a in state.getLegalPacmanActions() if a != "Stop"]
        if not legal:
            return "Stop"
        if len(legal) == 1:
            return legal[0]

        if self.dist_cache is None:
            self.registerInitialState(state)

        sig_key, laya_state = self._build_state_summary(state, legal)
        if sig_key in self.cache:
            return self.cache[sig_key]

        # Skema dinamis mengikuti aksi yang legal di persimpangan saat ini
        criteria_map = {
            a: f"Choose {a} if it maximizes survival from active ghosts while collecting pellets or chasing scared ghosts"
            for a in legal
        }
        questions = {
            "selected_move": {
                "type": "choice",
                "instructions": (
                    "Which move should Pac-Man take next? Prioritize avoiding active ghosts "
                    "(active_ghost_dist <= 2 is lethal), then eating scared ghosts or pellets."
                ),
                "criteria": criteria_map,
            },
            "imminent_danger": {
                "type": "noul",
                "instructions": "Is an active ghost dangerously close (active_ghost_dist <= 3)?",
            },
        }

        result = self.router.predict(laya_state, questions)

        # Ekstrak jawaban dari output dict Laya Router secara aman
        chosen = result.get("selected_move") if isinstance(result, dict) else None
        if isinstance(chosen, dict):
            chosen = chosen.get("choice") or chosen.get("value") or chosen.get("answer")

        if chosen not in legal:
            # Fallback aman jika format output berbeda
            chosen = legal[0]

        if isinstance(result, dict) and result.get("imminent_danger"):
            self.noul_danger_flags += 1

        self.cache[sig_key] = chosen
        return chosen


class LayaHybridExpectimaxAgent:
    """Hybrid Laya-FSM + Expectimax dengan Global Semantic Cache agar GUI mulus."""
    __slots__ = ("dist_cache", "router", "fsm_helper", "evaluator", "depth", "mode_cache")

    def __init__(self, depth: int = 2):
        self.dist_cache = None
        self.router = get_laya_router()
        self.fsm_helper = ModeFSM()
        self.evaluator = ManualHeuristicEvaluator()
        self.depth = depth
        # Gunakan cache global lintas episode/layout
        self.mode_cache = _GLOBAL_LAYA_MODE_CACHE

    def registerInitialState(self, state):
        self.dist_cache = get_maze_distance_cache(state)
        self.fsm_helper.bind_state(state)
        self.evaluator.bind_state(state)

    def _query_laya_mode(self, state) -> PacmanMode:
        px, py = state.getPacmanPosition()
        dist_row = self.dist_cache.grid[int(px), int(py)]
        ghosts = state.getGhostStates()
        capsules = state.getCapsules()

        min_active = min(
            (int(dist_row[int(g.getPosition()[0]), int(g.getPosition()[1])])
             for g in ghosts if g.scaredTimer <= 2),
            default=99
        )
        min_scared = min(
            (int(dist_row[int(g.getPosition()[0]), int(g.getPosition()[1])])
             for g in ghosts if g.scaredTimer > 2),
            default=99
        )
        min_cap = min(
            (int(dist_row[int(cx), int(cy)]) for cx, cy in capsules),
            default=99
        ) if capsules else 99

        # Bucket semantik sesuai ambang taktis (hanya ada maksimal 3 x 2 x 3 = 18 kemungkinan!)
        act_bucket = 2 if min_active <= 3 else (5 if min_active <= 5 else 10)
        sc_bucket = 3 if min_scared <= 6 else 15
        cap_bucket = 2 if min_cap <= 3 else (4 if min_cap <= 5 else 15)

        cache_key = (act_bucket, sc_bucket, cap_bucket)
        if cache_key in self.mode_cache:
            return self.mode_cache[cache_key]

        laya_state = {
            "body": (
                f"Nearest active ghost distance is {act_bucket} steps. "
                f"Nearest scared ghost distance is {sc_bucket} steps. "
                f"Nearest power capsule distance is {cap_bucket} steps "
                f"(capsules available: {len(capsules) > 0})."
            )
        }
        questions = {
            "strategy_mode": {
                "type": "choice",
                "instructions": "Which tactical mode should Pac-Man activate?",
                "criteria": {
                    "EAT_PELLETS": "No immediate threat (active ghost > 3 steps away) and no close scared ghost",
                    "FLEE_GHOST": "Active ghost is very close (<= 3 steps) and no capsule is immediately reachable",
                    "RAID_POWER": "Active ghost is approaching (<= 5 steps) and a power capsule is close (<= 3 steps)",
                    "CHASE_GHOST": "A scared ghost is nearby (<= 6 steps) and safe to hunt for +200 points",
                },
            },
            "emergency_evasion": {
                "type": "noul",
                "instructions": "Is Pac-Man under immediate life-threatening danger from an active ghost?",
            },
        }

        res = self.router.predict(laya_state, questions)
        raw_mode = res.get("strategy_mode") if isinstance(res, dict) else "EAT_PELLETS"
        if isinstance(raw_mode, dict):
            raw_mode = raw_mode.get("choice") or raw_mode.get("value") or "EAT_PELLETS"

        mode_map = {
            "EAT_PELLETS": PacmanMode.EAT_PELLETS,
            "FLEE_GHOST": PacmanMode.FLEE_GHOST,
            "RAID_POWER": PacmanMode.RAID_POWER,
            "CHASE_GHOST": PacmanMode.CHASE_GHOST,
        }
        mode = mode_map.get(str(raw_mode), PacmanMode.EAT_PELLETS)
        self.mode_cache[cache_key] = mode
        return mode

    def get_action(self, state):
        legal = [a for a in state.getLegalPacmanActions() if a != "Stop"]
        if not legal:
            return "Stop"
        if len(legal) == 1:
            return legal[0]

        if self.dist_cache is None:
            self.registerInitialState(state)

        mode = self._query_laya_mode(state)

        candidates = []
        for a in legal:
            succ = state.generatePacmanSuccessor(a)
            bonus = self.fsm_helper.compute_soft_guidance(state, a, succ, mode)
            candidates.append((bonus, a, succ))
        candidates.sort(key=lambda item: item[0], reverse=True)

        best_val = float("-inf")
        best_act = candidates[0][1]
        for bonus, a, succ in candidates:
            val = self._expectimax(succ, 1, self.depth) + bonus
            if val > best_val:
                best_val = val
                best_act = a
        return best_act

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
            valid = [a for a in legal if a != "Stop"]
            return max(
                (self._expectimax(state.generateSuccessor(0, a), next_agent, next_depth) for a in valid),
                default=self.evaluator.evaluate(state)
            )
        prob = 1.0 / len(legal)
        return sum(prob * self._expectimax(state.generateSuccessor(agent_idx, a), next_agent, next_depth) for a in legal)