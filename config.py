REWARD_MATRIX = {
    "PELLET": 10.0,
    "GHOST_EATEN": 200.0,
    "WIN": 500.0,
    "LOSE": -500.0,
    "STEP": -1.0
}

TIME_BUDGET_MS = 40.0
INTERNAL_DEADLINE_S = 0.035  # 35 ms (5 ms buffer untuk Python overhead)
GAMMA = 0.99
EVAL_EPISODES = 250
LAYOUTS = ["smallClassic", "mediumClassic", "originalClassic"]