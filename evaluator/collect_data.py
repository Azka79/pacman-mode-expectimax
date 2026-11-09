import sys
import random
import numpy as np
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
sys.path.insert(0, str(ENGINE_DIR))

import pacman as berkeley_pacman
import ghostAgents
import textDisplay
from experiments.runner import load_berkeley_layout
from evaluator.features import StateFeatureExtractor
from agents.baselines import RandomAgent, ReflexAgent, BehaviorTreeAgent, FixedExpectimaxAgent

HORIZON = 15
LOCAL_GAMMA = 0.85


class EpsilonMixedAgent:
    __slots__ = ('base_agent', 'epsilon')

    def __init__(self, base_agent, epsilon: float = 0.15):
        self.base_agent = base_agent
        self.epsilon = epsilon

    def registerInitialState(self, state):
        if hasattr(self.base_agent, 'registerInitialState'):
            self.base_agent.registerInitialState(state)

    def get_action(self, state):
        legal = [a for a in state.getLegalPacmanActions() if a != 'Stop']
        if not legal:
            return 'Stop'
        if random.random() < self.epsilon:
            return random.choice(legal)
        return self.base_agent.get_action(state)


class TrajectoryCollectorAgent:
    __slots__ = ('base_agent', 'extractor', 'features_buf', 'scores_buf')

    def __init__(self, base_agent, extractor: StateFeatureExtractor):
        self.base_agent = base_agent
        self.extractor = extractor
        self.features_buf = []
        self.scores_buf = []

    def registerInitialState(self, state):
        self.features_buf.clear()
        self.scores_buf.clear()
        self.extractor.bind_state(state)
        if hasattr(self.base_agent, 'registerInitialState'):
            self.base_agent.registerInitialState(state)

    def getAction(self, state):
        feat = self.extractor.extract(state)
        self.features_buf.append(feat)
        self.scores_buf.append(float(state.getScore()))
        if hasattr(self.base_agent, 'get_action'):
            return self.base_agent.get_action(state)
        return self.base_agent.getAction(state)


def compute_truncated_mc_returns(features_arr: np.ndarray, scores: list, 
                                 final_score: float, is_win: bool) -> np.ndarray:
    T = len(scores)
    if T == 0:
        return np.empty((0,), dtype=np.float32)

    step_rewards = np.empty(T, dtype=np.float32)
    for t in range(T - 1):
        # Shaping potensial lokal (perubahan kedekatan ke pellet & progres)
        shaping = (
            15.0 * (features_arr[t + 1, 2] - features_arr[t, 2])
            + 25.0 * (features_arr[t + 1, 3] - features_arr[t, 3])
            - 40.0 * (features_arr[t + 1, 1] - features_arr[t, 1])
        )
        step_rewards[t] = (scores[t + 1] - scores[t]) + shaping

    step_rewards[T - 1] = final_score - scores[T - 1]

    G = np.empty(T, dtype=np.float32)
    for t in range(T):
        end_idx = min(T, t + HORIZON)
        acc = 0.0
        discount = 1.0
        for k in range(t, end_idx):
            acc += discount * step_rewards[k]
            discount *= LOCAL_GAMMA
        # Tambahkan struktur potensial state saat ini agar konsisten di leaf node
        state_potential = (
            -180.0 * features_arr[t, 1]   # Hindari bahaya hantu aktif
            + 45.0 * features_arr[t, 2]   # Dekati pellet terdekat
            + 90.0 * features_arr[t, 3]   # Kejar scared ghost
            + 80.0 * features_arr[t, 4]   # Progres makan pellet
            + 20.0 * features_arr[t, 6]   # Dekati kapsul
            - 120.0 * features_arr[t, 8]  # Hindari dead-end saat dikejar
        )
        G[t] = (0.5 * acc) + state_potential

    return G


def collect_split_data(layouts: list, episodes_per_layout: int, base_seed: int) -> tuple:
    display = textDisplay.NullGraphics()
    rules = berkeley_pacman.ClassicGameRules(timeout=30)

    X_list, y_list = [], []

    for lay_name in layouts:
        lay = load_berkeley_layout(lay_name)
        for ep in range(episodes_per_layout):
            seed = base_seed + ep
            random.seed(seed)
            np.random.seed(seed)

            extractor = StateFeatureExtractor()
            roll = (ep % 20) / 20.0
            if roll < 0.20:
                policy = RandomAgent()
            elif roll < 0.50:
                policy = EpsilonMixedAgent(ReflexAgent(), epsilon=0.20)
            elif roll < 0.75:
                policy = EpsilonMixedAgent(BehaviorTreeAgent(), epsilon=0.15)
            else:
                policy = EpsilonMixedAgent(FixedExpectimaxAgent(depth=2), epsilon=0.10)

            collector = TrajectoryCollectorAgent(policy, extractor)
            ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]

            game = rules.newGame(lay, collector, ghosts, display, quiet=True, catchExceptions=False)
            game.run()

            if collector.features_buf:
                X_ep = np.vstack(collector.features_buf)
                y_ep = compute_truncated_mc_returns(
                    X_ep, collector.scores_buf, float(game.state.getScore()), game.state.isWin()
                )
                X_list.append(X_ep)
                y_list.append(y_ep)

    X_all = np.vstack(X_list).astype(np.float32)
    y_all = np.concatenate(y_list).astype(np.float32)
    return X_all, y_all


def build_full_dataset(out_dir: str = "data"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    layouts = ["smallClassic", "mediumClassic"]

    print("Mengumpulkan data Training (70 episode/layout, seed 5000+)...")
    X_tr, y_tr = collect_split_data(layouts, episodes_per_layout=70, base_seed=5000)

    print("Mengumpulkan data Validation (15 episode/layout, seed 6000+)...")
    X_val, y_val = collect_split_data(layouts, episodes_per_layout=15, base_seed=6000)

    print("Mengumpulkan data Test (15 episode/layout, seed 7000+)...")
    X_te, y_te = collect_split_data(layouts, episodes_per_layout=15, base_seed=7000)

    out_path = Path(out_dir) / "mc_state_value_dataset.npz"
    np.savez_compressed(
        out_path,
        X_train=X_tr, y_train=y_tr,
        X_val=X_val, y_val=y_val,
        X_test=X_te, y_test=y_te
    )
    print(
        f"Dataset selesai disimpan di {out_path}!\n"
        f"Train samples : {X_tr.shape[0]:,} states | Target G_t mean: {y_tr.mean():.2f} ± {y_tr.std():.2f}\n"
        f"Val samples   : {X_val.shape[0]:,} states | Target G_t mean: {y_val.mean():.2f} ± {y_val.std():.2f}\n"
        f"Test samples  : {X_te.shape[0]:,} states | Target G_t mean: {y_te.mean():.2f} ± {y_te.std():.2f}"
    )


if __name__ == "__main__":
    build_full_dataset()