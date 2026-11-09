import json
import numpy as np
from pathlib import Path
from evaluator.features import StateFeatureExtractor, FEATURE_NAMES


def fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, l2_lambda: float) -> np.ndarray:
    n_feat = X.shape[1]
    reg_matrix = np.eye(n_feat, dtype=np.float64) * l2_lambda
    reg_matrix[0, 0] = 0.0  # Jangan penalti bias/intercept w0
    A = (X.T @ X).astype(np.float64) + reg_matrix
    b = (X.T @ y).astype(np.float64)
    w = np.linalg.solve(A, b)
    return w.astype(np.float32)


def compute_regression_metrics(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    preds = X @ w
    diff = preds - y
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


class LearnedLinearEvaluator:
    __slots__ = ('weights', 'extractor')

    def __init__(self, weights_path: str = "models/linear_weights.npy"):
        self.weights = np.load(weights_path).astype(np.float32)
        self.extractor = StateFeatureExtractor()

    def bind_state(self, state):
        self.extractor.bind_state(state)

    def evaluate(self, state) -> float:
        if state.isWin():
            return 500.0 + float(state.getScore())
        if state.isLose():
            return -500.0 + float(state.getScore())

        feat = self.extractor.extract(state)
        v_future = float(np.dot(self.weights, feat))
        return float(state.getScore()) + v_future


def train_and_export(data_path: str = "data/mc_state_value_dataset.npz", out_dir: str = "models"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    data = np.load(data_path)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    best_lambda = 1e-2
    best_val_mse = float("inf")
    best_w = None

    for l2 in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 5.0, 10.0]:
        w_cand = fit_ridge_closed_form(X_tr, y_tr, l2)
        val_metrics = compute_regression_metrics(X_val, y_val, w_cand)
        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            best_lambda = l2
            best_w = w_cand

    tr_m = compute_regression_metrics(X_tr, y_tr, best_w)
    val_m = compute_regression_metrics(X_val, y_val, best_w)
    te_m = compute_regression_metrics(X_te, y_te, best_w)

    weights_file = Path(out_dir) / "linear_weights.npy"
    np.save(weights_file, best_w)

    report = {
        "best_l2_lambda": best_lambda,
        "train_metrics": tr_m,
        "val_metrics": val_m,
        "test_metrics": te_m,
        "weights": {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, best_w)}
    }

    report_file = Path(out_dir) / "linear_evaluator_report.json"
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)

    print(f"=== HASIL TRAINING LEARNED LINEAR EVALUATOR (Lambda = {best_lambda}) ===")
    print(f"Train -> RMSE: {tr_m['rmse']:.2f} | MAE: {tr_m['mae']:.2f} | R2: {tr_m['r2']:.4f}")
    print(f"Val   -> RMSE: {val_m['rmse']:.2f} | MAE: {val_m['mae']:.2f} | R2: {val_m['r2']:.4f}")
    print(f"Test  -> RMSE: {te_m['rmse']:.2f} | MAE: {te_m['mae']:.2f} | R2: {te_m['r2']:.4f}")
    print("\n--- Bobot Fitur Terpelajar (w_0 .. w_8) ---")
    for name, val in report["weights"].items():
        print(f"  {name:<30}: {val:+.4f}")
    print(f"\nBobot disimpan di: {weights_file}")


if __name__ == "__main__":
    train_and_export()