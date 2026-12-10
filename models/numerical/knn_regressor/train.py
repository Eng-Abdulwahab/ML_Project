import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import issparse, vstack
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.numerical import evaluate_regression
from preprocessing.numerical.prepare_data import load_numerical_data

MODELS_DIR = ROOT / "saved_models" / "numerical"
K_VALUES = list(range(1, 31, 2))
WEIGHTS = ["uniform", "distance"]
P_VALUES = [1, 2]


def combine_train_val(X_train, X_val, y_train, y_val):
    if issparse(X_train) or issparse(X_val):
        X_full = vstack((X_train, X_val))
    else:
        X_full = np.concatenate((X_train, X_val), axis=0)
    y_full = np.concatenate((y_train, y_val), axis=0)
    return X_full, y_full


def main():
    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_numerical_data()

    best_params, best_mae = None, float("inf")
    print("\nTuning KNN Regressor on validation set...")
    for k in K_VALUES:
        for weights in WEIGHTS:
            for p in P_VALUES:
                model = KNeighborsRegressor(
                    n_neighbors=k, weights=weights, p=p, n_jobs=-1
                )
                model.fit(X_train, y_train)
                mae = mean_absolute_error(y_val, model.predict(X_val))
                print(
                    f"  k = {k:<2} | weights = {weights:<8} | p = {p} | val MAE = {mae:.2f}"
                )

                if mae < best_mae:
                    best_mae = mae
                    best_params = {"k": k, "weights": weights, "p": p}

    print(f"\nBest params: {best_params} (val MAE = {best_mae:.2f})")

    X_train_val, y_train_val = combine_train_val(X_train, X_val, y_train, y_val)
    final_model = KNeighborsRegressor(
        n_neighbors=best_params["k"],
        weights=best_params["weights"],
        p=best_params["p"],
        n_jobs=-1,
    )
    final_model.fit(X_train_val, y_train_val)

    y_pred = final_model.predict(X_test)
    evaluate_regression(y_test, y_pred, model_name="knn_regressor")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "knn_regressor.joblib"
    joblib.dump(final_model, model_path)
    print("Model saved at:", model_path)


if __name__ == "__main__":
    main()