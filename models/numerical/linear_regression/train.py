import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import issparse, vstack
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.numerical import evaluate_regression
from preprocessing.numerical.prepare_data import load_numerical_data

MODELS_DIR = ROOT / "saved_models" / "numerical"
ALPHA_VALUES = [0.01, 0.1, 1, 10, 100, 1000]


def combine_train_val(X_train, X_val, y_train, y_val):
    if issparse(X_train) or issparse(X_val):
        X_full = vstack((X_train, X_val))
    else:
        X_full = np.concatenate((X_train, X_val), axis=0)
    y_full = np.concatenate((y_train, y_val), axis=0)
    return X_full, y_full


def main():
    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_numerical_data()
    X_train_val, y_train_val = combine_train_val(X_train, X_val, y_train, y_val)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Baseline Linear Regression
    lin_model = LinearRegression()
    lin_model.fit(X_train_val, y_train_val)
    lin_pred = np.maximum(lin_model.predict(X_test), 0)
    evaluate_regression(y_test, lin_pred, model_name="linear_regression")

    lin_path = MODELS_DIR / "linear_regression.joblib"
    joblib.dump(lin_model, lin_path)
    print("Model saved at:", lin_path)

    # 2. Ridge Regression (tuned on validation set)
    best_alpha, best_mae = None, float("inf")
    print("\nTuning Ridge alpha on validation set...")
    for alpha in ALPHA_VALUES:
        model = Ridge(alpha=alpha, solver="lsqr")
        model.fit(X_train, y_train)
        val_pred = np.maximum(model.predict(X_val), 0)
        mae = mean_absolute_error(y_val, val_pred)
        print(f"  alpha = {alpha:<6} | val MAE = {mae:.2f}")

        if mae < best_mae:
            best_mae = mae
            best_alpha = alpha

    print(f"\nBest alpha = {best_alpha} (val MAE = {best_mae:.2f})")

    ridge_model = Ridge(alpha=best_alpha, solver="lsqr")
    ridge_model.fit(X_train_val, y_train_val)
    ridge_pred = np.maximum(ridge_model.predict(X_test), 0)
    evaluate_regression(y_test, ridge_pred, model_name="ridge_regression")

    ridge_path = MODELS_DIR / "ridge_regression.joblib"
    joblib.dump(ridge_model, ridge_path)
    print("Model saved at:", ridge_path)


if __name__ == "__main__":
    main()