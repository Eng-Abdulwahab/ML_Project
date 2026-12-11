
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "datasets" / "numerical" / "processed"
MODEL_DIR = PROJECT_ROOT / "saved_models" / "numerical"
REPORT_DIR = PROJECT_ROOT / "reports" / "models" / "numerical"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Load processed data
X_train = load_npz(DATA_DIR / "X_train_processed.npz")
X_val = load_npz(DATA_DIR / "X_val_processed.npz")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze("columns")


# Values of K to test
K_VALUES = [3, 5, 7, 9, 11, 15]

results = []

best_k = None
best_rmse = float("inf")


# Hyperparameter tuning
print("========== KNN HYPERPARAMETER TUNING ==========")

for k in K_VALUES:

    print(f"\nTesting K = {k}")

    model = KNeighborsRegressor(
        n_neighbors=k,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    r2 = r2_score(y_val, predictions)

    results.append({
        "K": k,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    # Select K with the lowest validation RMSE
    if rmse < best_rmse:
        best_rmse = rmse
        best_k = k


# Save tuning results
results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "knn_tuning_results.csv",
    index=False
)


# Train final KNN using the selected K
print("\n========== FINAL KNN MODEL ==========")

print("Best K:", best_k)
print(f"Best validation RMSE: {best_rmse:.2f}")

best_model = KNeighborsRegressor(
    n_neighbors=best_k,
    n_jobs=-1
)

best_model.fit(X_train, y_train)


# Save model
joblib.dump(
    best_model,
    MODEL_DIR / "knn_regressor.joblib"
)

print("\nKNN model saved successfully.")
