
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "datasets" / "numerical" / "processed"

MODEL_DIR = PROJECT_ROOT / "saved_models" / "numerical"

REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation" / "numerical"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

X_test = load_npz(DATA_DIR / "X_test_processed.npz")

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
).squeeze("columns")

test_ids = pd.read_csv(
    DATA_DIR / "test_ids.csv"
).squeeze("columns")


print("Test features shape:", X_test.shape)
print("Test target shape:", y_test.shape)


# Check that data is aligned
assert X_test.shape[0] == len(y_test), "Mismatch between X_test and y_test"

assert len(y_test) == len(test_ids), "Mismatch between test IDs and y_test"


print("\nLoading trained models...")

models = {
    "Linear Regression": joblib.load(
        MODEL_DIR / "linear_regression.joblib"
    ),

    "KNN": joblib.load(
        MODEL_DIR / "knn_regressor.joblib"
    )
}


results = []

for model_name, model in models.items():

    print(f"\nEvaluating {model_name}...")
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })
    prediction_df = pd.DataFrame({
        "ID": test_ids,
        "Actual Price": y_test,
        "Predicted Price": predictions
    })

    file_name = (
        model_name.lower().replace(" ", "_")
        + "_predictions.csv"
    )

    prediction_df.to_csv(
        REPORT_DIR / file_name,
        index=False
    )

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.5
    )

    # Perfect prediction reference line
    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")

    plt.title(f"{model_name}: Predicted vs Actual")

    plt.legend()
    plt.tight_layout()

    plot_name = (
        model_name.lower().replace(" ", "_")
        + "_predicted_vs_actual.png"
    )

    plt.savefig(REPORT_DIR / plot_name)
    plt.close()

    print("Predictions and plot saved successfully.")


results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)


# =========================
# FINAL RESULTS
# =========================

print("\n========== FINAL TEST RESULTS ==========")

print(results_df.to_string(index=False))

print("\n========== BEST MODEL ==========")

best_model = results_df.loc[
    results_df["RMSE"].idxmin()
]

print("Best Model:", best_model["Model"])
print(f"Best RMSE: {best_model['RMSE']:.2f}")

print("\nAll evaluation files saved in:")
print(REPORT_DIR)

print("\nTesting completed successfully!")
