from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "datasets" / "numerical" / "processed"
MODEL_DIR = PROJECT_ROOT / "saved_models" / "numerical"
REPORT_DIR = PROJECT_ROOT / "reports" / "models" / "numerical"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

X_train = load_npz(DATA_DIR / "X_train_processed.npz")
X_val = load_npz(DATA_DIR / "X_val_processed.npz")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze("columns")

print("Training Linear Regression...")

model = LinearRegression()

model.fit(X_train, y_train)


# Validation predictions
predictions = model.predict(X_val)


# Calculate validation metrics
mae = mean_absolute_error(y_val, predictions)
rmse = np.sqrt(mean_squared_error(y_val, predictions))
r2 = r2_score(y_val, predictions)

print("\n========== LINEAR REGRESSION VALIDATION ==========")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")


# Save validation results
results = pd.DataFrame([{
    "Model": "Linear Regression",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

results.to_csv(
    REPORT_DIR / "linear_regression_validation.csv",
    index=False
)

joblib.dump(
    model,
    MODEL_DIR / "linear_regression.joblib"
)

print("\nLinear Regression model saved successfully.")