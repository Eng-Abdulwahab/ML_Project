import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.images import evaluate_model

SEED = 42
FEATURE_METHOD = "hog_hsv"
C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]

FEATURES_DIR = ROOT / "datasets" / "images" / "features"
MODELS_DIR = ROOT / "saved_models" / "images"


def make_pipeline(C):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=1000, random_state=SEED)),
    ])


def main():
    X_train = np.load(FEATURES_DIR / "X_train.npy")
    X_val = np.load(FEATURES_DIR / "X_val.npy")
    X_test = np.load(FEATURES_DIR / "X_test.npy")
    y_train = np.load(FEATURES_DIR / "y_train.npy")
    y_val = np.load(FEATURES_DIR / "y_val.npy")
    y_test = np.load(FEATURES_DIR / "y_test.npy")

    best_model, best_C, best_val_acc = None, None, -1.0

    print("Tuning C on validation set...")
    for C in C_VALUES:
        model = make_pipeline(C)
        model.fit(X_train, y_train)
        val_acc = accuracy_score(y_val, model.predict(X_val))
        print(f"  C = {C:<6} | val accuracy = {val_acc * 100:.2f}%")

        if val_acc > best_val_acc:
            best_model, best_C, best_val_acc = model, C, val_acc

    print(f"\nBest C = {best_C} (val accuracy = {best_val_acc * 100:.2f}%)")

    evaluate_model(best_model, X_test, y_test, model_name="logistic_regression")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "logistic_regression.joblib"
    joblib.dump(
        {"model": best_model, "classes": list(best_model.classes_), "feature_method": FEATURE_METHOD},
        model_path,
    )
    print("Model saved at:", model_path)


if __name__ == "__main__":
    main()