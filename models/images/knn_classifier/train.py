import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.images import evaluate_model

FEATURE_METHOD = "hog_hsv"
K_VALUES = [1, 3, 5, 7, 9, 11]
WEIGHTS = ["uniform", "distance"]

FEATURES_DIR = ROOT / "datasets" / "images" / "features"
MODELS_DIR = ROOT / "saved_models" / "images"


def make_pipeline(k, weights):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=k, weights=weights)),
    ])


def main():
    X_train = np.load(FEATURES_DIR / "X_train.npy")
    X_val = np.load(FEATURES_DIR / "X_val.npy")
    X_test = np.load(FEATURES_DIR / "X_test.npy")
    y_train = np.load(FEATURES_DIR / "y_train.npy")
    y_val = np.load(FEATURES_DIR / "y_val.npy")
    y_test = np.load(FEATURES_DIR / "y_test.npy")

    best_model, best_params, best_val_acc = None, None, -1.0

    print("Tuning KNN on validation set...")
    for weights in WEIGHTS:
        for k in K_VALUES:
            model = make_pipeline(k, weights)
            model.fit(X_train, y_train)
            val_acc = accuracy_score(y_val, model.predict(X_val))
            print(f"  k = {k:<2} | weights = {weights:<8} | val accuracy = {val_acc * 100:.2f}%")

            if val_acc > best_val_acc:
                best_model, best_params, best_val_acc = model, (k, weights), val_acc

    print(f"\nBest params: k={best_params[0]}, weights={best_params[1]} (val accuracy = {best_val_acc * 100:.2f}%)")

    evaluate_model(best_model, X_test, y_test, model_name="knn_classifier")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "knn_classifier.joblib"
    joblib.dump(
        {"model": best_model, "classes": list(best_model.classes_), "feature_method": FEATURE_METHOD},
        model_path,
    )
    print("Model saved at:", model_path)


if __name__ == "__main__":
    main()