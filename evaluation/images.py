import re
from pathlib import Path

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = ROOT / "datasets" / "images" / "features"
MODELS_DIR = ROOT / "saved_models" / "images"
FIGURES_DIR = ROOT / "reports" / "figures"


def clean_name(class_name):
    text = str(class_name)
    cleaned = re.sub(r"\s*\d+$", "", text)
    return cleaned if cleaned else text


def plot_confusion_matrix(y_true, y_pred, classes, title, filename):
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    names = [clean_name(c) for c in classes]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    threshold = matrix.max() / 2.0
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j, i, matrix[i, j], ha="center", va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def evaluate_predictions(y_true, y_pred, classes, model_name):
    acc = accuracy_score(y_true, y_pred)
    target_names = [clean_name(c) for c in classes]

    print(f"\n========== TEST RESULTS: {model_name} ==========")
    print(f"Test Accuracy: {acc * 100:.2f}% (n={len(y_true)})")
    print("\nClassification Report:")
    print(
        classification_report(
            y_true, y_pred, labels=classes, target_names=target_names, zero_division=0
        )
    )

    fig_path = plot_confusion_matrix(
        y_true, y_pred, classes,
        title=f"{model_name} - Test Confusion Matrix",
        filename=f"images_{model_name}_confusion.png",
    )
    print("Confusion matrix saved:", fig_path)
    return acc


def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    classes = list(model.classes_)
    return evaluate_predictions(y_test, y_pred, classes, model_name)


def load_test_data(features_dir):
    for x_path in sorted(features_dir.rglob("X_test.npy")):
        y_path = x_path.with_name("y_test.npy")
        if y_path.exists():
            return np.load(x_path, allow_pickle=True), np.load(y_path, allow_pickle=True)

    for npz_path in sorted(features_dir.rglob("*.npz")):
        data = np.load(npz_path, allow_pickle=True)
        keys = set(data.files)
        if {"X_test", "y_test"}.issubset(keys):
            return data["X_test"], data["y_test"]
        if "test" in npz_path.stem.lower():
            if {"X", "y"}.issubset(keys):
                return data["X"], data["y"]
            if {"features", "labels"}.issubset(keys):
                return data["features"], data["labels"]

    available = (
        [str(p.relative_to(features_dir)) for p in features_dir.rglob("*") if p.is_file()]
        if features_dir.exists()
        else []
    )
    raise FileNotFoundError(
        f"Could not find test features in {features_dir}. Found files: {available}"
    )


def main():
    X_test, y_test = load_test_data(FEATURES_DIR)
    print(f"Loaded test data: X={X_test.shape}, y={y_test.shape}")

    model_files = sorted(MODELS_DIR.rglob("*.joblib"))
    if not model_files:
        raise FileNotFoundError(f"No .joblib models found in {MODELS_DIR}")

    results = []
    for model_path in model_files:
        model_name = model_path.stem
        loaded = joblib.load(model_path)
        model = loaded["model"] if isinstance(loaded, dict) and "model" in loaded else loaded

        if not hasattr(model, "classes_"):
            print(f"\nSkipping {model_name}: no classes_ attribute.")
            continue

        acc = evaluate_model(model, X_test, y_test, model_name)
        results.append((model_name, acc))

    if results:
        print("\n========== SUMMARY ==========")
        for name, acc in results:
            print(f"{name}: {acc * 100:.2f}%")
        best_name, best_acc = max(results, key=lambda item: item[1])
        print(f"\nBest Model: {best_name} ({best_acc * 100:.2f}%)")


if __name__ == "__main__":
    main()