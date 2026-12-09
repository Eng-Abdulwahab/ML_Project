import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "reports" / "figures"

def clean_name(class_name):
    return re.sub(r"\s*\d+$", "", str(class_name))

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