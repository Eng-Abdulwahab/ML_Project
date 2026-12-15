
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[3]
features_dir = ROOT / "datasets" / "text" / "features"
models_dir = ROOT / "saved_models" / "text"

X_test = load_npz(features_dir / "X_test.npz")
y_test = pd.read_csv(features_dir / "y_test.csv")["label"]

model = joblib.load(models_dir / "logistic_regression.joblib")

print("Test data shape:", X_test.shape)
print("Test labels shape:", y_test.shape)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    pos_label="spam"
)
recall = recall_score(
    y_test,
    y_pred,
    pos_label="spam"
)
spam_f1 = f1_score(
    y_test,
    y_pred,
    pos_label="spam"
)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Spam F1:   {spam_f1:.4f}")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
)
figures_dir = ROOT / "reports" / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["ham", "spam"],
    yticklabels=["ham", "spam"]
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(
    figures_dir / "text_logistic_regression_confusion.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        target_names=["ham", "spam"],
        zero_division=0
    )
)
