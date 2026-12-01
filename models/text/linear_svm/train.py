
import pandas as pd
import joblib

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[3]

features_dir = ROOT / "datasets" / "text" / "features"
models_dir = ROOT / "saved_models" / "text"

models_dir.mkdir(parents=True, exist_ok=True)

X_train = load_npz(features_dir / "X_train.npz")
X_val = load_npz(features_dir / "X_val.npz")

y_train = pd.read_csv(features_dir / "y_train.csv")["label"]
y_val = pd.read_csv(features_dir / "y_val.csv")["label"]

print("Training data shape:", X_train.shape)
print("Validation data shape:", X_val.shape)


C_values = [0.01, 0.1, 1, 10, 100]

best_model = None
best_C = None
best_f1 = -1


for C in C_values:

    print(f"\nTraining Linear SVM with C={C}")

    model = LinearSVC(
        C=C,
        max_iter=5000,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)

    train_f1 = f1_score(
        y_train,
        y_train_pred,
        pos_label="spam"
    )

    y_val_pred = model.predict(X_val)

    val_f1 = f1_score(
        y_val,
        y_val_pred,
        pos_label="spam"
    )

    accuracy = accuracy_score(y_val, y_val_pred)

    print(f"Training Spam F1: {train_f1:.4f}")
    print(f"Validation Spam F1: {val_f1:.4f}")
    print(f"Validation Accuracy: {accuracy:.4f}")

    if val_f1 > best_f1:

        best_f1 = val_f1
        best_C = C
        best_model = model


model_path = models_dir / "linear_svm.joblib"

joblib.dump(best_model, model_path)

print("\n========== TRAINING COMPLETED ==========")
print("Best C:", best_C)
print(f"Best validation spam F1-score: {best_f1:.4f}")
print("Best model saved to:", model_path)

