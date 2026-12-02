import numpy as np
import joblib
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[3]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from preprocessing.images.data_loader import load_split
from preprocessing.images.preprocessing import preprocess_images
from preprocessing.images.feature_extraction import extract_features


MODEL_DIR = PROJECT_DIR / "saved_models" / "images" / "logistic_regression"


def prepare_data(split_name):
    image_paths, labels = load_split(split_name)
    images = preprocess_images(image_paths)
    features = extract_features(images, method="hog_color")
    return features, np.array(labels)


def train_model(X_train, y_train, X_val, y_val):
    C_values = [0.01, 0.1, 1, 10, 100]
    best_C = None
    best_accuracy = -1

    print("\nStarting Logistic Regression training...\n")

    for C in C_values:

        model = LogisticRegression(
            C=C,
            max_iter=2000,
            solver="lbfgs",
            random_state=42
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        accuracy = accuracy_score(y_val, predictions)

        print(f"C = {C}")
        print(f"Validation Accuracy = {accuracy:.4f}\n")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_C = C

    print("Best C:", best_C)
    print(f"Best Validation Accuracy: {best_accuracy:.4f}")

    return best_C


def evaluate_model(model, X_test, y_test, image_paths):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\n========== TEST RESULTS ==========")
    print(f"\nTest Accuracy: {accuracy:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=model.classes_))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=model.classes_,
            target_names=model.classes_,
            zero_division=0
        )
    )

    print("\n========== MISCLASSIFIED IMAGES ==========")

    wrong_indices = np.where(predictions != y_test)[0]

    if len(wrong_indices) == 0:
        print("No misclassified images!")
    else:
        for index in wrong_indices:
            print(f"\nImage: {image_paths[index]}")
            print(f"Actual: {y_test[index]}")
            print(f"Predicted: {predictions[index]}")


def main():

    print("Loading Training Data...")
    X_train, y_train = prepare_data("Training")

    print("Loading Validation Data...")
    X_val, y_val = prepare_data("Validation")

    print("Loading Test Data...")
    X_test, y_test = prepare_data("Test")

    test_image_paths, _ = load_split("Test")

    print("\nDataset Shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)

    best_C = train_model(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("\nTraining final model using Training + Validation...")

    X_final_train = np.concatenate((X_train, X_val))
    y_final_train = np.concatenate((y_train, y_val))

    final_model = LogisticRegression(
        C=best_C,
        max_iter=2000,
        solver="lbfgs",
        random_state=42
    )

    final_model.fit(X_final_train, y_final_train)

    evaluate_model(
        final_model,
        X_test,
        y_test,
        test_image_paths
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(final_model, model_path)

    print("\nModel saved successfully!")
    print("Saved at:", model_path)


if __name__ == "__main__":
    main()
