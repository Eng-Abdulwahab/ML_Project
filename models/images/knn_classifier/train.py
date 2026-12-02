import sys
from pathlib import Path

import joblib
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

PROJECT_DIR = Path(__file__).resolve().parents[3]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocessing.images.data_loader import load_split
from preprocessing.images.preprocessing import preprocess_images
from preprocessing.images.feature_extraction import extract_features


MODEL_DIR = PROJECT_DIR / "saved_models" / "images" / "knn_classifier"


def load_data(split_name):
    image_paths, labels = load_split(split_name)

    images = preprocess_images(image_paths)

    features = extract_features(images, method="flatten")

    return features, np.array(labels)


def scale_data(X_train, X_val, X_test):

    scaler = MinMaxScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, X_val, X_test, scaler


def tune_model(X_train, y_train, X_val, y_val):

    k_values = (1, 3, 5, 7, 9, 11)
    weight_options = ("uniform", "distance")

    best_k = None
    best_weights = None
    best_accuracy = -1

    print("\nStarting KNN tuning...\n")

    for weights in weight_options:

        print(f"\nTesting weights = {weights}")
        print("-" * 40)

        for k in k_values:

            model = KNeighborsClassifier(
                n_neighbors=k,
                weights=weights
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            accuracy = accuracy_score(y_val, predictions)

            print(f"k = {k} | Accuracy = {accuracy * 100:.2f}%")

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_k = k
                best_weights = weights

    print("\n========== BEST CONFIGURATION ==========")
    print("Best k:", best_k)
    print("Best weights:", best_weights)
    print(f"Best Validation Accuracy: {best_accuracy * 100:.2f}%")

    return best_k, best_weights


def evaluate(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n========== TEST RESULTS ==========")

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=model.classes_))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=model.classes_,
        target_names=model.classes_,
        zero_division=0
    ))


def save_model(model, scaler):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "knn_classifier.joblib"

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "classes": list(model.classes_)
        },
        model_path
    )

    print("\nModel saved successfully!")
    print("Saved at:", model_path)


def main():

    print("Loading Training Data...")
    X_train, y_train = load_data("Training")

    print("Loading Validation Data...")
    X_val, y_val = load_data("Validation")

    print("Loading Test Data...")
    X_test, y_test = load_data("Test")

    print("\nDataset Shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)

    print("\nScaling Features...")

    X_train, X_val, X_test, scaler = scale_data(
        X_train,
        X_val,
        X_test
    )

    best_k, best_weights = tune_model(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("\nTraining final KNN model...")

    final_model = KNeighborsClassifier(
        n_neighbors=best_k,
        weights=best_weights
    )

    final_model.fit(X_train, y_train)

    evaluate(final_model, X_test, y_test)

    save_model(final_model, scaler)


if __name__ == "__main__":
    main()
