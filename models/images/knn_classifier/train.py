import sys
from pathlib import Path

import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

PROJECT_DIR = Path(__file__).resolve().parents[3]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocessing.images.data_loader import load_split
from preprocessing.images.preprocessing import preprocess_images
from preprocessing.images.feature_extraction import extract_features


def load_data(split_name):
    image_paths, labels = load_split(split_name)
    images = preprocess_images(image_paths)
    features = extract_features(images)
    return features, labels


def scale_data(X_train, X_val, X_test):
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test), scaler


def tune_k(X_train, y_train, X_val, y_val, ks=(1, 3, 5, 7, 9, 11)):
    best_k, best_acc = None, -1
    for k in ks:
        model = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        print(f"\nk={k} -> val accuracy = {acc:.4f}")
        if acc > best_acc:
            best_acc, best_k = acc, k
    print(f"Winner: k = {best_k} with {best_acc * 100:.2f}% accuracy")
    print("-"*50)
    return best_k


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("\n Testing the model on images it has never seen\n")
    print("Test accuracy:", f"{accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(confusion_matrix(y_test, y_pred, labels=model.classes_))
    print("\n   Details per fruit:")
    print(classification_report(y_test, y_pred))


def save_model(model, scaler):
    MODEL_DIR = PROJECT_DIR / "saved_models" / "images" / "knn_classifier"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / "knn_classifier.joblib"
    joblib.dump({"model": model, "scaler": scaler, "classes": list(model.classes_)}, path)
    print("Saved:", path)


def main():
    X_train, y_train = load_data("Training")
    X_val, y_val = load_data("Validation")
    X_test, y_test = load_data("Test")
    print("Reading the fruit images and turning them into numbers\n")

    print(f"   Training:   {X_train.shape[0]} images, {X_train.shape[1]} numbers each")
    print(f"   Validation: {X_val.shape[0]} images")
    print(f"   Test:       {X_test.shape[0]} images")
    print("-"*50)
    X_train, X_val, X_test, scaler = scale_data(X_train, X_val, X_test)
    best_k = tune_k(X_train, y_train, X_val, y_val)
    model = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
    evaluate(model, X_test, y_test)
    save_model(model, scaler)


if __name__ == "__main__":
    main()
