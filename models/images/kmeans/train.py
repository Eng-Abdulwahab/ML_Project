import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.images import clean_name, evaluate_predictions

SEED = 42
FEATURE_METHOD = "color_hsv"
HSV_DIM = 24

FEATURES_DIR = ROOT / "datasets" / "images" / "features"
MODELS_DIR = ROOT / "saved_models" / "images"


def build_cluster_mapping(clusters, y_true):
    mapping = {}
    for cluster_id in np.unique(clusters):
        labels_in_cluster = y_true[clusters == cluster_id]
        mapping[int(cluster_id)] = Counter(labels_in_cluster).most_common(1)[0][0]
    return mapping


def main():
    X_train = np.load(FEATURES_DIR / "X_train.npy")[:, -HSV_DIM:]
    X_test = np.load(FEATURES_DIR / "X_test.npy")[:, -HSV_DIM:]
    y_train = np.load(FEATURES_DIR / "y_train.npy")
    y_test = np.load(FEATURES_DIR / "y_test.npy")

    classes = sorted(np.unique(y_train))
    n_clusters = len(classes)

    model = KMeans(n_clusters=n_clusters, n_init=20, random_state=SEED)
    train_clusters = model.fit_predict(X_train)

    cluster_to_label = build_cluster_mapping(train_clusters, y_train)

    print("Cluster-to-Label Mapping (from train set):")
    for cid, label in sorted(cluster_to_label.items()):
        print(f"  Cluster {cid} -> {clean_name(label)}")

    test_clusters = model.predict(X_test)
    y_test_pred = np.array([cluster_to_label[int(c)] for c in test_clusters])

    sil_score = silhouette_score(X_test, test_clusters)
    print(f"\nTest Silhouette Score: {sil_score:.4f}")

    evaluate_predictions(y_test, y_test_pred, classes, model_name="kmeans")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "kmeans.joblib"
    joblib.dump(
        {
            "model": model,
            "cluster_to_label": cluster_to_label,
            "feature_method": FEATURE_METHOD,
        },
        model_path,
    )
    print("Model saved at:", model_path)


if __name__ == "__main__":
    main()