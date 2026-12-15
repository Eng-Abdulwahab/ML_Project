import sys
from pathlib import Path

import numpy as np
from skimage.color import rgb2hsv
from skimage.feature import hog
from sklearn.model_selection import train_test_split

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path = [p for p in sys.path if Path(p or ".").resolve() not in {SCRIPT_DIR, ROOT}]
sys.path.insert(0, str(ROOT))

from preprocessing.images.data_loader import DATASET_DIR, load_split
from preprocessing.images.preprocessing import preprocess_images

SEED = 42
FEATURE_METHOD = "hog_hsv"
FEATURES_DIR = ROOT / "datasets" / "images" / "features"


def _hsv_histogram(image, bins=(12, 6, 6)):
    hsv = rgb2hsv(image)
    parts = []
    for ch, n_bins in enumerate(bins):
        hist, _ = np.histogram(hsv[:, :, ch], bins=n_bins, range=(0.0, 1.0))
        hist = hist.astype(np.float32) / (hist.sum() + 1e-8)
        parts.append(hist)
    return np.concatenate(parts)


def _hog_features(image):
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        channel_axis=-1,
    ).astype(np.float32)


def extract_features(images, method=FEATURE_METHOD):
    if method == "flatten":
        return images.reshape(len(images), -1)

    if method == "color_hsv":
        return np.array([_hsv_histogram(img) for img in images], dtype=np.float32)

    if method == "hog_hsv":
        features = [
            np.concatenate([_hog_features(img), _hsv_histogram(img)])
            for img in images
        ]
        return np.array(features, dtype=np.float32)

    raise ValueError(f"Unknown feature extraction method: {method}")


def extract_split(split_name):
    paths, labels = load_split(split_name)
    print(f"Processing {split_name}: {len(paths)} images...")
    images = preprocess_images([str(p) for p in paths])
    X = extract_features(images, method=FEATURE_METHOD)
    y = np.array(labels)
    return X, y


def main():
    X_train_full, y_train_full = extract_split("Training")
    X_test, y_test = extract_split("Test")

    if (DATASET_DIR / "Validation").exists():
        X_train, y_train = X_train_full, y_train_full
        X_val, y_val = extract_split("Validation")
    else:
        print("No Validation folder found; splitting 15% of Training for Validation...")
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.15,
            stratify=y_train_full,
            random_state=SEED,
        )

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES_DIR / "X_train.npy", X_train)
    np.save(FEATURES_DIR / "X_val.npy", X_val)
    np.save(FEATURES_DIR / "X_test.npy", X_test)
    np.save(FEATURES_DIR / "y_train.npy", y_train)
    np.save(FEATURES_DIR / "y_val.npy", y_val)
    np.save(FEATURES_DIR / "y_test.npy", y_test)

    print("\nFeature extraction completed (Original Test kept independent)!")
    print(f"  Train: {X_train.shape}")
    print(f"  Val  : {X_val.shape}")
    print(f"  Test : {X_test.shape}")
    print("Saved to:", FEATURES_DIR)


if __name__ == "__main__":
    main()