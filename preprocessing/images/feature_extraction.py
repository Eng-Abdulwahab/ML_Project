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
ORIGINAL_SPLITS = ("Training", "Validation", "Test")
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


def load_all_paths():
    paths, labels = [], []
    for split in ORIGINAL_SPLITS:
        if (DATASET_DIR / split).exists():
            split_paths, split_labels = load_split(split)
            paths.extend(str(p) for p in split_paths)
            labels.extend(split_labels)

    if not paths:
        raise FileNotFoundError(f"No valid split folders found in {DATASET_DIR}")

    return np.array(paths), np.array(labels)


def main():
    paths, labels = load_all_paths()
    print(f"Loaded {len(paths)} images across {len(np.unique(labels))} classes.")

    print("Preprocessing images...")
    images = preprocess_images(paths)

    print(f"Extracting features ({FEATURE_METHOD})...")
    X_all = extract_features(images, method=FEATURE_METHOD)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X_all, labels, test_size=0.15, stratify=labels, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15 / 0.85, stratify=y_temp, random_state=SEED
    )

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES_DIR / "X_train.npy", X_train)
    np.save(FEATURES_DIR / "X_val.npy", X_val)
    np.save(FEATURES_DIR / "X_test.npy", X_test)
    np.save(FEATURES_DIR / "y_train.npy", y_train)
    np.save(FEATURES_DIR / "y_val.npy", y_val)
    np.save(FEATURES_DIR / "y_test.npy", y_test)

    print("\nFeature extraction and splitting completed!")
    print(f"  Train: {X_train.shape}")
    print(f"  Val  : {X_val.shape}")
    print(f"  Test : {X_test.shape}")
    print("Saved to:", FEATURES_DIR)


if __name__ == "__main__":
    main()