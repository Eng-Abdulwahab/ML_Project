import sys
from collections import Counter
from pathlib import Path

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path = [p for p in sys.path if Path(p or ".").resolve() not in {SCRIPT_DIR, ROOT}]
sys.path.insert(0, str(ROOT))

from preprocessing.images.data_loader import DATASET_DIR, load_split

SPLITS = ("Training", "Validation", "Test")


def analyze_dataset(split_name):
    image_paths, labels = load_split(split_name)

    print(f"\n========== Dataset Split: {split_name} ==========")
    print(f"Total Images: {len(image_paths)}")

    print("\nClass Distribution:")
    for class_name, count in sorted(Counter(labels).items()):
        print(f"  {class_name}: {count}")

    dimensions = Counter()
    image_modes = Counter()
    corrupted_images = []

    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                dimensions[image.size] += 1
                image_modes[image.mode] += 1
        except Exception:
            corrupted_images.append(image_path)

    print("\nImage Dimensions:")
    for size, count in dimensions.items():
        print(f"  {size}: {count}")

    print("\nImage Modes:", dict(image_modes))
    print("Corrupted Images:", len(corrupted_images))


if __name__ == "__main__":
    for split in SPLITS:
        if (DATASET_DIR / split).exists():
            analyze_dataset(split)