from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_DIR / "datasets" / "images" / "raw_images"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_split(split_name):

    split_dir = DATASET_DIR / split_name

    if not split_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {split_dir}")

    image_paths = []
    labels = []

    class_folders = sorted(
        folder for folder in split_dir.iterdir()
        if folder.is_dir()
    )

    if not class_folders:
        raise ValueError(f"No class folders found in: {split_dir}")

    for class_folder in class_folders:

        class_name = class_folder.name

        for image_path in sorted(class_folder.iterdir()):

            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(image_path)
                labels.append(class_name)

    if not image_paths:
        raise ValueError(f"No images found in: {split_dir}")

    return image_paths, labels
