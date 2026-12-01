from collections import Counter
from PIL import Image
from data_loader import load_split

def analyze_dataset(split_name):

    image_paths, labels = load_split(split_name)

    print(f"Dataset Split: {split_name}")
    print(f"Total Images: {len(image_paths)}")

    print("\nClass Distribution:")

    class_counts = Counter(labels)

    for class_name, count in sorted(class_counts.items()):
        print(f"{class_name}: {count}")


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
        print(f"{size}: {count}")

    print("\nImage Modes:")
    for mode, count in image_modes.items():
        print(f"{mode}: {count}")

    print("\nCorrupted Images:", len(corrupted_images))
