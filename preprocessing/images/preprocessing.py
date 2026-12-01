from PIL import Image
import numpy as np


IMAGE_SIZE = (100, 100)


def preprocess_image(image_path):

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize(IMAGE_SIZE)
        image_array = np.array(image)
        image_array = image_array.astype(np.float32) / 255.0

    return image_array


def preprocess_images(image_paths):

    processed_images = []

    for image_path in image_paths:
        image_array = preprocess_image(image_path)
        processed_images.append(image_array)

    return np.array(processed_images)
