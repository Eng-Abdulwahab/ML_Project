from PIL import Image
import numpy as np

def preprocess_image(image_path):

    image = Image.open(image_path)
    image = image.convert("RGB")
    image_array = np.array(image)
    image_array = image_array.astype(np.float32) / 255.0
    return image_array


def preprocess_images(image_paths):

    processed_images = []

    for image_path in image_paths:
        image_array = preprocess_image(image_path)
        processed_images.append(image_array)

    return np.array(processed_images)
