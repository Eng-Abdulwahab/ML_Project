import numpy as np
from PIL import Image

IMAGE_SIZE = (100, 100)

def preprocess_image(image_source, size=IMAGE_SIZE):
    with Image.open(image_source) as img:
        img = img.convert("RGB").resize(size)
        return np.asarray(img, dtype=np.float32) / 255.0

def preprocess_images(image_paths, size=IMAGE_SIZE):
    return np.array([preprocess_image(p, size) for p in image_paths], dtype=np.float32)