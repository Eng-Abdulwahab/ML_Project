import numpy as np

def extract_features(images):
    features = images.reshape(images.shape[0], -1)
    return features
