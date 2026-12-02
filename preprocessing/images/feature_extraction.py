import numpy as np
from skimage.feature import hog


def extract_features(images, method="flatten"):

    if method == "flatten":
        return images.reshape(images.shape[0], -1)

    elif method == "hog_color":
        features = []

        for image in images:

            hog_features = hog(
                image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                channel_axis=-1
            )

            color_features = []

            for channel in range(3):
                histogram, _ = np.histogram(
                    image[:, :, channel],
                    bins=8,
                    range=(0, 1),
                    density=True
                )

                color_features.extend(histogram)

            combined_features = np.concatenate(
                (hog_features, color_features)
            )

            features.append(combined_features)

        return np.array(features)
