import numpy as np
from PIL import Image


def image_to_features(path, size=(64, 64)):
    """Load, resize, grayscale and flatten an image into a 1-D feature vector.

    Parameters
    ----------
    path : str
        Path to an image file.
    size : tuple[int, int], default=(64, 64)
        Target (width, height). Every image is forced to this size so that
        every returned vector has the exact same length (size[0] * size[1]).

    Returns
    -------
    numpy.ndarray
        1-D array of shape (size[0] * size[1],) with dtype uint8.
    """
    img = Image.open(path).convert("RGB")
    img = img.resize(size)
    img = img.convert("L")
    return np.array(img).flatten()
