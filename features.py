"""Feature extraction: turn each image into just 4 simple numbers."""
import os
import numpy as np
from PIL import Image

IMG_SIZE = (64, 64)  # small size = fast and enough for color statistics
CLASSES = {"healthy": 0, "diseased": 1}  # label encoding


def extract_features(path):
    """Return [mean_R, mean_G, mean_B, color_variance] for one image."""
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    pixels = np.asarray(img, dtype=float) / 255.0   # values in [0, 1]

    mean_r = pixels[:, :, 0].mean()
    mean_g = pixels[:, :, 1].mean()
    mean_b = pixels[:, :, 2].mean()
    color_var = pixels.var()  # how much colors vary overall (spots raise this)
    return [mean_r, mean_g, mean_b, color_var]


def load_dataset(root="dataset"):
    """Read dataset/healthy and dataset/diseased; return X (n,4) and y (n,)."""
    X, y = [], []
    for class_name, label in CLASSES.items():
        folder = os.path.join(root, class_name)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing folder: {folder}")
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                X.append(extract_features(os.path.join(folder, fname)))
                y.append(label)
    if len(X) == 0:
        raise ValueError("No images found in dataset/")
    return np.array(X), np.array(y)
