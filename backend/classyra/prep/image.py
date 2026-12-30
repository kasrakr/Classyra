"""Image transforms with Pillow and NumPy. Training may add random changes; evaluation never does."""

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from classyra.prep.catalog import by_id

IMAGENET = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
BILINEAR = Image.Resampling.BILINEAR


def geometry(image: Image.Image, steps: list[dict]) -> Image.Image:
    """The deterministic part: channels, then size. Identical for training, validation and test."""
    s = by_id(steps)
    image = image.convert("RGB")
    if s["channels"]["params"]["mode"] == "grayscale":
        image = ImageOps.grayscale(image).convert("RGB")
    size, method = s["resize"]["params"]["size"], s["resize"]["params"]["method"]
    if method == "stretch":
        return image.resize((size, size), BILINEAR)
    if method == "center_crop":
        return ImageOps.fit(image, (size, size), BILINEAR)
    return ImageOps.pad(image, (size, size), BILINEAR, color=(255, 255, 255))


def augment(image: Image.Image, steps: list[dict], rng: np.random.Generator) -> Image.Image:
    """For training only."""
    step = by_id(steps)["augment"]
    if not step["enabled"]:
        return image
    p = step["params"]
    if p["hflip"] and rng.random() < 0.5:
        image = ImageOps.mirror(image)
    if p["rotation"]:
        image = image.rotate(rng.uniform(-p["rotation"], p["rotation"]), BILINEAR, fillcolor=(255, 255, 255))
    for enhancer, amount in ((ImageEnhance.Brightness, p["brightness"]), (ImageEnhance.Contrast, p["contrast"])):
        if amount:
            image = enhancer(image).enhance(1 + rng.uniform(-amount, amount))
    return image


def channel_statistics(images) -> dict:
    """Mean and standard deviation per channel over the pixels of the given (training) images."""
    total = np.zeros(3)
    squares = np.zeros(3)
    pixels = 0
    for image in images:
        values = np.asarray(image, dtype=np.float64).reshape(-1, 3) / 255
        total += values.sum(axis=0)
        squares += (values**2).sum(axis=0)
        pixels += len(values)
    mean = total / pixels
    std = np.sqrt(np.maximum(squares / pixels - mean**2, 1e-12))
    return {"mean": [round(float(v), 4) for v in mean], "std": [round(float(v), 4) for v in std], "images": None}


def normalization(steps: list[dict], train_statistics) -> dict:
    method = by_id(steps)["normalize"]["params"]["method"]
    if method == "imagenet":
        return {"method": method, **IMAGENET}
    if method == "train":
        return {"method": method, **train_statistics()}
    return {"method": method, "mean": [0, 0, 0], "std": [1, 1, 1]}
