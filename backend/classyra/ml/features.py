"""Image representations for classical models. They see these numbers, not "the image"."""

import numpy as np
from PIL import Image

SIDE = 64  # HOG and color features are computed on a 64×64 copy
PIXEL_SIDE = 32
CELL, BINS, COLOR_BINS = 8, 9, 16

REPRESENTATIONS = {
    "hog_color": "HOG shape descriptor and color histograms",
    "hog": "HOG shape descriptor",
    "color": "Color histograms",
    "pixels": f"Raw pixels, reduced to {PIXEL_SIDE}×{PIXEL_SIDE}",
}


def width(kind: str) -> int:
    cells = SIDE // CELL
    hog = (cells - 1) ** 2 * 4 * BINS
    color = 3 * COLOR_BINS
    return {"hog_color": hog + color, "hog": hog, "color": color, "pixels": PIXEL_SIDE**2 * 3}[kind]


def hog(image: Image.Image) -> np.ndarray:
    """Histograms of gradient direction in 8×8 cells, normalized over 2×2 cell blocks."""
    gray = np.asarray(image.convert("L").resize((SIDE, SIDE)), dtype=np.float32) / 255
    gy, gx = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    index = np.minimum((angle / np.pi * BINS).astype(int), BINS - 1)
    cells = SIDE // CELL
    table = np.zeros((cells, cells, BINS), dtype=np.float32)
    rows, columns = np.indices(gray.shape) // CELL
    np.add.at(table, (rows, columns, index), magnitude)
    blocks = []
    for r in range(cells - 1):
        for c in range(cells - 1):
            block = table[r:r + 2, c:c + 2].ravel()
            blocks.append(block / np.sqrt(np.sum(block**2) + 1e-6))
    return np.concatenate(blocks)


def color(image: Image.Image) -> np.ndarray:
    values = np.asarray(image.convert("RGB").resize((SIDE, SIDE)))
    return np.concatenate(
        [np.bincount(values[..., c].ravel() // (256 // COLOR_BINS), minlength=COLOR_BINS) for c in range(3)]
    ).astype(np.float32) / (SIDE * SIDE)


def extract(image: Image.Image, kind: str, normalization: dict) -> np.ndarray:
    """One feature vector from an image that already went through the deterministic transforms."""
    if kind == "pixels":
        values = np.asarray(image.convert("RGB").resize((PIXEL_SIDE, PIXEL_SIDE)), dtype=np.float32) / 255
        mean = np.asarray(normalization["mean"], dtype=np.float32)
        std = np.asarray(normalization["std"], dtype=np.float32)
        return ((values - mean) / std).ravel()
    if kind == "hog":
        return hog(image)
    if kind == "color":
        return color(image)
    return np.concatenate([hog(image), color(image)])
