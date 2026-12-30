"""Seeded synthetic tabular classification data."""

import numpy as np
import pandas as pd


def class_counts(samples: int, classes: int, weights: list[float] | None) -> list[int]:
    """Largest-remainder rounding, with at least one sample per class."""
    share = np.array(weights or [1.0] * classes, dtype=float)
    share = share / share.sum()
    spare = samples - classes
    exact = share * spare
    counts = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - counts), kind="stable")[: spare - counts.sum()]:
        counts[i] += 1
    return (counts + 1).tolist()


def generate(
    samples: int,
    features: int,
    classes: int,
    separation: float,
    noise: float,
    weights: list[float] | None,
    seed: int,
    distribution: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    counts = class_counts(samples, classes, weights)
    clusters = 3 if distribution == "mixture" else 1
    centres = rng.standard_normal((classes, clusters, features)) * separation
    labels = np.repeat(np.arange(classes), counts)
    cluster = rng.integers(0, clusters, samples)
    if distribution == "uniform":
        spread = rng.uniform(-np.sqrt(3), np.sqrt(3), (samples, features))  # unit variance
    else:
        spread = rng.standard_normal((samples, features))
    values = centres[labels, cluster] + spread * noise
    order = rng.permutation(samples)
    frame = pd.DataFrame(values[order], columns=[f"feature_{i + 1}" for i in range(features)])
    frame["label"] = [f"class_{i}" for i in labels[order]]
    return frame
