"""Describe a real column: summaries, histograms, frequencies, KDE and Q-Q points."""

import math

import numpy as np
import pandas as pd
from scipy import stats

from classyra.analysis import distributions

QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
KDE_SAMPLE = 5000


def clean(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return values[np.isfinite(values)]


def is_integral(values: np.ndarray) -> bool:
    return bool(len(values)) and bool(np.all(values == np.round(values)))


def describe_categorical(series: pd.Series) -> dict:
    present = series.dropna().astype(str)
    counts = present.value_counts()
    top = counts.head(30)
    return {
        "kind": "categorical",
        "count": int(len(present)),
        "missing": int(len(series) - len(present)),
        "unique": int(len(counts)),
        "frequencies": [{"value": str(k)[:120], "count": int(v)} for k, v in top.items()],
        "other": int(counts.iloc[30:].sum()),
    }


def describe_numeric(series: pd.Series) -> dict:
    values = clean(series)
    n = len(values)
    result: dict = {
        "kind": "numeric",
        "count": n,
        "missing": int(len(series) - n),
        "unique": int(len(np.unique(values))),
        "notes": [],
    }
    if not n:
        result["notes"].append("There are no numbers in this column.")
        return result
    constant = result["unique"] == 1
    result.update(
        mean=float(values.mean()),
        std=float(values.std(ddof=1)) if n > 1 else None,
        min=float(values.min()),
        max=float(values.max()),
        quantiles=[{"q": q, "value": float(np.quantile(values, q))} for q in QUANTILES],
        skewness=None if constant or n < 3 else float(stats.skew(values, bias=False)),
        kurtosis=None if constant or n < 4 else float(stats.kurtosis(values, bias=False)),
        integral=is_integral(values),
    )
    if constant:
        result["notes"].append("Every value is the same, so skewness and kurtosis have no meaning.")
    elif n < 20:
        result["notes"].append("With fewer than 20 values, skewness and kurtosis are very unstable.")

    if result["integral"] and result["unique"] <= 60:
        unique, counts = np.unique(values, return_counts=True)
        result["histogram"] = {"x": unique.tolist(), "y": counts.tolist(), "width": 1.0, "discrete": True}
    elif constant:
        result["histogram"] = {"x": [float(values[0])], "y": [n], "width": 1.0, "discrete": True}
    else:
        edges = np.histogram_bin_edges(values, bins="fd")
        if len(edges) > 61 or len(edges) < 6:
            edges = np.histogram_bin_edges(values, bins=min(60, max(5, len(edges) - 1)))
        counts, edges = np.histogram(values, bins=edges)
        result["histogram"] = {
            "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
            "y": counts.tolist(),
            "width": float(edges[1] - edges[0]),
            "discrete": False,
        }
    return result


def kde(series: pd.Series, seed: int = 0) -> dict:
    values = clean(series)
    unique = len(np.unique(values))
    if len(values) < 10 or unique < 10:
        return {"available": False, "reason": "A density estimate needs at least 10 distinct values."}
    if is_integral(values) and unique <= 30:
        return {"available": False, "reason": "These are a few whole numbers. A smooth density would suggest values between them."}
    note = None
    if len(values) > KDE_SAMPLE:
        values = np.random.default_rng(seed).choice(values, KDE_SAMPLE, replace=False)
        note = f"Estimated from a random {KDE_SAMPLE:,} of the values."
    estimate = stats.gaussian_kde(values)
    x = np.linspace(values.min(), values.max(), 200)
    boundary = "A Gaussian kernel smears probability past hard limits such as zero."
    return {"available": True, "x": x.tolist(), "y": estimate(x).tolist(),
            "note": f"{note} {boundary}" if note else boundary}


def qq(series: pd.Series, key: str, params: dict) -> dict:
    values = np.sort(clean(series))
    spec, resolved, dist = distributions.resolve(key, params)
    if len(values) < 3:
        return {"available": False, "reason": "A Q-Q plot needs at least 3 values."}
    if spec.discrete:
        return {"available": False, "reason": "Q-Q plots are read for continuous distributions; a discrete one gives misleading steps."}
    n = len(values)
    positions = np.arange(n) if n <= 500 else np.unique(np.linspace(0, n - 1, 500).round().astype(int))
    theoretical = dist.ppf((positions + 1 - 0.375) / (n + 0.25))  # Blom plotting positions
    keep = np.isfinite(theoretical)
    return {
        "available": True,
        "distribution": spec.name,
        "theoretical": theoretical[keep].tolist(),
        "sample": values[positions][keep].tolist(),
        "line": [float(min(theoretical[keep].min(), values[0])), float(max(theoretical[keep].max(), values[-1]))],
    }


def json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value
