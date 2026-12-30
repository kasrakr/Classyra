"""Parameter estimation. Nothing here says whether a fit is any good: see gof.py."""

import numpy as np
from scipy import optimize, stats

from classyra.analysis import columns, distributions

FITTABLE = [
    "normal", "log_normal", "exponential", "gamma", "weibull", "beta", "uniform",
    "bernoulli", "binomial", "poisson", "geometric", "negative_binomial", "discrete_uniform",
]


class CannotFit(ValueError):
    pass


def unsuitable(key: str, values: np.ndarray, trials: int | None = None) -> str | None:
    """Why this distribution cannot describe these values, or None."""
    if key not in FITTABLE:
        return "This distribution is used as a sampling distribution in tests; Classyra does not fit it to data."
    spec = distributions.SPECS[key]
    if len(values) < 2 or len(np.unique(values)) < 2:
        return "At least two different values are needed."
    if spec.discrete and not columns.is_integral(values):
        return f"{spec.name} describes whole numbers, and this column has fractions."
    low, high = values.min(), values.max()
    if key in ("log_normal", "gamma", "weibull") and low <= 0:
        return f"{spec.name} needs values above 0; the smallest is {low:g}."
    if key == "exponential" and low < 0:
        return f"Exponential needs values of 0 or more; the smallest is {low:g}."
    if key == "beta" and (low <= 0 or high >= 1):
        return "Beta needs values strictly between 0 and 1."
    if key in ("poisson", "negative_binomial", "binomial") and low < 0:
        return f"{spec.name} counts from 0; there are negative values."
    if key == "geometric" and low < 1:
        return "Geometric counts trials from 1; there are smaller values."
    if key == "bernoulli" and not set(np.unique(values)) <= {0.0, 1.0}:
        return "Bernoulli needs values that are only 0 or 1."
    if key == "binomial":
        if trials is None:
            return "Give the number of trials n. It is known from how the data was collected, not estimated here."
        if high > trials:
            return f"A value of {high:g} is larger than n = {trials}."
    if key == "negative_binomial" and values.var(ddof=1) <= values.mean():
        return "The variance is not above the mean, so a negative binomial cannot be estimated; consider Poisson."
    return None


def estimate(key: str, values: np.ndarray, trials: int | None = None) -> tuple[dict, int]:
    """Returns (parameters, how many were estimated). Maximum likelihood throughout."""
    reason = unsuitable(key, values, trials)
    if reason:
        raise CannotFit(reason)
    mean = float(values.mean())
    if key == "normal":
        params, count = {"mu": mean, "sigma": float(values.std())}, 2
    elif key == "log_normal":
        logs = np.log(values)
        params, count = {"mu": float(logs.mean()), "sigma": float(logs.std())}, 2
    elif key == "exponential":
        params, count = {"rate": 1 / mean}, 1
    elif key == "gamma":
        shape, _, scale = stats.gamma.fit(values, floc=0)
        params, count = {"shape": shape, "scale": scale}, 2
    elif key == "weibull":
        shape, _, scale = stats.weibull_min.fit(values, floc=0)
        params, count = {"shape": shape, "scale": scale}, 2
    elif key == "beta":
        a, b, _, _ = stats.beta.fit(values, floc=0, fscale=1)
        params, count = {"a": a, "b": b}, 2
    elif key in ("uniform", "discrete_uniform"):
        params, count = {"low": float(values.min()), "high": float(values.max())}, 2
    elif key == "bernoulli":
        params, count = {"p": mean}, 1
    elif key == "binomial":
        params, count = {"n": trials, "p": mean / trials}, 1
    elif key == "poisson":
        params, count = {"mu": mean}, 1
    elif key == "geometric":
        params, count = {"p": 1 / mean}, 1
    else:
        total, n = values.sum(), len(values)

        def negative_log_likelihood(log_r):
            r = np.exp(log_r)
            return -stats.nbinom.logpmf(values, r, r / (r + total / n)).sum()

        r = float(np.exp(optimize.minimize_scalar(negative_log_likelihood, bounds=(-4.6, 6.9), method="bounded").x))
        params, count = {"r": r, "p": r / (r + mean)}, 2
    params = {k: float(v) for k, v in params.items()}
    spec = distributions.SPECS[key]
    for p in spec.params:
        if not p.min <= params[p.name] <= p.max:
            raise CannotFit(f"The estimate of {p.label} ({params[p.name]:.4g}) is outside the supported range. Rescale the column.")
    return params, count


def fit(key: str, values: np.ndarray, trials: int | None = None) -> dict:
    params, estimated = estimate(key, values, trials)
    spec, params, dist = distributions.resolve(key, params)
    log_density = dist.logpmf(values) if spec.discrete else dist.logpdf(values)
    log_likelihood = float(np.sum(log_density))
    return {
        "key": key,
        "name": spec.name,
        "params": params,
        "estimated": estimated,
        "method": "Maximum likelihood",
        "log_likelihood": distributions.finite(log_likelihood),
        "aic": distributions.finite(2 * estimated - 2 * log_likelihood),
    }
