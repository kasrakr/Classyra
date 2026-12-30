"""The theoretical distributions: parameters, curves, moments, sampling and interval probability.

Conventions (they differ between textbooks, so they are stated in each entry's `note`):
geometric counts trials up to and including the first success; negative binomial counts
failures before the r-th success; exponential takes a rate; gamma and Weibull take shape and scale.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


class BadParameters(ValueError):
    pass


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: float
    min: float
    max: float
    integer: bool = False


@dataclass(frozen=True)
class Spec:
    key: str
    name: str
    discrete: bool
    params: tuple[Param, ...]
    note: str
    make: object  # params -> frozen SciPy distribution


def P(name, label, default, lo, hi, integer=False):
    return Param(name, label, default, lo, hi, integer)


prob = lambda default=0.5, lo=0.0: P("p", "Success probability p", default, lo, 1.0)
positive = lambda name, label, default: P(name, label, default, 0.01, 1000)
location = lambda name, label, default: P(name, label, default, -1e6, 1e6)

SPECS = {
    s.key: s
    for s in [
        Spec("bernoulli", "Bernoulli", True, (prob(),), "One trial: 1 is success, 0 is failure.",
             lambda a: stats.bernoulli(a["p"])),
        Spec("binomial", "Binomial", True, (P("n", "Trials n", 10, 1, 1000, True), prob()),
             "Number of successes in n independent trials.", lambda a: stats.binom(int(a["n"]), a["p"])),
        Spec("poisson", "Poisson", True, (P("mu", "Rate λ", 4, 0.01, 1000),), "Number of events in one interval.",
             lambda a: stats.poisson(a["mu"])),
        Spec("geometric", "Geometric", True, (prob(0.3, 0.001),),
             "Trials up to and including the first success, so the smallest value is 1.", lambda a: stats.geom(a["p"])),
        Spec("discrete_uniform", "Discrete uniform", True,
             (P("low", "Lowest value a", 1, -10000, 10000, True), P("high", "Highest value b", 6, -10000, 10000, True)),
             "Every integer from a to b, both included, is equally likely.",
             lambda a: stats.randint(int(a["low"]), int(a["high"]) + 1)),
        Spec("negative_binomial", "Negative binomial", True,
             (P("r", "Successes r", 3, 0.01, 1000), prob(0.5, 0.001)),
             "Failures before the r-th success. A non-integer r is allowed.", lambda a: stats.nbinom(a["r"], a["p"])),
        Spec("normal", "Normal", False, (location("mu", "Mean μ", 0), positive("sigma", "Standard deviation σ", 1)),
             "Parameterized by standard deviation, not variance.", lambda a: stats.norm(a["mu"], a["sigma"])),
        Spec("uniform", "Uniform", False, (location("low", "Lower end a", 0), location("high", "Upper end b", 1)),
             "Constant density between a and b.", lambda a: stats.uniform(a["low"], a["high"] - a["low"])),
        Spec("exponential", "Exponential", False, (positive("rate", "Rate λ", 1),), "The mean is 1/λ.",
             lambda a: stats.expon(scale=1 / a["rate"])),
        Spec("gamma", "Gamma", False, (positive("shape", "Shape k", 2), positive("scale", "Scale θ", 1)),
             "Shape and scale (scale = 1/rate).", lambda a: stats.gamma(a["shape"], scale=a["scale"])),
        Spec("beta", "Beta", False, (positive("a", "Shape α", 2), positive("b", "Shape β", 5)),
             "Defined on 0 to 1.", lambda a: stats.beta(a["a"], a["b"])),
        Spec("chi_square", "Chi-square", False, (positive("df", "Degrees of freedom k", 4),),
             "Sum of k squared standard normals when k is an integer.", lambda a: stats.chi2(a["df"])),
        Spec("student_t", "Student's t", False, (positive("df", "Degrees of freedom ν", 5),),
             "Centered at 0. Heavy tails: low ν has no mean or variance.", lambda a: stats.t(a["df"])),
        Spec("f", "F", False, (positive("d1", "Numerator df d₁", 5), positive("d2", "Denominator df d₂", 10)),
             "Ratio of two scaled chi-square variables.", lambda a: stats.f(a["d1"], a["d2"])),
        Spec("log_normal", "Log-normal", False,
             (location("mu", "Mean of ln X (μ)", 0), positive("sigma", "Std. dev. of ln X (σ)", 0.5)),
             "μ and σ describe the logarithm of X, not X itself.",
             lambda a: stats.lognorm(a["sigma"], scale=math.exp(a["mu"]))),
        Spec("weibull", "Weibull", False, (positive("shape", "Shape k", 1.5), positive("scale", "Scale λ", 1)),
             "Shape below 1 means a falling hazard rate; above 1, rising.",
             lambda a: stats.weibull_min(a["shape"], scale=a["scale"])),
    ]
}


def resolve(key: str, params: dict):
    """Validate parameters and return (spec, complete parameters, frozen distribution)."""
    spec = SPECS.get(key)
    if spec is None:
        raise BadParameters(f"Unknown distribution: {key}")
    unknown = set(params) - {p.name for p in spec.params}
    if unknown:
        raise BadParameters(f"{spec.name} has no parameter called {', '.join(sorted(unknown))}.")
    values = {}
    for p in spec.params:
        value = float(params.get(p.name, p.default))
        if not math.isfinite(value) or not p.min <= value <= p.max:
            raise BadParameters(f"{p.label} must be between {p.min:g} and {p.max:g}.")
        if p.integer and value != int(value):
            raise BadParameters(f"{p.label} must be a whole number.")
        values[p.name] = value
    if "low" in values:
        if values["high"] < values["low"] or (not spec.discrete and values["high"] == values["low"]):
            raise BadParameters("The upper end must be above the lower end.")
    return spec, values, spec.make(values)


def finite(value) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _moments(key: str, values: dict, dist) -> tuple[dict, list[str]]:
    mean, var = (float(v) for v in dist.stats(moments="mv"))
    notes = []
    mean_note = var_note = None
    if key == "student_t":
        df = values["df"]
        if df <= 1:
            mean, var, mean_note, var_note = math.nan, math.nan, "undefined", "undefined"
        elif df <= 2:
            var, var_note = math.inf, "infinite"
    if key == "f":
        d2 = values["d2"]
        if d2 <= 2:
            mean, var, mean_note, var_note = math.nan, math.nan, "undefined", "undefined"
        elif d2 <= 4:
            var, var_note = math.inf, "infinite" if d2 > 2 else "undefined"
    if mean_note:
        notes.append(f"The mean is {mean_note} for these parameters.")
    if var_note:
        notes.append(f"The variance is {var_note} for these parameters.")
    std = math.sqrt(var) if math.isfinite(var) and var >= 0 else math.nan
    return {"mean": finite(mean), "variance": finite(var), "std": finite(std)}, notes


def support_range(dist, discrete: bool) -> tuple[float, float]:
    """A window that holds nearly all of the probability."""
    low, high = dist.support()
    tail = 0.001 if discrete else 0.005
    a, b = float(dist.ppf(tail)), float(dist.ppf(1 - tail))
    if math.isfinite(low) and a - low < 0.15 * (b - a):
        a = float(low)
    if math.isfinite(high) and high - b < 0.15 * (b - a):
        b = float(high)
    return a, b


def curve(key: str, params: dict, window: tuple[float, float] | None = None) -> dict:
    spec, values, dist = resolve(key, params)
    a, b = window or support_range(dist, spec.discrete)
    if spec.discrete:
        a, b = math.floor(a), math.ceil(b)
        step = max(1, math.ceil((b - a + 1) / 600))
        x = np.arange(a, b + 1, step, dtype=float)
        density = dist.pmf(x)
    else:
        if b <= a:
            b = a + 1
        x = np.linspace(a, b, 401)
        density = dist.pdf(x)
    moments, notes = _moments(key, values, dist)
    if not spec.discrete and not np.isfinite(density).all():
        notes.append("The density grows without bound at an end of the range; that point is not drawn.")
    return {
        "key": key,
        "name": spec.name,
        "discrete": spec.discrete,
        "params": values,
        "note": spec.note,
        "x": [float(v) for v in x],
        "density": [finite(v) for v in density],
        "cdf": [finite(v) for v in dist.cdf(x)],
        "moments": moments,
        "notes": notes,
    }


def interval(key: str, params: dict, low: float | None, high: float | None) -> float:
    """P(low ≤ X ≤ high). Both ends count, which matters for discrete distributions."""
    spec, _, dist = resolve(key, params)
    if low is not None and high is not None and high < low:
        raise BadParameters("The upper bound is below the lower bound.")
    upper = 1.0 if high is None else float(dist.cdf(math.floor(high) if spec.discrete else high))
    if low is None:
        lower = 0.0
    else:
        lower = float(dist.cdf(math.ceil(low) - 1 if spec.discrete else low))
    return max(0.0, min(1.0, upper - lower))


def sample(key: str, params: dict, size: int, seed: int) -> dict:
    spec, _, dist = resolve(key, params)
    values = np.asarray(dist.rvs(size=size, random_state=np.random.default_rng(seed)), dtype=float)
    if spec.discrete:
        unique, counts = np.unique(values, return_counts=True)
        if len(unique) <= 200:
            histogram = {"x": unique.tolist(), "y": (counts / size).tolist(), "width": 1.0}
        else:
            histogram = _histogram(values, values.min(), values.max(), False)
    else:
        a, b = support_range(dist, False)
        histogram = _histogram(values, a, b, True)
    return {
        "size": size,
        "seed": seed,
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if size > 1 else None,
        "min": float(values.min()),
        "max": float(values.max()),
        "histogram": histogram,
        "preview": [float(v) for v in values[:20]],
    }


def _histogram(values: np.ndarray, a: float, b: float, density: bool) -> dict:
    """Heights are shares of all draws; with `density` they are divided by the bin width."""
    counts, edges = np.histogram(values, bins=40, range=(a, b if b > a else a + 1))
    width = float(edges[1] - edges[0])
    heights = counts / len(values) / (width if density else 1)
    return {"x": ((edges[:-1] + edges[1:]) / 2).tolist(), "y": heights.tolist(), "width": width}


def catalog() -> list[dict]:
    return [
        {"key": s.key, "name": s.name, "discrete": s.discrete, "note": s.note,
         "params": [p.__dict__ for p in s.params]}
        for s in SPECS.values()
    ]
