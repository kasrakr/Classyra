"""Goodness-of-fit tests that refuse to run when their assumptions do not hold.

When parameters are estimated from the sample being tested, the textbook null distribution of the
Kolmogorov-Smirnov and Anderson-Darling statistics is wrong (p-values come out far too large). Those
p-values are computed here by parametric bootstrap: simulate from the fit, fit again, compare.
"""

import math

import numpy as np
from scipy import stats

from classyra.analysis import columns, distributions, fitting

BOOTSTRAP = 199
MAX_N = 2000
SHAPIRO_MAX = 5000
CAVEAT = (
    "A large p-value means this test found no evidence against the distribution with this much data. "
    "It does not show that the data follow it. With very large samples, tiny and harmless departures give small p-values."
)
TESTS = {
    "ks": "Kolmogorov-Smirnov",
    "anderson_darling": "Anderson-Darling",
    "chi_square": "Chi-square",
    "shapiro_wilk": "Shapiro-Wilk",
}


def _result(test: str, **extra) -> dict:
    return {"test": test, "name": TESTS[test], "status": "ok", "statistic": None, "p_value": None,
            "method": None, "notes": [], "reason": None, "bins": None, **extra}


def _refuse(test: str, reason: str) -> dict:
    return _result(test, status="not_applicable", reason=reason)


def ks_statistic(values: np.ndarray, dist) -> float:
    cdf = dist.cdf(np.sort(values))
    n = len(values)
    return float(max(np.max(np.arange(1, n + 1) / n - cdf), np.max(cdf - np.arange(n) / n)))


def ad_statistic(values: np.ndarray, dist) -> float:
    u = np.clip(dist.cdf(np.sort(values)), 1e-12, 1 - 1e-12)
    n = len(u)
    return float(-n - np.sum((2 * np.arange(1, n + 1) - 1) * (np.log(u) + np.log1p(-u[::-1]))) / n)


def _bootstrap_p(statistic, observed: float, key: str, params: dict, n: int, seed: int) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    _, _, dist = distributions.resolve(key, params)
    exceed = done = 0
    for _ in range(BOOTSTRAP):
        simulated = dist.rvs(size=n, random_state=rng)
        try:
            again, _count = fitting.estimate(key, simulated)
        except fitting.CannotFit:
            continue
        exceed += statistic(simulated, distributions.resolve(key, again)[2]) >= observed
        done += 1
    if done < BOOTSTRAP // 2:
        raise fitting.CannotFit("The fit failed on most simulated samples, so no p-value can be given.")
    return (exceed + 1) / (done + 1), done


def _empirical_test(test: str, values: np.ndarray, key: str, params: dict | None, seed: int) -> dict:
    """KS and Anderson-Darling. `params` is None when they must be estimated from these values."""
    spec = distributions.SPECS[key]
    if spec.discrete:
        return _refuse(test, "This test assumes a continuous distribution. Use the chi-square test for counts.")
    minimum = 8 if test == "anderson_darling" else 5
    if len(values) < minimum:
        return _refuse(test, f"At least {minimum} values are needed; there are {len(values)}.")
    notes = []
    if len(np.unique(values)) < 0.9 * len(values):
        notes.append("Many values are repeated (rounding or counts). The test assumes a continuous variable, so read it with caution.")
    statistic = ks_statistic if test == "ks" else ad_statistic
    if params is not None:
        observed = statistic(values, distributions.resolve(key, params)[2])
        if test == "ks":
            p = float(stats.kstwo.sf(observed, len(values)))
            method = "Standard null distribution (parameters given in advance)"
        else:
            rng = np.random.default_rng(seed)
            dist = distributions.resolve(key, params)[2]
            exceed = sum(statistic(dist.rvs(size=len(values), random_state=rng), dist) >= observed for _ in range(999))
            p, method = (exceed + 1) / 1000, "Monte Carlo, 999 samples (parameters given in advance)"
        notes.append("Valid only if the parameters were not chosen by looking at these values.")
        return _result(test, statistic=observed, p_value=p, method=method, notes=notes)

    if key == "uniform":
        return _refuse(test, "With the ends estimated as the smallest and largest value, the test is not informative. Give a and b in advance.")
    if len(values) > MAX_N:
        values = np.random.default_rng(seed).choice(values, MAX_N, replace=False)
        notes.append(f"Run on a random {MAX_N:,} of the values to keep the bootstrap affordable.")
    estimated, _count = fitting.estimate(key, values)
    observed = statistic(values, distributions.resolve(key, estimated)[2])
    p, done = _bootstrap_p(statistic, observed, key, estimated, len(values), seed)
    notes.append(
        "Parameters were estimated from the same values, so the textbook p-value would be too large. "
        "This one comes from refitting on simulated samples."
    )
    return _result(test, statistic=observed, p_value=p, method=f"Parametric bootstrap, {done} samples", notes=notes)


def _shapiro(values: np.ndarray, key: str, params: dict | None) -> dict:
    test = "shapiro_wilk"
    if key not in ("normal", "log_normal"):
        return _refuse(test, "Shapiro-Wilk only tests normality (or log-normality, through the logarithm).")
    if params is not None:
        return _refuse(test, "Shapiro-Wilk tests for any normal distribution; it cannot test one with a mean and spread given in advance.")
    if len(values) < 3:
        return _refuse(test, "At least 3 values are needed.")
    if len(values) > SHAPIRO_MAX:
        return _refuse(test, f"There are {len(values):,} values. Above {SHAPIRO_MAX:,} the Shapiro-Wilk p-value is not reliable. Look at the Q-Q plot.")
    if key == "log_normal":
        if values.min() <= 0:
            return _refuse(test, "Log-normal needs values above 0.")
        values = np.log(values)
    if np.ptp(values) == 0:
        return _refuse(test, "All values are identical.")
    result = stats.shapiro(values)
    notes = []
    if len(values) < 20:
        notes.append("With so few values the test has little power: it will miss clear departures.")
    if len(values) > 1000:
        notes.append("With this many values the test reacts to departures too small to matter. Check the Q-Q plot.")
    if len(np.unique(values)) < 0.9 * len(values):
        notes.append("Repeated values (rounding) can lower the p-value on their own.")
    return _result(test, statistic=float(result.statistic), p_value=float(result.pvalue),
                   method="Royston's approximation (3 to 5,000 values)", notes=notes)


def _bins_continuous(values: np.ndarray, dist) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    n = len(values)
    k = max(4, min(int(2 * n**0.4), n // 5, 50))
    cdf = dist.cdf(values)
    index = np.minimum((cdf * k).astype(int), k - 1)
    observed = np.bincount(index, minlength=k)
    edges = dist.ppf(np.linspace(0, 1, k + 1))
    labels = [f"{edges[i]:.4g} to {edges[i + 1]:.4g}" for i in range(k)]
    how = f"{k} bins that are equally likely under the fitted distribution, so each expects {n / k:.1f} values."
    return observed, np.full(k, n / k), labels, how


def _bins_discrete(values: np.ndarray, dist) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """One bin per whole number, merged from both ends until every expected count is at least 5."""
    n = len(values)
    low = int(max(dist.support()[0], min(values.min(), dist.ppf(0.0005))))
    high = int(max(values.max(), dist.ppf(0.9995)))
    if high - low > 5000:
        raise fitting.CannotFit("The counts span too wide a range for a chi-square test.")
    groups: list[list] = []  # [first, last, expected]
    pending_first, pending = low, 0.0
    for k in range(low, high + 1):
        pending += n * float(dist.pmf(k))
        if pending >= 5:
            groups.append([pending_first, k, pending])
            pending_first, pending = k + 1, 0.0
    if not groups:
        return np.array([n]), np.array([float(n)]), ["all"], "All values fall in one bin."
    groups[0][2] += n * float(dist.cdf(low - 1))
    tail = n - sum(g[2] for g in groups)  # everything above the last full bin
    groups[-1][2] += max(tail, 0.0)
    observed, labels = [], []
    for i, (first, last, _) in enumerate(groups):
        lower = -math.inf if i == 0 else first
        upper = math.inf if i == len(groups) - 1 else last
        observed.append(int(np.sum((values >= lower) & (values <= upper))))
        if i == 0:
            labels.append(f"≤ {last}")
        elif i == len(groups) - 1:
            labels.append(f"≥ {first}")
        else:
            labels.append(str(first) if first == last else f"{first}–{last}")
    expected = np.array([g[2] for g in groups])
    return np.array(observed), expected, labels, "Neighbouring counts are merged until each bin expects at least 5 values."


def _chi_square(values: np.ndarray, key: str, params: dict | None, trials: int | None) -> dict:
    test = "chi_square"
    spec = distributions.SPECS[key]
    estimated_count = 0
    if len(values) < 20:
        return _refuse(test, f"At least 20 values are needed for bins with 5 expected each; there are {len(values)}.")
    if params is None:
        params, estimated_count = fitting.estimate(key, values, trials)
        if key in ("uniform", "discrete_uniform"):
            return _refuse(test, "With the ends taken from the data, the usual reference distribution does not apply. Give the ends in advance.")
    _, params, dist = distributions.resolve(key, params)
    if spec.discrete and not columns.is_integral(values):
        return _refuse(test, f"{spec.name} describes whole numbers, and this column has fractions.")
    observed, expected, labels, how = (_bins_discrete if spec.discrete else _bins_continuous)(values, dist)
    if np.any((expected == 0) & (observed > 0)):
        return _refuse(test, "Some values are impossible under this distribution.")
    k = len(observed)
    df = k - 1 - estimated_count
    if df < 1:
        return _refuse(test, f"Only {k} bins have enough expected values, which leaves no degrees of freedom after estimating {estimated_count} parameter(s).")
    if expected.min() < 5 - 1e-9:
        return _refuse(test, f"An expected count is {expected.min():.1f}, below the 5 the approximation needs.")
    statistic = float(np.sum((observed - expected) ** 2 / expected))
    p = float(stats.chi2.sf(statistic, df))
    notes = [how]
    method = f"Chi-square with {df} degrees of freedom"
    if estimated_count:
        upper = float(stats.chi2.sf(statistic, k - 1))
        notes.append(
            f"Parameters were estimated from the individual values rather than the bin counts, so the true p-value "
            f"lies between {p:.4g} and {upper:.4g}. The smaller one is shown as the headline."
        )
    bins = [{"label": lab, "observed": int(o), "expected": float(e)} for lab, o, e in zip(labels, observed, expected)]
    return _result(test, statistic=statistic, p_value=p, method=method, notes=notes, bins=bins)


def run(values: np.ndarray, key: str, params: dict | None = None, trials: int | None = None, seed: int = 0) -> dict:
    """Every test, each either run or explained. `params` None means: estimate them from `values`."""
    spec = distributions.SPECS.get(key)
    if spec is None:
        raise distributions.BadParameters(f"Unknown distribution: {key}")
    reason = None
    if params is None:
        reason = fitting.unsuitable(key, values, trials)
    else:
        _, params, _dist = distributions.resolve(key, params)
    results = []
    for test in TESTS:
        if reason:
            results.append(_refuse(test, reason))
            continue
        try:
            if test == "chi_square":
                results.append(_chi_square(values, key, params, trials))
            elif test == "shapiro_wilk":
                results.append(_shapiro(values, key, params))
            else:
                results.append(_empirical_test(test, values, key, params, seed))
        except fitting.CannotFit as error:
            results.append(_refuse(test, str(error)))
    return {"distribution": spec.name, "n": int(len(values)), "estimated": params is None,
            "caveat": CAVEAT, "results": results}
