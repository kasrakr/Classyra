"""Statistical correctness, checked against closed forms and known behaviour."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from classyra.analysis import columns, distributions, fitting, gof


def test_all_sixteen_distributions_give_curves_moments_and_samples():
    assert len(distributions.SPECS) == 16
    for key, spec in distributions.SPECS.items():
        curve = distributions.curve(key, {})
        assert curve["moments"]["mean"] is not None and curve["moments"]["variance"] is not None
        assert all(b >= a - 1e-12 for a, b in zip(curve["cdf"], curve["cdf"][1:]))
        drawn = distributions.sample(key, {}, 20000, seed=1)
        assert drawn["mean"] == pytest.approx(curve["moments"]["mean"], abs=0.1 * curve["moments"]["std"] + 0.02), key
        assert distributions.interval(key, {}, None, None) == pytest.approx(1)


def test_closed_forms_and_discrete_interval_ends():
    assert distributions.interval("binomial", {"n": 4, "p": 0.5}, 1, 3) == pytest.approx(14 / 16)
    assert distributions.interval("discrete_uniform", {"low": 1, "high": 6}, 2, 2) == pytest.approx(1 / 6)
    assert distributions.interval("geometric", {"p": 0.5}, 1, 2) == pytest.approx(0.75)
    assert distributions.curve("exponential", {"rate": 4})["moments"] == {"mean": 0.25, "variance": 0.0625, "std": 0.25}
    assert distributions.curve("negative_binomial", {"r": 3, "p": 0.5})["moments"]["mean"] == pytest.approx(3)


def test_undefined_and_infinite_moments_are_said_not_invented():
    cauchy = distributions.curve("student_t", {"df": 1})
    assert cauchy["moments"]["mean"] is None and "undefined" in " ".join(cauchy["notes"])
    heavy = distributions.curve("student_t", {"df": 2})
    assert heavy["moments"]["mean"] == 0 and "infinite" in " ".join(heavy["notes"])
    assert distributions.curve("f", {"d1": 3, "d2": 2})["moments"]["mean"] is None


def test_bad_parameters_are_rejected():
    for key, params in [("uniform", {"low": 2, "high": 1}), ("binomial", {"n": 2.5}), ("normal", {"sigma": 0}),
                        ("bernoulli", {"p": 1.5}), ("normal", {"nope": 1})]:
        with pytest.raises(distributions.BadParameters):
            distributions.resolve(key, params)


def by_test(report):
    return {r["test"]: r for r in report["results"]}


def test_estimated_parameters_use_the_bootstrap_not_the_textbook_ks_value():
    values = np.random.default_rng(3).normal(10, 2, 200)
    result = by_test(gof.run(values, "normal"))["ks"]
    naive = stats.kstest(values, stats.norm(values.mean(), values.std()).cdf).pvalue
    assert "bootstrap" in result["method"] and result["p_value"] < naive
    given = by_test(gof.run(values, "normal", {"mu": 10, "sigma": 2}))["ks"]
    assert given["p_value"] == pytest.approx(stats.kstest(values, stats.norm(10, 2).cdf).pvalue)


def test_clear_misfit_is_detected_by_every_applicable_test():
    values = np.random.default_rng(0).exponential(1, 400)
    for result in gof.run(values, "normal")["results"]:
        assert result["status"] == "ok" and result["p_value"] < 0.01, result


@pytest.mark.parametrize(
    "values,key,test,phrase",
    [
        (np.random.default_rng(0).normal(size=6000), "normal", "shapiro_wilk", "not reliable"),
        (np.random.default_rng(0).normal(size=50), "gamma", "shapiro_wilk", "needs values above 0"),
        (np.random.default_rng(0).poisson(4, 100).astype(float), "poisson", "ks", "continuous"),
        (np.random.default_rng(0).normal(size=12), "normal", "chi_square", "At least 20"),
        (np.random.default_rng(0).normal(size=100), "poisson", "chi_square", "whole numbers"),
        (np.random.default_rng(0).uniform(size=100), "uniform", "ks", "not informative"),
        (np.random.default_rng(0).gamma(2, 1, 100), "gamma", "shapiro_wilk", "only tests normality"),
        (np.ones(30), "normal", "anderson_darling", "two different values"),
    ],
)
def test_unsupported_tests_explain_themselves(values, key, test, phrase):
    result = by_test(gof.run(values, key))[test]
    assert result["status"] == "not_applicable" and result["p_value"] is None
    assert phrase in result["reason"]


def test_chi_square_respects_expected_counts():
    values = np.random.default_rng(1).poisson(2.5, 300).astype(float)
    result = by_test(gof.run(values, "poisson"))["chi_square"]
    assert result["status"] == "ok" and min(b["expected"] for b in result["bins"]) >= 5
    assert sum(b["observed"] for b in result["bins"]) == 300
    assert sum(b["expected"] for b in result["bins"]) == pytest.approx(300)
    assert "lies between" in " ".join(result["notes"])


def test_every_fittable_distribution_recovers_its_parameters():
    truth = {"binomial": {"n": 12, "p": 0.4}, "negative_binomial": {"r": 4, "p": 0.4}}
    for key in fitting.FITTABLE:
        _, params, dist = distributions.resolve(key, truth.get(key, {}))
        values = np.asarray(dist.rvs(size=20000, random_state=np.random.default_rng(5)), dtype=float)
        estimate, _ = fitting.estimate(key, values, trials=12)
        for name, value in params.items():
            assert estimate[name] == pytest.approx(value, rel=0.08, abs=0.05), (key, name)


def test_describe_and_refusals_for_plots():
    described = columns.describe_numeric(pd.Series(["1", "2", "2", None, "10"]))
    assert described["count"] == 4 and described["missing"] == 1 and described["skewness"] > 0
    assert columns.describe_numeric(pd.Series([5, 5, 5, 5]))["skewness"] is None
    assert not columns.kde(pd.Series([1, 2, 3] * 20))["available"]
    assert not columns.qq(pd.Series([1.0, 2, 3, 4]), "poisson", {})["available"]
    assert columns.qq(pd.Series(np.arange(50.0)), "normal", {"mu": 25, "sigma": 14})["available"]
    assert math.isfinite(sum(columns.qq(pd.Series(np.arange(50.0)), "normal", {})["theoretical"]))
