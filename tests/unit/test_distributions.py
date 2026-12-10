import math

import numpy as np
import pytest
from scipy.special import beta, gamma

from wiser.core.parameters import ModelParams
from wiser.distributions import (
    FAMILIES,
    Distribution,
    check_membership,
    load_instances,
)

EXAMPLES = [
    Distribution("pareto", {"alpha": 2.5}),
    Distribution("student_t", {"df": 1.8}),
    Distribution("lognormal", {"sigma": 1.0}),
    Distribution("lomax", {"alpha": 1.7}),
    Distribution("frechet", {"alpha": 2.2}),
    Distribution("burr12", {"c": 2.0, "d": 1.0}),
    Distribution("contaminated_normal", {"weight": 0.1, "inflation": 5.0}),
]


def closed_form(d, r):
    s = d.shape
    if d.family == "pareto":
        return s["alpha"] / (s["alpha"] - r)
    if d.family == "student_t":
        v = s["df"]
        return v ** (r / 2) * gamma((r + 1) / 2) * gamma((v - r) / 2) / (
            math.sqrt(math.pi) * gamma(v / 2))
    if d.family == "lognormal":
        return math.exp((r * s["sigma"]) ** 2 / 2)
    if d.family == "lomax":
        return gamma(r + 1) * gamma(s["alpha"] - r) / gamma(s["alpha"])
    if d.family == "frechet":
        return gamma(1 - r / s["alpha"])
    if d.family == "burr12":
        return s["d"] * beta(s["d"] - r / s["c"], 1 + r / s["c"])
    normal = 2 ** (r / 2) * gamma((r + 1) / 2) / math.sqrt(math.pi)
    return normal * (1 - s["weight"] + s["weight"] * s["inflation"] ** r)


def test_all_families_are_covered():
    assert {d.family for d in EXAMPLES} == set(FAMILIES)


@pytest.mark.parametrize("dist", EXAMPLES, ids=lambda d: d.family)
def test_moments_match_closed_forms(dist):
    for r in (1.0, 1.5, 0.95 * min(dist.tail_index, 3.0)):
        if r < dist.tail_index:
            assert dist.abs_moment(r) == pytest.approx(closed_form(dist, r), rel=1e-6)


@pytest.mark.parametrize("dist", EXAMPLES, ids=lambda d: d.family)
def test_infinite_moments_and_variance(dist):
    if math.isfinite(dist.tail_index):
        assert dist.abs_moment(dist.tail_index) == math.inf
    assert math.isinf(dist.variance()) == (dist.tail_index <= 2)


@pytest.mark.parametrize("dist", EXAMPLES, ids=lambda d: d.family)
def test_sampling_matches_the_law_and_extends_prefixes(dist):
    x = dist.sample(100_000, np.random.default_rng(1))
    assert np.all(np.isfinite(x))
    for t in (0.5, 2.0, 10.0):
        p = dist.sf_abs(t)
        assert np.mean(np.abs(x) > t) == pytest.approx(
            p, abs=5 * math.sqrt(p * (1 - p) / x.size) + 1e-5)
    short = dist.sample(7, np.random.default_rng(1))
    np.testing.assert_array_equal(short, x[:7])


def test_shifted_moment_matches_monte_carlo():
    dist = Distribution("lognormal", {"sigma": 0.5}, loc=-3.0, scale=2.0)
    x = dist.sample(400_000, np.random.default_rng(2))
    assert dist.abs_moment(1.5) == pytest.approx(np.mean(np.abs(x) ** 1.5), rel=0.01)
    assert dist.mean() == pytest.approx(x.mean(), abs=0.02)


def test_membership_and_registry(tmp_path):
    params = ModelParams(0.0, 4.0, 0.5)
    heavy = Distribution("student_t", {"df": 1.4})
    assert not check_membership(heavy, params, "pre")["satisfies_assumptions"]
    assert not Distribution("burr12", {"c": 0.5, "d": 6.0}).bounded_density
    assert len(load_instances("configs/distributions/example.yaml")) == 1
    assert load_instances("configs/distributions/tier3.yaml") == []
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "instances:\n- label: x\n  params: {m: 0, B: 4, epsilon: 0.5}\n"
        "  pre: {family: student_t, shape: {df: 3}, loc: 0.5}\n"
        "  post: {family: student_t, shape: {df: 3}, loc: 0.6}\n")
    with pytest.raises(ValueError, match="pre-change"):
        load_instances(bad)
    with pytest.raises(ValueError):
        Distribution("pareto", {"a": 1.0})
