import math

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

from wiser.core.dual import dual_factor
from wiser.core.information import (
    DensityExpectation,
    SampleExpectation,
    information,
)
from wiser.core.parameters import ModelParams
from wiser.core.region import Region

PARAMS = ModelParams(m=0.0, B=4.0, epsilon=0.5)


def q_expectation():
    dist = stats.norm(loc=0.8, scale=0.7)
    return dist, DensityExpectation(dist.pdf, points=(0.8,))


def test_pre_change_factor_has_mean_at_most_one(params, rng):
    """Numerical sanity check of E_P h <= 1 (not a proof)."""
    region = Region(params)
    # two-point laws with mean <= m and moment <= B
    x = np.array([params.m - 0.5 * (params.M + params.m), params.m])
    assert np.mean(np.abs(x) ** params.p) <= params.B
    for _ in range(200):
        lam = rng.random(2) * [region.lambda1_max, region.lambda2_max]
        if region.contains(lam):
            assert dual_factor(x, lam, params).mean() <= 1 + 1e-12


def test_integration_agrees_with_independent_optimizer_and_monte_carlo(rng):
    dist, expectation = q_expectation()
    result = information(PARAMS, expectation)
    assert result.converged and result.value > 0

    region = Region(PARAMS)
    samples = dist.rvs(200_000, random_state=rng)

    def negative(lam):
        h = 1 + lam[0] * samples - lam[1] * (PARAMS.B - np.abs(samples) ** PARAMS.p)
        return -np.mean(np.log(np.maximum(h, 1e-300)))

    reference = minimize(
        negative, region.centre, method="SLSQP", bounds=[(0, None), (1e-9, None)],
        constraints={"type": "ineq", "fun": lambda x: region.min_factor(np.abs(x))},
        options={"ftol": 1e-12},
    )
    monte_carlo = information(PARAMS, SampleExpectation(samples))
    assert monte_carlo.value == pytest.approx(-reference.fun, abs=1e-6)
    assert abs(monte_carlo.value - result.value) < 5 * monte_carlo.error


def test_null_law_has_zero_information():
    # Regression: the integrator once stepped over the mass left of zero and
    # reported a positive value for this pre-change law.
    dist = stats.norm(loc=-0.3, scale=0.5)
    result = information(PARAMS, DensityExpectation(dist.pdf))
    assert result.value == pytest.approx(0.0, abs=1e-8)


def test_restriction_is_monotone_in_eta():
    _, expectation = q_expectation()
    full = information(PARAMS, expectation).value
    radius = Region(PARAMS).inradius
    values = []
    for fraction in (0.1, 0.01, 0.001):
        result = information(PARAMS, expectation, eta=fraction * radius)
        assert result.converged
        assert result.distance_to_boundary >= fraction * radius * (1 - 1e-6)
        values.append(result.value)
    assert values[0] <= values[1] + 1e-7 <= values[2] + 2e-7 <= full + 3e-7
    assert math.isclose(values[2], full, rel_tol=0.02)
