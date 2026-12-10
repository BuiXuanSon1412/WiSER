"""Sanity checks of mechanisms behind the online results. Not proofs."""

import numpy as np
import pytest
from conftest import PARAMS

from wiser.core.dual import dual_factor, dual_log_factor
from wiser.core.information import SampleExpectation, information
from wiser.core.parameters import ModelParams
from wiser.core.region import Region, RestrictedRegion
from wiser.methods.wiser_online import OnlineDetector


@pytest.fixture(scope="module")
def detector():
    region = Region(PARAMS[0])
    return OnlineDetector(RestrictedRegion(region, 0.15 * region.inradius), 0.75)


def test_safe_zone_bound(detector, rng):
    """thm:online-safezone: supp P in [-M, m] gives R_n <= rho / (1 - rho)."""
    params = detector.params
    grid = np.linspace(-params.M, params.m, 401)
    rho = max(float(dual_factor(grid, v, params).max())
              for v in detector.polygon.vertices)
    assert rho < 1
    x = rng.choice([-params.M, params.m, -0.3], size=(5, 400))
    x[:, ::2] = rng.uniform(-params.M, params.m, x[:, ::2].shape)
    detector.reset(5)
    for n in range(x.shape[1]):
        assert np.all(detector.step(x[:, n]) <= rho / (1 - rho) * (1 + 1e-9))


def test_restricted_mean_run_length_exceeds_threshold(detector, rng):
    x = rng.standard_t(3, size=(300, 300))
    result = detector.run(x, 20.0)
    run_length = np.where(result.censored[:, 0], 300, result.stopping_time[:, 0])
    assert run_length.mean() >= 20.0


def test_ons_learns_the_restricted_optimum_with_a_large_step_constant(rng):
    """Mechanics check: the achieved growth rate approaches I_Q^eta.

    This uses a gamma0 override; the manuscript's constant is far smaller and
    does not achieve this at practical sizes (implementation notes, I-25).
    """
    params = ModelParams(0.0, 4.0, 0.5)
    region = Region(params)
    inner = RestrictedRegion(region, 0.01 * region.inradius)
    benchmark = information(
        params, SampleExpectation(rng.normal(0.8, 0.7, 20_000)), eta=inner.eta).value
    detector = OnlineDetector(inner, 0.99, gamma0=0.5)
    x = rng.normal(0.8, 0.7, (50, 1500))
    detector.reset(50)
    total = 0.0
    for n in range(x.shape[1]):
        used = detector.lam.copy()
        detector.step(x[:, n])
        if n >= 500:
            total += float(dual_log_factor(x[:, n, None], used[:, None, :], params)
                           .mean())
    assert total / 1000 == pytest.approx(benchmark, rel=0.1)
