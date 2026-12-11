import numpy as np
import pytest
from conftest import PARAMS

from wiser.core.dual import dual_factor, dual_gradient
from wiser.core.polygon import InscribedPolygon
from wiser.core.region import Region, RestrictedRegion
from wiser.methods.wiser_online import (
    OnlineDetector,
    curvature_discount,
    sqrt_log_window,
)


@pytest.fixture(scope="module")
def setup():
    region = Region(PARAMS[0])
    inner = RestrictedRegion(region, 0.15 * region.inradius)
    return inner, InscribedPolygon(inner)


def make(setup, discount=0.75, **kwargs):
    inner, polygon = setup
    return OnlineDetector(inner, discount, polygon=polygon, **kwargs)


def test_schedule():
    assert sqrt_log_window(1000) == 3
    assert curvature_discount(1e5, sqrt_log_window) == 0.75
    with pytest.raises(ValueError):
        curvature_discount(2.0, sqrt_log_window)  # W = 1 gives beta = 0


def test_matches_a_direct_implementation_of_the_algorithm(setup, rng):
    """Independent reference: dense matrices and the exact projection.

    A far-away target projects to within one polygon edge of the exact point.
    """
    inner, _ = setup
    params = inner.region.params
    detector = make(setup, record=True)
    x = rng.normal(0.4, 1.0, 25)
    lam, A, statistic = detector.initial.copy(), np.eye(2), 0.0
    for n, value in enumerate(x):
        got = detector.step(value)[0]
        statistic = (1 + statistic) * float(dual_factor(value, lam, params))
        np.testing.assert_allclose(detector.history["multiplier"][n][0], lam, atol=4e-3)
        assert got == pytest.approx(statistic, rel=2e-2)
        g = -dual_gradient(value, lam, params)
        A = 0.75 * A + np.outer(g, g) + detector.delta * np.eye(2)
        lam = inner.project(lam - np.linalg.solve(A, g) / (2 * inner.gamma0), A)


def test_manuscript_curvature_floor(setup):
    inner, _ = setup
    detector = make(setup, 0.75)
    G, D, g0 = inner.gradient_bound, inner.diameter_bound, inner.gamma0
    assert detector.delta == pytest.approx(G * 0.5 / (np.sqrt(2) * g0 * D))
    assert detector.metadata()["delta_source"] == "manuscript"
    assert make(setup, delta=0.0).metadata()["delta_source"] == "override"


@pytest.mark.parametrize("delta", [0.3, None])
def test_deterministic_eigenvalue_floor(setup, rng, delta):
    """lem:eigbound, including repeated (collinear) observations."""
    detector = make(setup, 0.75, delta=delta, record=True)
    x = np.concatenate([rng.standard_t(1.7, 50), np.full(100, 0.4)])
    for value in x:
        detector.step(value)
    got = np.array(detector.history["min_eigenvalue"])[:, 0]
    n = np.arange(1, len(x) + 1)
    bound = 0.75**n + detector.delta * (1 - 0.75**n) / 0.25
    assert np.all(got >= bound * (1 - 1e-9))


def test_predictable_and_undiscounted(setup, rng):
    x = rng.normal(0.3, 1.0, 20)
    other = x.copy()
    other[10] += 3.0
    first, second = make(setup, record=True), make(setup, record=True)
    first_stats = [first.step(v)[0] for v in x]
    for v in other:
        second.step(v)
    a, b = (np.array(d.history["multiplier"])[:, 0] for d in (first, second))
    np.testing.assert_array_equal(a[:11], b[:11])  # X_n cannot affect lambda_n
    assert not np.allclose(a[11], b[11])
    # R_n is the plain sum over change-points of the factor products
    factors = dual_factor(x, a, first.params)
    direct = sum(np.prod(factors[k:]) for k in range(len(x)))
    assert first_stats[-1] == pytest.approx(direct, rel=1e-10)


def test_batch_equals_single_paths(setup, rng):
    x = rng.normal(0.5, 1.0, (4, 80))
    detector = make(setup)
    batch = detector.run(x, 30.0)
    for i in range(4):
        np.testing.assert_array_equal(
            detector.run(x[i], 30.0).stopping_time[0], batch.stopping_time[i])


@pytest.mark.parametrize("metric", ["curvature", "euclidean"])
def test_multipliers_stay_feasible_and_curvature_positive(setup, rng, metric):
    inner, polygon = setup
    detector = make(setup, 2 / 3, metric=metric, record=True)
    x = rng.standard_t(1.7, (3, 3000))
    detector.reset(3)
    for n in range(x.shape[1]):
        detector.step(x[:, n])
    lam = np.concatenate(detector.history["multiplier"])
    assert polygon.contains((lam - polygon.centre) * (1 - 1e-9) + polygon.centre).all()
    for point in lam[::300]:
        assert inner.contains(point, tol=1e-10)
    assert np.min(detector.history["min_eigenvalue"]) > 0


def test_one_detector_per_threshold_and_invalid_arguments(setup):
    inner, polygon = setup
    detector = OnlineDetector.for_threshold(inner, 1000.0, polygon=polygon)
    assert detector.metadata()["curvature_discount"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        detector.run(np.zeros(3), 500.0)
    for kwargs in ({"discount": 1.0}, {"eps0": 0.0}, {"metric": "other"},
                   {"initial": [0.0, 0.0]}, {"gamma0": 0.0}, {"delta": -1.0}):
        with pytest.raises(ValueError):
            make(setup, **kwargs)
