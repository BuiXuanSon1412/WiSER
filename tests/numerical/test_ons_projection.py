import numpy as np
import pytest

from wiser.core.polygon import InscribedPolygon
from wiser.core.region import Region, RestrictedRegion
from wiser.methods.ons import (
    CurvatureDegeneracyError,
    eigenvalue_range,
    ons_step,
    update_factor,
)


def matrix(R):
    r11, r12, r22 = R
    U = np.array([[r11, r12], [0, r22]])
    return U.T @ U


@pytest.fixture(scope="module", params=[0, 2], ids=["m0", "negative_m"])
def setup(request):
    from conftest import PARAMS

    region = Region(PARAMS[request.param])
    inner = RestrictedRegion(region, 0.15 * region.inradius)
    return inner, InscribedPolygon(inner)


def test_factor_update_matches_direct_formula(rng):
    R = np.array([[1.0, 0.0, 1.0]])
    A = np.eye(2)
    for _ in range(50):
        g = rng.standard_normal(2) * 5
        R = update_factor(R, g[None], 0.7)
        A = 0.7 * A + np.outer(g, g)
        np.testing.assert_allclose(matrix(R[0]), A, rtol=1e-12)
        low, high = eigenvalue_range(R)
        np.testing.assert_allclose([low[0], high[0]], np.linalg.eigvalsh(A), rtol=1e-9)


def test_polygon_is_inside_the_restricted_region(setup, rng):
    inner, polygon = setup
    mids = polygon.vertices + 0.5 * polygon.edges
    for point in np.concatenate([polygon.vertices, mids]):
        assert inner.contains(point, tol=1e-12)
    assert polygon.max_deviation <= 2e-5
    assert polygon.contains(polygon.centre[None])[0]


@pytest.mark.parametrize("metric", ["curvature", "euclidean"])
def test_step_matches_exact_projection(setup, rng, metric):
    inner, polygon = setup
    for _ in range(40):
        lam = inner.project(rng.random(2))
        R = np.array([[rng.uniform(0.5, 8), rng.uniform(-3, 3), rng.uniform(0.5, 8)]])
        g = rng.standard_normal(2) * 3
        gamma0 = rng.uniform(0.01, 0.5)
        step = ons_step(lam[None], R, g[None], 0.8, gamma0, polygon, metric)
        A = matrix(step.R[0])
        target = lam - np.linalg.solve(A, g) / (2 * gamma0)
        Q = A if metric == "curvature" else np.eye(2)
        exact = inner.project(target, Q)
        assert inner.contains(step.lam[0], tol=1e-12)

        def objective(x, Q=Q, target=target):
            return np.sqrt((x - target) @ Q @ (x - target))

        assert objective(step.lam[0]) == pytest.approx(
            objective(exact), rel=2e-3, abs=1e-3)


def test_singular_curvature_raises_instead_of_regularising(setup):
    _, polygon = setup
    with pytest.raises(CurvatureDegeneracyError):
        ons_step(polygon.centre[None], np.zeros((1, 3)), np.array([[1.0, 1.0]]),
                 0.5, 0.1, polygon)


def test_factor_update_with_floor_matches_dense(rng):
    R, A = np.array([[1.0, 0.0, 1.0]]), np.eye(2)
    for g in rng.normal(size=(30, 2)):
        R = update_factor(R, g[None], 0.7, floor=0.2)
        A = 0.7 * A + np.outer(g, g) + 0.2 * np.eye(2)
        U = np.array([[R[0, 0], R[0, 1]], [0.0, R[0, 2]]])
        np.testing.assert_allclose(U.T @ U, A, rtol=1e-12)
