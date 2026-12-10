import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

from wiser.core.dual import z_features
from wiser.core.region import Region, RestrictedRegion


def random_feasible(region, rng, n):
    out = []
    while len(out) < n:
        lam = rng.random(2) * [region.lambda1_max, region.lambda2_max]
        if region.contains(lam):
            out.append(lam)
    return np.array(out)


def test_min_factor_matches_numerical_optimizer(params, rng):
    region = Region(params)
    for _ in range(40):
        lam = rng.random(2) * [region.lambda1_max, region.lambda2_max]
        lam[1] += 0.2 * region.lambda2_max

        def h(y, lam=lam):
            return 1 + lam[0] * (y - params.m) - lam[1] * (
                params.B - abs(y) ** params.p)

        ystar = region.argmin_factor(lam)
        reference = minimize_scalar(h, bracket=(ystar - 1.3, ystar + 0.7), tol=1e-12)
        assert region.min_factor(lam) == pytest.approx(reference.fun, abs=1e-8)


def test_special_cases(params):
    region = Region(params)
    assert region.contains([0, 0])
    assert region.contains([0, 1 / params.B])
    assert not region.contains([1e-6, 0])
    assert not region.contains([-1e-6, 0.1])


def test_slices_and_box(params):
    region = Region(params)
    pts = region.boundary_points
    assert pts[:, 0].max() <= region.lambda1_max * (1 + 1e-9)
    assert pts[:, 1].max() <= 1 / (params.B - abs(params.m) ** params.p) + 1e-12
    assert np.all(region.min_factor(pts[1:]) >= -1e-9)
    if params.m < 0:  # lambda2 can exceed 1/B, and the slice then excludes 0
        low, high = region.slice_interval(0.5 * (region.lambda2_max + 1 / params.B))
        assert 0 < low < high


def test_distance_matches_boundary_polyline(params, rng):
    region = Region(params)
    pts = region.boundary_points
    curve = pts[1:]
    # order the closed boundary by angle about an interior point
    centre = region.centre
    order = np.argsort(np.arctan2(*(pts - centre).T[::-1]))
    poly = pts[order]
    a, b = poly, np.roll(poly, -1, axis=0)
    assert curve.size
    for lam in random_feasible(region, rng, 25):
        t = np.clip(((lam - a) * (b - a)).sum(1)
                    / np.maximum(((b - a) ** 2).sum(1), 1e-300), 0, 1)
        reference = np.linalg.norm(a + t[:, None] * (b - a) - lam, axis=1).min()
        d = region.distance_to_boundary(lam)
        # the polyline is inscribed, so it can only underestimate the distance
        assert d >= reference - 1e-9
        assert d <= reference + 5e-4 * region.diameter


def test_inradius(params, rng):
    region = Region(params)
    assert region.distance_to_boundary(region.centre) == pytest.approx(region.inradius)
    for lam in random_feasible(region, rng, 100):
        assert region.distance_to_boundary(lam) <= region.inradius * (1 + 2e-6)


@pytest.mark.parametrize("fraction", [0.05, 0.5])
@pytest.mark.parametrize("metric", ["euclidean", "anisotropic"])
def test_projection(params, rng, fraction, metric):
    region = Region(params)
    inner = RestrictedRegion(region, fraction * region.inradius)
    A = None if metric == "euclidean" else np.array([[50.0, 6.0], [6.0, 1.0]])
    Q = np.eye(2) if A is None else A
    members = [inner.project(p) for p in random_feasible(region, rng, 30)]
    for _ in range(25):
        point = rng.uniform(-2, 3, 2) * region.diameter
        x = inner.project(point, A)
        assert inner.contains(x, tol=1e-12)
        # variational inequality characterising a metric projection
        scale = np.linalg.norm(Q @ (point - x)) * region.diameter + 1e-12
        for y in members:
            assert (point - x) @ Q @ (y - x) <= 1e-5 * scale
        np.testing.assert_allclose(inner.project(x, A), x, atol=1e-8)


def test_projection_matches_slsqp(rng):
    from wiser.core.parameters import ModelParams

    params = ModelParams(0.0, 2.0, 0.5)
    region = Region(params)
    inner = RestrictedRegion(region, 0.3 * region.inradius)
    z = z_features(np.sinh(np.linspace(-8, 8, 40001)), params)
    norms = np.linalg.norm(z, axis=1)
    A = np.array([[4.0, 1.0], [1.0, 2.0]])
    for _ in range(5):
        point = rng.uniform(-0.5, 1.0, 2)
        reference = minimize(
            lambda x, p=point: (x - p) @ A @ (x - p),
            region.centre,
            constraints={"type": "ineq",
                         "fun": lambda x: (1 + z @ x) / norms - inner.eta},
            bounds=[(inner.eta, None), (inner.eta, None)],
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 500},
        )
        assert reference.success
        x = inner.project(point, A)
        assert inner.contains(x, tol=1e-12)
        assert (x - point) @ A @ (x - point) == pytest.approx(reference.fun, abs=1e-7)
        # the objective is flat along the boundary, so positions agree less tightly
        np.testing.assert_allclose(x, reference.x, atol=1e-4)


def test_gradient_bound_and_eta_validation(params, rng):
    region = Region(params)
    inner = RestrictedRegion(region, 0.2 * region.inradius)
    z = z_features(np.concatenate([np.linspace(-50, 50, 20001), [-1e8, 1e8]]), params)
    for p in random_feasible(region, rng, 20):
        lam = inner.project(p)
        h = 1 + z @ lam
        assert np.all(np.linalg.norm(z, axis=1) / h <= inner.gradient_bound * (1 + 1e-8))
    assert 0 < inner.gamma0 <= 0.5
    for eta in (0.0, region.inradius, -1.0):
        with pytest.raises(ValueError):
            RestrictedRegion(region, eta)
