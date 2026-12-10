"""Moments of the continuous measures, computed by independent rules."""

import numpy as np

from wiser.core.region import Region
from wiser.quadrature import boundary_fitted_rule, grid_rule


def mean(rule):
    return rule.weights @ rule.nodes


def exact_uniform_mean(region):
    """Slice integrals by adaptive quadrature."""
    from scipy.integrate import quad

    def moment(i):
        def f(l2):
            low, high = region.slice_interval(l2)
            return [high - low, (high**2 - low**2) / 2, l2 * (high - low)][i]

        points = [1 / region.params.B] if region.params.m < 0 else None
        return quad(f, 0, region.lambda2_max, points=points, limit=200)[0]

    return np.array([moment(1), moment(2)]) / moment(0)


def test_uniform_rules_converge(params):
    region = Region(params)
    exact = exact_uniform_mean(region)
    scale = np.array([region.lambda1_max, region.lambda2_max])
    np.testing.assert_allclose(mean(boundary_fitted_rule(params, 16)) / scale,
                               exact / scale, atol=1e-4)
    coarse = np.abs((mean(grid_rule(params, 10)) - exact) / scale).max()
    fine = np.abs((mean(grid_rule(params, 160)) - exact) / scale).max()
    assert fine < 0.01 and fine < coarse


def test_edge_rules_agree(params):
    region = Region(params)
    scale = np.array([region.lambda1_max, region.lambda2_max])
    edge = (0.5, 0.2)
    reference = mean(boundary_fitted_rule(params, 24, edge))
    np.testing.assert_allclose(mean(boundary_fitted_rule(params, 16, edge)) / scale,
                               reference / scale, atol=2e-3)
    np.testing.assert_allclose(mean(grid_rule(params, 100, edge)) / scale,
                               reference / scale, atol=3e-2)
