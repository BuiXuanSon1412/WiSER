import numpy as np
import pytest

from wiser.core.parameters import ModelParams
from wiser.core.region import Region
from wiser.quadrature import QuadratureRule, boundary_fitted_rule, grid_rule
from wiser.quadrature.diagnostics import summarize

EDGE = (0.5, 0.2)


@pytest.mark.parametrize("builder, resolution", [(grid_rule, 12),
                                                  (boundary_fitted_rule, 8)])
@pytest.mark.parametrize("edge", [None, EDGE])
def test_rules_are_valid(params, builder, resolution, edge):
    rule = builder(params, resolution, edge)
    assert np.all(Region(params).contains(rule.nodes))
    assert np.all(rule.weights >= 0)
    assert rule.weights.sum() == pytest.approx(1, abs=1e-12)
    with pytest.raises(ValueError):
        rule.weights[0] = 1.0


def test_edge_weights_follow_the_manuscript_formula():
    params = ModelParams(0.0, 2.0, 0.5)
    unif, edge = grid_rule(params, 12), grid_rule(params, 12, EDGE)
    np.testing.assert_array_equal(unif.nodes, edge.nodes)
    region = Region(params)
    v = np.array([region.distance_to_boundary(x) for x in unif.nodes]) ** -0.5
    np.testing.assert_allclose(edge.weights, 0.8 * v / v.sum() + 0.2 * unif.weights)
    assert edge.weights.min() >= 0.2 / len(edge)  # uniform component present
    assert (summarize(edge)["near_boundary_mass"]
            > summarize(unif)["near_boundary_mass"])


def test_invalid_input():
    params = ModelParams(0.0, 2.0, 0.5)
    for edge in [(0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0)]:
        with pytest.raises(ValueError):
            grid_rule(params, 10, edge)
    with pytest.raises(ValueError):
        QuadratureRule(np.array([[1.0, 0.0]]), np.ones(1), params)
    with pytest.raises(ValueError):
        QuadratureRule(np.array([[0.0, 0.1]]), np.array([0.5]), params)
