import numpy as np
import pytest

from wiser.core.dual import dual_factor
from wiser.methods.mixture import MixtureDetector
from wiser.quadrature import grid_rule


@pytest.mark.parametrize("edge", [None, (0.5, 0.2)])
def test_recursion_equals_direct_sum_over_change_points(params, rng, edge):
    rule = grid_rule(params, 8, edge)
    x = rng.standard_t(2.5, size=15)
    detector = MixtureDetector(rule)
    for n in range(1, len(x) + 1):
        statistic = detector.step(x[n - 1])
        factors = dual_factor(x[:n, None], rule.nodes, params)
        direct = sum(factors[k:].prod(axis=0) @ rule.weights for k in range(n))
        assert statistic[0] == pytest.approx(direct, rel=1e-10)


def test_batch_reset_and_stopping(params, rng):
    detector = MixtureDetector(grid_rule(params, 8))
    x = rng.normal(0.5, 1.0, size=(5, 200))
    thresholds = [5.0, 50.0]
    batch = detector.run(x, thresholds)
    for i, path in enumerate(x):
        single = detector.run(path, thresholds)  # run() resets the state
        np.testing.assert_array_equal(single.stopping_time[0], batch.stopping_time[i])
        detector.reset()
        statistics = [detector.step(v)[0] for v in path]
        for j, level in enumerate(thresholds):
            hits = [n + 1 for n, r in enumerate(statistics) if r >= level]
            assert batch.stopping_time[i, j] == (hits[0] if hits else 0)


def test_censoring_and_bad_input(params):
    detector = MixtureDetector(grid_rule(params, 8))
    result = detector.run(np.full(3, params.m), 1e12)
    assert result.censored.all() and result.horizon == 3
    with pytest.raises(ValueError):
        detector.run(np.zeros(3), -1.0)
    with pytest.raises(FloatingPointError):
        detector.run(np.array([np.nan]), 10.0)
    detector.reset(2)
    with pytest.raises(ValueError):
        detector.step(0.0)


def test_extreme_observation_crosses_without_nan(params):
    detector = MixtureDetector(grid_rule(params, 8))
    result = detector.run(np.array([1e150, 0.0, 1e150]), [10.0])
    assert result.stopping_time[0, 0] == 1
