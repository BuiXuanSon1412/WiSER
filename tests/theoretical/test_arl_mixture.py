"""Monte Carlo sanity check of ARL >= gamma (thm:arl). Not a proof."""

import numpy as np
import pytest

from wiser.core.parameters import ModelParams
from wiser.methods.mixture import MixtureDetector
from wiser.quadrature import grid_rule


@pytest.mark.parametrize("edge", [None, (0.5, 0.2)])
def test_restricted_mean_run_length_exceeds_threshold(rng, edge):
    params = ModelParams(0.0, 4.0, 0.5)
    detector = MixtureDetector(grid_rule(params, 15, edge))
    x = rng.standard_t(3, size=(400, 400))  # mean 0, E|X|^1.5 < 4
    result = detector.run(x, 20.0)
    # min(T, horizon) <= T, so this is a conservative check of E[T] >= gamma
    run_length = np.where(result.censored[:, 0], 400, result.stopping_time[:, 0])
    assert run_length.mean() >= 20.0
