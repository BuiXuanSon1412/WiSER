import numpy as np
import pytest

from wiser.core.dual import (
    InfeasibleFactorError,
    dual_factor,
    dual_gradient,
    dual_log_factor,
)
from wiser.core.parameters import ModelParams


@pytest.mark.parametrize(
    "m, B, eps",
    [(0, 1, 0), (0, 1, 1.5), (0, -1, 0.5), (2, 1, 1), (-1, 1, 1), (np.nan, 1, 1)],
)
def test_invalid_parameters(m, B, eps):
    with pytest.raises(ValueError):
        ModelParams(m=m, B=B, epsilon=eps)


def test_factor_matches_direct_expression(params, rng):
    x = rng.standard_t(2, size=100)
    lam = np.array([0.02, 0.5 / params.B])
    direct = 1 + lam[0] * (x - params.m) - lam[1] * (params.B - np.abs(x) ** params.p)
    np.testing.assert_allclose(dual_factor(x, lam, params), direct, rtol=1e-12)
    assert dual_factor(x[0], lam, params).shape == ()
    assert dual_factor(x[:, None], np.stack([lam, lam]), params).shape == (100, 2)


def test_zero_negative_and_nonfinite():
    params = ModelParams(m=0.0, B=1.0, epsilon=1.0)
    assert dual_log_factor(0.0, [0.0, 1.0], params) == -np.inf
    with pytest.raises(ZeroDivisionError):
        dual_gradient(0.0, [0.0, 1.0], params)
    with pytest.raises(InfeasibleFactorError):
        dual_factor(0.0, [0.0, 1.01], params)
    assert dual_factor(0.0, [0.0, 1.0 + 4e-16], params) == 0.0
    with pytest.raises(FloatingPointError):
        dual_factor(np.inf, [0.0, 0.5], params)


def test_gradient_matches_finite_differences(params, rng):
    lam = np.array([0.02, 0.4 / params.B])
    for x in rng.standard_t(3, size=20):
        numeric = [
            (dual_log_factor(x, lam + d, params)
             - dual_log_factor(x, lam - d, params)) / 2e-7
            for d in 1e-7 * np.eye(2)
        ]
        np.testing.assert_allclose(dual_gradient(x, lam, params), numeric, rtol=1e-5)
