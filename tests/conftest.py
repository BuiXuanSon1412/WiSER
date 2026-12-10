import numpy as np
import pytest

from wiser.core.parameters import ModelParams

PARAMS = [
    ModelParams(m=0.0, B=2.0, epsilon=0.5),
    ModelParams(m=0.8, B=2.0, epsilon=1.0),
    ModelParams(m=-0.8, B=2.0, epsilon=0.5),
    ModelParams(m=0.3, B=5.0, epsilon=0.2),
]


@pytest.fixture(params=PARAMS, ids=lambda p: f"m={p.m},B={p.B},eps={p.epsilon}")
def params(request):
    return request.param


@pytest.fixture
def rng():
    return np.random.default_rng(20261210)
