import numpy as np
import pytest

from wiser.distributions import Distribution
from wiser.simulation.paths import generate_paths

PRE = Distribution("student_t", {"df": 3.0}, loc=-1.0)
POST = Distribution("pareto", {"alpha": 3.0}, loc=5.0)


def test_change_point_and_common_random_numbers():
    a = generate_paths(PRE, POST, 10, 30, range(4), seed=7)
    b = generate_paths(PRE, POST, 20, 50, range(4), seed=7)
    null = generate_paths(PRE, None, None, 30, range(4), seed=7)
    assert np.all(a[:, 9:] >= 6) and not np.all(a[:, :9] >= 6)
    np.testing.assert_array_equal(a[:, :9], b[:, :9])
    np.testing.assert_array_equal(a[:, 9:20], b[:, 19:30])
    np.testing.assert_array_equal(a[:, :9], null[:, :9])
    np.testing.assert_array_equal(
        a[2:], generate_paths(PRE, POST, 10, 30, range(2, 4), seed=7))
    assert not np.array_equal(a, generate_paths(PRE, POST, 10, 30, range(4), seed=8))
    assert generate_paths(PRE, POST, 99, 5, range(1), seed=7).shape == (1, 5)
    with pytest.raises(ValueError):
        generate_paths(PRE, None, 3, 5, range(1), seed=0)
