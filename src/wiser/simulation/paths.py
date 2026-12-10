"""Change-point paths with common random numbers.

Path i of a seed has its own pre- and post-change streams. Hence the paths do
not depend on batching, paths with different change-points share the pre-change
prefix and the post-change segment, and extending the horizon keeps the prefix.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..distributions.families import Distribution

PRE, POST = 0, 1


def generate_paths(
    pre: Distribution,
    post: Distribution | None,
    change_point: int | None,
    horizon: int,
    path_ids: range,
    seed: int,
) -> NDArray[np.float64]:
    """Array (len(path_ids), horizon); X_n ~ pre for n < change_point, else post.

    ``change_point=None`` gives null paths.
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if change_point is not None and (change_point < 1 or post is None):
        raise ValueError("a change-point must be >= 1 and needs a post-change law")
    n_pre = horizon if change_point is None else min(change_point - 1, horizon)
    out = np.empty((len(path_ids), horizon))
    for row, i in enumerate(path_ids):
        if n_pre:
            out[row, :n_pre] = pre.sample(n_pre, _stream(seed, i, PRE))
        if n_pre < horizon:
            assert post is not None
            out[row, n_pre:] = post.sample(horizon - n_pre, _stream(seed, i, POST))
    return out


def _stream(seed: int, path: int, segment: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, path, segment]))
