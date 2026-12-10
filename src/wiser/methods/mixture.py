"""Mixture Shiryaev-Roberts detector (``prop:recursion``).

WiSER-Unif and WiSER-Edge are this class with different quadrature weights.
O(G) time and memory per path and step.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.dual import dual_factor
from ..quadrature.rules import QuadratureRule
from .base import Detector, FloatArray


class MixtureDetector(Detector):
    def __init__(self, rule: QuadratureRule) -> None:
        self.rule = rule
        self.reset()

    def metadata(self) -> dict:
        return dict(self.rule.metadata, nodes=len(self.rule))

    def reset(self, paths: int = 1) -> None:
        self.n = 0
        self.node_statistics = np.zeros((paths, len(self.rule)))

    @property
    def statistic(self) -> FloatArray:
        return np.asarray(self.node_statistics @ self.rule.weights)

    def step(self, x: ArrayLike, active: NDArray[np.bool_] | None = None) -> FloatArray:
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        if x.shape != (len(self.node_statistics),):
            raise ValueError(f"expected one observation per path, got shape {x.shape}")
        rows = slice(None) if active is None else active
        factors = dual_factor(x[rows, None], self.rule.nodes, self.rule.params)
        with np.errstate(over="ignore"):  # +inf is a crossing, never clipped
            self.node_statistics[rows] = (1.0 + self.node_statistics[rows]) * factors
            statistic = self.statistic
        self.n += 1
        return statistic
