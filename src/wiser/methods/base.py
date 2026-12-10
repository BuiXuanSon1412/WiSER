"""Common detector interface, vectorised over independent paths."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DetectionResult:
    """First crossing times, shape (paths, thresholds).

    Times are 1-based. A censored entry never crossed within the horizon; its
    time is 0 and must not be read as a stopping time.
    """

    thresholds: FloatArray
    stopping_time: NDArray[np.int64]
    horizon: int

    @property
    def censored(self) -> NDArray[np.bool_]:
        return self.stopping_time == 0


class Detector(ABC):
    """A recursive statistic. ``reset`` must precede each new set of paths."""

    @abstractmethod
    def reset(self, paths: int = 1) -> None: ...

    @abstractmethod
    def step(self, x: ArrayLike, active: NDArray[np.bool_] | None = None) -> FloatArray:
        """Consume one observation per path and return the statistic per path.

        Inactive paths are left untouched.
        """

    def run(self, observations: ArrayLike, thresholds: ArrayLike) -> DetectionResult:
        """Run from a fresh state on an array of shape (paths, horizon)."""
        x = np.atleast_2d(np.asarray(observations, dtype=np.float64))
        levels = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
        if not np.all(np.isfinite(levels) & (levels > 0)):
            raise ValueError("thresholds must be positive and finite")
        paths, horizon = x.shape
        times = np.zeros((paths, levels.size), dtype=np.int64)
        active = np.ones(paths, dtype=bool)
        self.reset(paths)
        for n in range(horizon):
            statistic = self.step(x[:, n], active)
            if np.any(np.isnan(statistic[active])):
                raise FloatingPointError(f"statistic is NaN at step {n + 1}")
            crossed = (statistic[:, None] >= levels) & (times == 0) & active[:, None]
            times[crossed] = n + 1
            active = np.any(times == 0, axis=1)
            if not active.any():
                break
        return DetectionResult(levels, times, horizon)
