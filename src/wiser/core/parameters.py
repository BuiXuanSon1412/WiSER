"""Model parameters of the weak-moment classes (``ass:weakmoment``)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelParams:
    """Baseline mean ``m``, moment bound ``B`` on ``E|X|^(1+epsilon)``."""

    m: float
    B: float
    epsilon: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.m, self.B, self.epsilon)):
            raise ValueError("m, B and epsilon must be finite")
        if not 0.0 < self.epsilon <= 1.0:
            raise ValueError(f"epsilon must lie in (0, 1], got {self.epsilon}")
        if self.B <= 0.0:
            raise ValueError(f"B must be positive, got {self.B}")
        if not abs(self.m) < self.M:
            raise ValueError(f"m must lie in (-M, M) with M={self.M}, got {self.m}")

    @property
    def p(self) -> float:
        return 1.0 + self.epsilon

    @property
    def M(self) -> float:
        return float(self.B ** (1.0 / self.p))
