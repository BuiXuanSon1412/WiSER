"""WiSER-Online (``alg:wiser-online``).

Order per step: evaluate X_n with the predictable multiplier, update the
(undiscounted) statistic, then update curvature and multiplier. Only the
curvature is discounted. Stopping is checked by the caller on the returned
statistic; the later ONS update does not alter it.

The curvature floor is delta = G / (sqrt(2) gamma0 D) * sqrt(1 - beta), with G
the upper bound 1/eta and D the diameter of R.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.dual import dual_factor, z_features
from ..core.polygon import InscribedPolygon
from ..core.region import RestrictedRegion
from .base import DetectionResult, Detector, FloatArray
from .ons import METRICS, eigenvalue_range, ons_step


def sqrt_log_window(gamma: float) -> float:
    """W(gamma) = ceil(sqrt(log gamma)), the manuscript's example schedule."""
    if gamma <= 1:
        raise ValueError("the schedule needs gamma > 1")
    return float(math.ceil(math.sqrt(math.log(gamma))))


def curvature_discount(gamma: float, window: Callable[[float], float]) -> float:
    """beta(gamma) = 1 - 1/W(gamma), validated to lie in (0, 1)."""
    W = window(gamma)
    if not (math.isfinite(W) and W > 1):
        raise ValueError(f"W(gamma={gamma}) = {W} gives no discount in (0, 1)")
    return 1.0 - 1.0 / W


class OnlineDetector(Detector):
    def __init__(
        self,
        restricted: RestrictedRegion,
        discount: float,
        *,
        eps0: float = 1.0,
        initial: ArrayLike | None = None,
        metric: str = "curvature",
        polygon: InscribedPolygon | None = None,
        record: bool = False,
        gamma0: float | None = None,
        delta: float | None = None,
    ) -> None:
        if not 0.0 < discount < 1.0:
            raise ValueError(f"curvature discount must lie in (0, 1), got {discount}")
        if not eps0 > 0:
            raise ValueError("eps0 must be positive")
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        self.restricted = restricted
        self.params = restricted.region.params
        self.discount = float(discount)
        self.eps0 = float(eps0)
        self.metric = metric
        # None is the manuscript's constant. An override is not covered by its
        # regret analysis; ARL calibration holds for any predictable multiplier.
        if gamma0 is not None and not gamma0 > 0:
            raise ValueError("gamma0 must be positive")
        self.gamma0 = restricted.gamma0 if gamma0 is None else float(gamma0)
        self.gamma0_source = "manuscript" if gamma0 is None else "override"
        # None is the manuscript's floor, evaluated with the gamma0 in use.
        if delta is not None and not delta >= 0:
            raise ValueError("delta must be non-negative")
        self.delta = float(delta) if delta is not None else (
            restricted.gradient_bound
            / (math.sqrt(2) * self.gamma0 * restricted.diameter_bound)
            * math.sqrt(1.0 - self.discount)
        )
        self.delta_source = "manuscript" if delta is None else "override"
        self.polygon = polygon or InscribedPolygon(restricted)
        start = restricted.region.centre if initial is None else initial
        self.initial = np.asarray(start, dtype=np.float64)
        if self.initial.shape != (2,) or not restricted.contains(self.initial):
            raise ValueError("the initial multiplier must lie in R_eta")
        self.record = record
        self.design_threshold: float | None = None
        self.reset()

    @classmethod
    def for_threshold(
        cls,
        restricted: RestrictedRegion,
        gamma: float,
        window: Callable[[float], float] = sqrt_log_window,
        **kwargs,
    ) -> OnlineDetector:
        """Detector whose discount follows the schedule at threshold gamma."""
        detector = cls(restricted, curvature_discount(gamma, window), **kwargs)
        detector.design_threshold = float(gamma)
        return detector

    def metadata(self) -> dict:
        return {
            "eta": self.restricted.eta,
            "curvature_discount": self.discount,
            "design_threshold": self.design_threshold,
            "eps0": self.eps0,
            "initial": self.initial.tolist(),
            "metric": self.metric,
            "gamma0": self.gamma0,
            "gamma0_source": self.gamma0_source,
            "delta": self.delta,
            "delta_source": self.delta_source,
            "gradient_bound": self.restricted.gradient_bound,
            "diameter_bound": self.restricted.diameter_bound,
            "polygon_vertices": len(self.polygon.vertices),
            "polygon_max_deviation": self.polygon.max_deviation,
        }

    def reset(self, paths: int = 1) -> None:
        self.n = 0
        self.statistic = np.zeros(paths)
        self.lam = np.tile(self.initial, (paths, 1))
        root = math.sqrt(self.eps0)
        self.R = np.tile([root, 0.0, root], (paths, 1))
        # Per-step diagnostics (only if record); inactive paths hold NaN.
        self.history: dict[str, list[np.ndarray]] = {
            key: [] for key in
            ("multiplier", "min_eigenvalue", "projected", "projection_distance")
        }

    def run(self, observations: ArrayLike, thresholds: ArrayLike) -> DetectionResult:
        levels = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
        if self.design_threshold is not None and np.any(levels != self.design_threshold):
            raise ValueError(
                f"the discount was set for gamma={self.design_threshold}; build one "
                "detector per threshold"
            )
        return super().run(observations, levels)

    def step(self, x: ArrayLike, active: NDArray[np.bool_] | None = None) -> FloatArray:
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        paths = len(self.statistic)
        if x.shape != (paths,):
            raise ValueError(f"expected one observation per path, got shape {x.shape}")
        rows = np.ones(paths, dtype=bool) if active is None else active.copy()
        x = x[rows]
        used = self.lam[rows]  # predictable: fixed before x was seen
        h = dual_factor(x, used, self.params)
        if np.any(h <= 0):
            raise FloatingPointError("a multiplier in R_eta gave a non-positive factor")
        with np.errstate(over="ignore"):
            self.statistic[rows] = (1.0 + self.statistic[rows]) * h
        gradient = -z_features(x, self.params) / h[:, None]
        update = ons_step(used, self.R[rows], gradient, self.discount, self.gamma0,
                          self.polygon, self.metric, self.delta)
        if self.record:
            self._record(rows, used, update)
        self.lam[rows] = update.lam
        self.R[rows] = update.R
        self.n += 1
        return self.statistic.copy()

    def _record(self, rows: NDArray[np.bool_], used: FloatArray, update) -> None:
        values = {
            "multiplier": used,
            "min_eigenvalue": eigenvalue_range(update.R)[0],
            "projected": update.projected.astype(float),
            "projection_distance": update.projection_distance,
        }
        for key, value in values.items():
            full = np.full((len(rows), *value.shape[1:]), np.nan)
            full[rows] = value
            self.history[key].append(full)
