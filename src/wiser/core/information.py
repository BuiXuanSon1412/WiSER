"""Numerical benchmark I_Q = max_{lambda in R} E_Q log h_lambda(X).

The objective is concave on a convex set, so it is maximised by nested bounded
line searches: partial maximisation over lambda1 is concave in lambda2. No
gradients are used (they may be non-integrable at the boundary).

The result is a numerical estimate, never exact ground truth.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from .dual import dual_log_factor
from .parameters import ModelParams
from .region import Region, RestrictedRegion

FloatArray = NDArray[np.float64]


class Expectation(Protocol):
    method: str

    def log_factor(self, lam: FloatArray, region: Region) -> tuple[float, float]:
        """(E log h_lambda(X), estimated numerical error)."""
        ...


class SampleExpectation:
    """Monte Carlo average; the error is one standard error."""

    method = "monte_carlo"

    def __init__(self, samples: ArrayLike) -> None:
        self.samples = np.asarray(samples, dtype=np.float64).ravel()
        if self.samples.size < 2 or not np.all(np.isfinite(self.samples)):
            raise ValueError("need at least two finite samples")

    def log_factor(self, lam: FloatArray, region: Region) -> tuple[float, float]:
        g = dual_log_factor(self.samples, lam, region.params)
        mean = float(g.mean())
        if not math.isfinite(mean):
            return -math.inf, math.inf
        return mean, float(g.std(ddof=1) / math.sqrt(g.size))


class DensityExpectation:
    """Adaptive integration against a density on ``support``."""

    method = "adaptive_quadrature"

    def __init__(
        self,
        pdf: Callable[[float], float],
        support: tuple[float, float] = (-math.inf, math.inf),
        points: Sequence[float] = (),
    ) -> None:
        self.pdf = pdf
        self.support = support
        self.points = tuple(points)

    def log_factor(self, lam: FloatArray, region: Region) -> tuple[float, float]:
        params = region.params
        l1, l2 = float(lam[0]), float(lam[1])
        lo, hi = self.support
        # Geometric breakpoints keep each finite segment short enough that the
        # adaptive rule cannot step over the bulk of the density.
        scales = [s * 10.0**k for k in range(-1, 5) for s in (-1.0, 1.0)]
        breaks = [0.0, *scales, *self.points]
        if l2 > 0:
            breaks.append(region.argmin_factor(lam))
        edges = [lo, *sorted({b for b in breaks if lo < b < hi}), hi]

        def integrand(x: float) -> float:
            density = self.pdf(x)
            if density == 0.0:
                return 0.0
            h = 1.0 + l1 * (x - params.m) - l2 * (params.B - abs(x) ** params.p)
            # An isolated zero of h has measure zero; keep the quadrature finite.
            return density * math.log(max(h, 1e-300))

        total, error = 0.0, 0.0
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            value, err = quad(integrand, a, b, limit=200)
            total, error = total + value, error + err
        return total, error


@dataclass(frozen=True)
class InformationResult:
    value: float
    lam: tuple[float, float]
    error: float  # integration error or Monte Carlo standard error at lam
    method: str
    distance_to_boundary: float
    improvement: float  # best gain found by feasible perturbations of lam
    converged: bool
    evaluations: int
    eta: float  # 0 for the full region


def information(
    params: ModelParams,
    expectation: Expectation,
    eta: float = 0.0,
    xtol: float = 1e-7,
    value_tol: float = 1e-6,
) -> InformationResult:
    """Estimate I_Q (eta = 0) or the restricted I_Q^eta (eta > 0)."""
    region = Region(params)
    restricted = RestrictedRegion(region, eta) if eta > 0 else None
    cache: dict[tuple[float, float], float] = {}
    best: list = [-math.inf, (0.0, 0.0)]

    def objective(l1: float, l2: float) -> float:
        key = (l1, l2)
        if key not in cache:
            value = expectation.log_factor(np.array(key), region)[0]
            cache[key] = value if math.isfinite(value) else -1e300
            if cache[key] > best[0]:
                best[0], best[1] = cache[key], key
        return cache[key]

    def line_max(f: Callable[[float], float], lo: float, hi: float) -> float:
        if hi - lo <= 0:
            return f(lo)
        res = minimize_scalar(lambda t: -f(t), bounds=(lo, hi), method="bounded",
                              options={"xatol": xtol * (hi - lo)})
        return max(-float(res.fun), f(lo), f(hi))

    if restricted is None:
        l2_range = (0.0, region.lambda2_max)

        def interval(l2: float) -> tuple[float, float] | None:
            return region.slice_interval(l2)
    else:
        l2_range = _restricted_l2_range(restricted)

        def interval(l2: float) -> tuple[float, float] | None:
            return _restricted_slice(restricted, l2)

    def profile(l2: float) -> float:
        bounds = interval(l2)
        if bounds is None:
            return -1e300
        return line_max(lambda l1: objective(l1, l2), *bounds)

    if restricted is None:
        objective(0.0, 0.0)  # always feasible, value 0
    line_max(profile, *l2_range)

    value, lam = best[0], np.array(best[1])
    error = expectation.log_factor(lam, region)[1]

    # Local optimality check: by concavity, no nearby improvement implies optimality.
    improvement = 0.0
    step = 1e-3 * np.array([region.lambda1_max, region.lambda2_max])
    for direction in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1),
                      (1, -1), (-1, 1)):
        trial = np.maximum(lam + step * direction, 0.0)
        if restricted is None:
            if not region.contains(trial):
                continue
        else:
            trial = restricted.project(trial)
        improvement = max(improvement, objective(*map(float, trial)) - value)

    return InformationResult(
        value=value,
        lam=(float(lam[0]), float(lam[1])),
        error=error,
        method=expectation.method,
        distance_to_boundary=region.distance_to_boundary(lam),
        improvement=improvement,
        converged=improvement <= value_tol,
        evaluations=len(cache),
        eta=eta,
    )


def _max_distance_on_slice(
    restricted: RestrictedRegion, l2: float
) -> tuple[float, float]:
    """(max over lambda1 of the distance, argmax) at height l2."""
    region = restricted.region
    bounds = region.slice_interval(l2)
    if bounds is None or bounds[1] <= bounds[0]:
        return -math.inf, 0.0

    def negative(l1: float) -> float:
        lam = np.array([l1, l2])
        return -min(l1, region.nearest_constraint(lam)[0])

    res = minimize_scalar(negative, bounds=bounds, method="bounded",
                          options={"xatol": 1e-10 * (bounds[1] - bounds[0])})
    return -float(res.fun), float(res.x)


def _restricted_l2_range(restricted: RestrictedRegion) -> tuple[float, float]:
    """Projection of R_eta on the lambda2 axis (an interval by convexity)."""
    region, eta = restricted.region, restricted.eta
    inside = float(region.centre[1])

    def excess(l2: float) -> float:
        value = _max_distance_on_slice(restricted, l2)[0]
        return value - eta if math.isfinite(value) else -eta

    lo = float(brentq(excess, 0.0, inside, xtol=1e-12))
    hi = float(brentq(excess, inside, region.lambda2_max, xtol=1e-12))
    return lo, hi


def _restricted_slice(
    restricted: RestrictedRegion, l2: float
) -> tuple[float, float] | None:
    region, eta = restricted.region, restricted.eta
    peak_value, peak = _max_distance_on_slice(restricted, l2)
    if peak_value < eta:
        return None
    bounds = region.slice_interval(l2)
    assert bounds is not None

    def excess(l1: float) -> float:
        return min(l1, region.nearest_constraint(np.array([l1, l2]))[0]) - eta

    lo = float(brentq(excess, bounds[0], peak, xtol=1e-12)) if excess(bounds[0]) < 0 \
        else bounds[0]
    hi = float(brentq(excess, peak, bounds[1], xtol=1e-12)) if excess(bounds[1]) < 0 \
        else bounds[1]
    return lo, hi
