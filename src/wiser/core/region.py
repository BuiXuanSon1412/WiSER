"""The multiplier region R^L(m, B) and its eta-interior (``sec:klinf``).

R is an intersection of half-planes ``1 + lambda . z(y) >= 0``. Hence, for
lambda in R, the distance to the boundary is

    d(lambda) = min(lambda1, inf_y h_lambda(y) / ||z(y)||),

and R_eta = {d >= eta} is again an intersection of half-planes.
"""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, linprog, minimize_scalar

from .parameters import ModelParams

FloatArray = NDArray[np.float64]


class ProjectionError(RuntimeError):
    """The cutting-plane iteration did not converge."""


class Region:
    """Geometry of R^L(m, B)."""

    def __init__(self, params: ModelParams) -> None:
        self.params = params
        p = params.p
        self._q = p / params.epsilon  # conjugate exponent p'
        self._log_kappa = -math.log(self._q) - (self._q / p) * math.log(p)

    # ----- feasibility -------------------------------------------------
    def min_factor(self, lam: ArrayLike) -> FloatArray:
        """Phi(lambda) = inf_y h_lambda(y), in closed form (eq. (*))."""
        lam = np.asarray(lam, dtype=np.float64)
        l1, l2 = lam[..., 0], lam[..., 1]
        if np.any(l1 < 0) or np.any(l2 < 0):
            raise ValueError("min_factor is defined for nonnegative multipliers")
        q, p = self._q, self.params.p
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            tail = np.exp(self._log_kappa + q * np.log(l1) - (q / p) * np.log(l2))
        tail = np.where(l1 == 0.0, 0.0, tail)  # l2 == 0 < l1 gives +inf
        return np.asarray(1.0 - l1 * self.params.m - l2 * self.params.B - tail)

    def contains(self, lam: ArrayLike, tol: float = 0.0) -> NDArray[np.bool_]:
        """Membership in R, allowing min_factor >= -tol."""
        lam = np.asarray(lam, dtype=np.float64)
        nonneg = np.all(lam >= 0.0, axis=-1)
        phi = self.min_factor(np.where(lam >= 0.0, lam, 0.0))
        return np.asarray(nonneg & (phi >= -tol))

    def argmin_factor(self, lam: ArrayLike) -> float:
        """Minimiser y* of h_lambda for lambda2 > 0."""
        l1, l2 = np.asarray(lam, dtype=np.float64)
        if l2 <= 0:
            raise ValueError("the minimiser requires lambda2 > 0")
        return float(-((l1 / (self.params.p * l2)) ** (1.0 / self.params.epsilon)))

    # ----- boundary ----------------------------------------------------
    @property
    def lambda1_max(self) -> float:
        return 1.0 / (self.params.M + self.params.m)

    @property
    def lambda2_max(self) -> float:
        m, B = self.params.m, self.params.B
        return 1.0 / (B - abs(m) ** self.params.p) if m <= 0 else 1.0 / B

    def slice_interval(self, lambda2: float) -> tuple[float, float] | None:
        """{lambda1 : (lambda1, lambda2) in R}, or None if empty."""
        if lambda2 < 0 or lambda2 > self.lambda2_max * (1 + 1e-14):
            return None
        if lambda2 == 0:
            return 0.0, 0.0
        m, p, eps = self.params.m, self.params.p, self.params.epsilon

        def phi(l1: float) -> float:
            return float(self.min_factor([l1, lambda2]))

        # Phi is concave in lambda1; its stationary point is -m = (l1/(p l2))^(1/eps).
        peak = p * lambda2 * (-m) ** eps if m < 0 else 0.0
        if phi(peak) <= 0:
            return peak, peak
        right = max(self.lambda1_max, 2 * peak)
        while phi(right) > 0:
            right *= 2
        high = float(brentq(phi, peak, right, xtol=1e-300, rtol=8.9e-16))
        low = 0.0
        if phi(0.0) < 0:
            low = float(brentq(phi, 0.0, peak, xtol=1e-300, rtol=8.9e-16))
        return low, high

    @cached_property
    def boundary_points(self) -> FloatArray:
        """A polyline approximation of the boundary (for diagnostics)."""
        t = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 401))  # dense at both ends
        points: list[tuple[float, float]] = [(0.0, 0.0)]
        for l2 in t[1:] * self.lambda2_max:
            interval = self.slice_interval(float(l2))
            if interval is not None:
                points.extend((l1, float(l2)) for l1 in interval)
        return np.array(points)

    @cached_property
    def diameter(self) -> float:
        """Diameter of R, computed from the boundary polyline."""
        pts = self.boundary_points
        return float(max(np.linalg.norm(pts - a, axis=1).max() for a in pts))

    # ----- distance ----------------------------------------------------
    def _ratio(self, lam: FloatArray, y: FloatArray | np.float64) -> FloatArray:
        z1 = y - self.params.m
        z2 = np.abs(y) ** self.params.p - self.params.B
        return np.asarray((1.0 + lam[0] * z1 + lam[1] * z2) / np.hypot(z1, z2))

    def nearest_constraint(self, lam: ArrayLike) -> tuple[float, float]:
        """(min_y h_lambda(y)/||z(y)||, minimising y).

        The infimum as |y| -> inf equals lambda2 and is reported with y = inf.
        The value is negative when lambda violates some constraint.
        """
        lam = np.asarray(lam, dtype=np.float64)
        M = self.params.M
        extra = [0.0, self.params.m, -M, M]
        if lam[1] > 0:
            with np.errstate(over="ignore"):
                ystar = -np.power(lam[0] / (self.params.p * lam[1]),
                                  1.0 / self.params.epsilon)
            if np.isfinite(ystar):
                extra += list(ystar * np.array([0.5, 0.8, 1.0, 1.25, 2.0]))
        top = max(1e3, 10 * max(abs(v) for v in extra) / M)
        u_max = math.asinh(min(top, 1e60))
        # y = M sinh(u): dense near the origin, geometric in the tails.
        grid = np.concatenate([M * np.sinh(np.linspace(-u_max, u_max, 1601)), extra])
        grid = np.unique(grid)
        values = self._ratio(lam, grid)
        i = int(np.argmin(values))
        best_value, best_y = float(values[i]), float(grid[i])
        inner = values[1:-1]
        minima = np.flatnonzero((inner <= values[:-2]) & (inner <= values[2:])) + 1
        for j in minima[np.argsort(values[minima])][:4]:
            lo, hi = float(grid[j - 1]), float(grid[j + 1])
            res = minimize_scalar(
                lambda y: float(self._ratio(lam, np.float64(y))),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-12 * (1.0 + abs(lo))},
            )
            if res.fun < best_value:
                best_value, best_y = float(res.fun), float(res.x)
        if lam[1] <= best_value:
            return float(lam[1]), math.inf
        return best_value, best_y

    def distance_to_boundary(self, lam: ArrayLike) -> float:
        """Euclidean distance from a point of R to the boundary of R."""
        lam = np.asarray(lam, dtype=np.float64)
        if not self.contains(lam, tol=1e-12):
            raise ValueError(f"lambda={lam} is not in R")
        return max(0.0, min(float(lam[0]), self.nearest_constraint(lam)[0]))

    # ----- cuts --------------------------------------------------------
    def cut(self, y: float, eta: float) -> tuple[FloatArray, float]:
        """Half-plane n . lambda >= b describing distance >= eta from line y."""
        if math.isinf(y):
            return np.array([0.0, 1.0]), eta
        z = np.array([y - self.params.m, abs(y) ** self.params.p - self.params.B])
        norm = float(np.hypot(*z))
        return z / norm, eta - 1.0 / norm

    @cached_property
    def _chebyshev(self) -> tuple[FloatArray, float]:
        """Centre and radius of the largest disc inside R (cutting-plane LP)."""
        M = self.params.M
        cuts = [self.cut(y, 0.0) for y in (-4 * M, -M, 0.0, M, 4 * M, math.inf)]
        for _ in range(200):
            # Variables (l1, l2, r): maximise r with l1 >= r and n.l - r >= b.
            A = [[-1.0, 0.0, 1.0]] + [[-n[0], -n[1], 1.0] for n, _ in cuts]
            b = [0.0] + [-bb for _, bb in cuts]
            res = linprog([0.0, 0.0, -1.0], A_ub=A, b_ub=b,
                          bounds=[(0, self.lambda1_max), (0, self.lambda2_max),
                                  (0, None)],
                          method="highs")
            if not res.success:
                raise RuntimeError(f"inradius LP failed: {res.message}")
            centre, radius = res.x[:2], float(res.x[2])
            value, y = self.nearest_constraint(centre)
            true_radius = min(value, float(centre[0]))
            if radius - true_radius <= 1e-6 * radius:
                return centre, true_radius
            cuts.append(self.cut(y, 0.0))
        raise RuntimeError("inradius iteration did not converge")

    @property
    def inradius(self) -> float:
        return self._chebyshev[1]

    @property
    def centre(self) -> FloatArray:
        return self._chebyshev[0].copy()


class RestrictedRegion:
    """R_eta = {lambda in R : d(lambda, boundary) >= eta}, with projection."""

    def __init__(self, region: Region, eta: float, tol: float = 1e-8) -> None:
        if not 0 < eta < region.inradius:
            raise ValueError(
                f"eta must lie in (0, inradius={region.inradius:.6g}) for a "
                f"region with nonempty interior, got {eta}"
            )
        self.region = region
        self.eta = eta
        self.tol = tol * eta

    @property
    def gradient_bound(self) -> float:
        """G(eta) = sup ||z(x)/h_lambda(x)||, which is at most 1/eta."""
        return 1.0 / self.eta

    @property
    def diameter_bound(self) -> float:
        """D(eta), bounded by the diameter of R."""
        return self.region.diameter

    @property
    def gamma0(self) -> float:
        """ONS constant 0.5 * min{1, 1/(4 G D)} (``sec:online-construction``)."""
        return 0.5 * min(1.0, 1.0 / (4 * self.gradient_bound * self.diameter_bound))

    def _slack(self, lam: FloatArray) -> tuple[float, float]:
        """(distance - eta, y of the nearest constraint); negative if outside."""
        value, y = self.region.nearest_constraint(lam)
        return min(value, float(lam[0])) - self.eta, y

    def contains(self, lam: ArrayLike, tol: float | None = None) -> bool:
        lam = np.asarray(lam, dtype=np.float64)
        tol = self.tol if tol is None else tol
        if np.any(lam < self.eta - tol):
            return False
        return self._slack(lam)[0] >= -tol

    def project(
        self, point: ArrayLike, A: ArrayLike | None = None, max_iter: int = 200
    ) -> FloatArray:
        """argmin over R_eta of (x - point)' A (x - point); A=None is Euclidean."""
        x0 = np.asarray(point, dtype=np.float64)
        if x0.shape != (2,) or not np.all(np.isfinite(x0)):
            raise ValueError(f"point must be a finite 2-vector, got {x0}")
        metric = np.eye(2) if A is None else np.asarray(A, dtype=np.float64)
        metric = 0.5 * (metric + metric.T)
        if not np.all(np.linalg.eigvalsh(metric) > 0):
            raise np.linalg.LinAlgError("projection metric is not positive definite")
        metric = metric / np.trace(metric)
        if self.contains(x0, tol=0.0):
            return x0.copy()
        cuts = [self.region.cut(math.inf, self.eta), (np.array([1.0, 0.0]), self.eta)]
        x = x0
        for _ in range(max_iter):
            slack, y = self._slack(x)
            if slack >= -self.tol:
                return self._make_feasible(x)
            if x[0] - self.eta > slack:  # a curved-boundary cut is violated most
                cuts.append(self.region.cut(y, self.eta))
            x = _qp2(x0, metric, cuts)
        raise ProjectionError(f"projection of {x0} did not converge")

    def _make_feasible(self, x: FloatArray) -> FloatArray:
        """Remove the residual violation (<= tol) by stepping towards the centre."""
        slack = self._slack(x)[0]
        if slack >= 0:
            return x
        centre = self.region.centre
        margin = self.region.inradius - self.eta
        # The distance function is concave, so this convex combination suffices.
        t = min(1.0, 2 * -slack / (margin - slack))
        return (1 - t) * x + t * centre


def _qp2(
    x0: FloatArray, A: FloatArray, cuts: list[tuple[FloatArray, float]]
) -> FloatArray:
    """Exact 2-D QP: min (x-x0)'A(x-x0) s.t. n.x >= b, by active-set enumeration."""
    N = np.array([n for n, _ in cuts])
    b = np.array([bb for _, bb in cuts])
    Ainv_N = np.linalg.solve(A, N.T).T
    candidates = [x0[None, :]]
    # one active constraint
    step = (b - N @ x0) / np.einsum("ij,ij->i", N, Ainv_N)
    candidates.append(x0 + step[:, None] * Ainv_N)
    # two active constraints
    i, j = np.triu_indices(len(cuts), 1)
    det = N[i, 0] * N[j, 1] - N[i, 1] * N[j, 0]
    ok = np.abs(det) > 1e-14
    i, j, det = i[ok], j[ok], det[ok]
    vertex = np.stack(
        [(b[i] * N[j, 1] - b[j] * N[i, 1]) / det,
         (N[i, 0] * b[j] - N[j, 0] * b[i]) / det], axis=1)
    candidates.append(vertex)
    X = np.concatenate(candidates)
    violation = np.max(b[None, :] - X @ N.T, axis=1)
    feasible = violation <= 1e-12 * (1 + np.abs(b).max())
    if not feasible.any():
        raise ProjectionError("no feasible point for the current cuts")
    d = X[feasible] - x0
    return X[feasible][np.argmin(np.einsum("ij,jk,ik->i", d, A, d))]
