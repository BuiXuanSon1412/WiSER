"""Projected discounted Online Newton Step (``alg:update-ons``), batched.

The curvature A = R'R is stored through its upper triangular factor
(r11, r12, r22) and updated by a Givens rotation, so it stays positive definite
by construction. A_n = beta A_{n-1} + g g' + delta I, A_0 = eps0 I; delta is the
manuscript's curvature floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core.polygon import InscribedPolygon

FloatArray = NDArray[np.float64]
METRICS = ("curvature", "euclidean")


class CurvatureDegeneracyError(FloatingPointError):
    """A_n is too close to singular to be handled in double precision."""


def _add_rank_one(
    r11: FloatArray, r12: FloatArray, r22: FloatArray, g: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    new11 = np.hypot(r11, g[:, 0])
    c, sn = r11 / new11, g[:, 0] / new11
    new12 = c * r12 + sn * g[:, 1]
    new22 = np.hypot(r22, c * g[:, 1] - sn * r12)
    return new11, new12, new22


def update_factor(
    R: FloatArray, g: FloatArray, discount: float, floor: float = 0.0
) -> FloatArray:
    """Factor of discount * R'R + g g' + floor * I."""
    s = np.sqrt(discount)
    factor = _add_rank_one(s * R[:, 0], s * R[:, 1], s * R[:, 2], g)
    if floor > 0:  # floor * I as two more rank-one terms; no further discounting
        for axis in np.eye(2) * np.sqrt(floor):
            factor = _add_rank_one(*factor, np.broadcast_to(axis, g.shape))
    return np.stack(factor, axis=1)


def eigenvalue_range(R: FloatArray) -> tuple[FloatArray, FloatArray]:
    """(smallest, largest) eigenvalue of R'R."""
    trace = np.sum(R**2, axis=1)
    det = (R[:, 0] * R[:, 2]) ** 2
    largest = 0.5 * (trace + np.sqrt(np.maximum(trace**2 - 4 * det, 0.0)))
    return det / largest, largest


@dataclass
class OnsStep:
    lam: FloatArray  # next multipliers, (paths, 2)
    R: FloatArray  # next factors, (paths, 3)
    projected: NDArray[np.bool_]
    projection_distance: FloatArray  # in the projection metric


def ons_step(
    lam: FloatArray,
    R: FloatArray,
    loss_gradient: FloatArray,
    discount: float,
    gamma0: float,
    polygon: InscribedPolygon,
    metric: str = "curvature",
    floor: float = 0.0,
) -> OnsStep:
    """One update; the unconstrained point is lam - A^-1 g / (2 gamma0)."""
    R = update_factor(R, loss_gradient, discount, floor)
    r11, r12, r22 = R.T
    g1, g2 = loss_gradient.T
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v1 = g1 / r11  # v = R^-T g, and ||v|| <= 1 because A >= g g'
        v2 = (g2 - r12 * v1) / r22
        norm = np.hypot(v1, v2)
        if not np.all(norm <= 1 + 1e-6):
            raise CurvatureDegeneracyError(
                "g' A^-1 g exceeds 1: the curvature matrix is numerically singular"
            )
        w2 = v2 / r22  # A^-1 g = R^-1 v
        w1 = (v1 - r12 * w2) / r11
        target = lam - np.stack([w1, w2], axis=1) / (2 * gamma0)
        inside = np.all(np.isfinite(target), axis=1)
    inside[inside] = polygon.contains(target[inside])
    new = np.where(inside[:, None], target, 0.0)
    distance = np.zeros(len(lam))
    out = ~inside
    if out.any():
        if metric == "curvature":
            factor = R[out]
            u = np.stack(
                [r11[out] * lam[out, 0] + r12[out] * lam[out, 1], r22[out] * lam[out, 1]],
                axis=1,
            ) - np.stack([v1[out], v2[out]], axis=1) / (2 * gamma0)
        elif metric == "euclidean":
            factor = np.tile([1.0, 0.0, 1.0], (int(out.sum()), 1))
            u = target[out]
            if not np.all(np.isfinite(u)):
                raise CurvatureDegeneracyError("the Newton step overflowed")
        else:
            raise ValueError(f"metric must be one of {METRICS}")
        nearest = polygon.nearest_boundary(u, factor)
        new[out] = nearest
        distance[out] = np.hypot(
            factor[:, 0] * nearest[:, 0] + factor[:, 1] * nearest[:, 1] - u[:, 0],
            factor[:, 2] * nearest[:, 1] - u[:, 1],
        )
    return OnsStep(new, R, out, distance)
