"""Dual factor h_lambda(x) = 1 + lambda1 (x - m) - lambda2 (B - |x|^(1+eps)).

``factor`` is h itself and ``log_factor`` is g = log h. All functions broadcast
over ``x`` and over the leading axes of ``lam`` (whose last axis has length 2).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .parameters import ModelParams

FloatArray = NDArray[np.float64]

# A negative factor no larger than this multiple of the term magnitudes is
# attributed to floating-point cancellation and returned as exactly zero.
ROUNDOFF = 64 * np.finfo(np.float64).eps


class InfeasibleFactorError(ValueError):
    """The factor is negative beyond round-off: the multiplier is infeasible."""


def z_features(x: ArrayLike, params: ModelParams) -> FloatArray:
    """z(x) = (x - m, |x|^(1+eps) - B), stacked on a new last axis."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore"):
        z = np.stack([x - params.m, np.abs(x) ** params.p - params.B], axis=-1)
    if not np.all(np.isfinite(z)):
        raise FloatingPointError("non-finite observation or overflow in |x|^(1+eps)")
    return z


def dual_factor(x: ArrayLike, lam: ArrayLike, params: ModelParams) -> FloatArray:
    """h_lambda(x), checked to be nonnegative."""
    z = z_features(x, params)
    lam = np.asarray(lam, dtype=np.float64)
    terms = lam * z
    h = np.asarray(1.0 + terms[..., 0] + terms[..., 1])
    if not np.all(np.isfinite(h)):
        raise FloatingPointError("non-finite dual factor")
    if np.any(h < 0.0):
        scale = 1.0 + np.abs(terms).sum(axis=-1) + np.abs(lam[..., 1]) * params.B
        if np.any(h < -ROUNDOFF * scale):
            raise InfeasibleFactorError(f"dual factor is negative (min {h.min():.3e})")
        h = np.where(h < 0.0, 0.0, h)
    return h


def dual_log_factor(x: ArrayLike, lam: ArrayLike, params: ModelParams) -> FloatArray:
    """g(lambda; x) = log h_lambda(x); equals -inf where h is exactly zero."""
    with np.errstate(divide="ignore"):
        return np.log(dual_factor(x, lam, params))


def dual_gradient(x: ArrayLike, lam: ArrayLike, params: ModelParams) -> FloatArray:
    """Gradient of g(lambda; x) in lambda, z(x) / h_lambda(x) (not the loss)."""
    h = dual_factor(x, lam, params)
    if np.any(h == 0.0):
        raise ZeroDivisionError("gradient is undefined where the dual factor is zero")
    return z_features(x, params) / h[..., None]
