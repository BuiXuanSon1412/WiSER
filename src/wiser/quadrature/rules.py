"""Uniform (WiSER-Unif) and boundary-concentrating (WiSER-Edge) rules.

``grid_rule`` is the manuscript's ``alg:quadrature``. ``boundary_fitted_rule``
is an engineering addition used as a convergence reference for the continuous
mixture. ``edge`` is None for Unif, else ``(alpha, edge_mix)`` where edge_mix
is the weight of the uniform component (the manuscript's mixing ``beta``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.special import roots_jacobi, roots_legendre

from ..core.parameters import ModelParams
from ..core.region import Region

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class QuadratureRule:
    """Feasible nodes (G, 2) with nonnegative weights summing to one."""

    nodes: FloatArray
    weights: FloatArray
    params: ModelParams
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        nodes = np.array(self.nodes, dtype=np.float64)
        weights = np.array(self.weights, dtype=np.float64)
        if nodes.ndim != 2 or nodes.shape[1] != 2 or weights.shape != (len(nodes),):
            raise ValueError("nodes must have shape (G, 2) and weights shape (G,)")
        if len(nodes) == 0:
            raise ValueError("empty quadrature rule: increase the resolution")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("weights must be finite and nonnegative")
        if abs(weights.sum() - 1.0) > 1e-12:
            raise ValueError(f"weights sum to {weights.sum()}, not 1")
        if not np.all(Region(self.params).contains(nodes)):
            raise ValueError("every node must lie in the multiplier region")
        nodes.setflags(write=False)
        weights.setflags(write=False)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "weights", weights)

    def __len__(self) -> int:
        return len(self.weights)


def _check_edge(edge: tuple[float, float] | None) -> None:
    if edge is not None and not all(0.0 < v < 1.0 for v in edge):
        raise ValueError(f"alpha and edge_mix must lie in (0, 1), got {edge}")


def _distances(region: Region, nodes: FloatArray) -> FloatArray:
    d = np.array([region.distance_to_boundary(lam) for lam in nodes])
    if np.any(d <= 0):
        raise ValueError("a quadrature node lies on the boundary")
    return d


def grid_rule(
    params: ModelParams,
    resolution: int | tuple[int, int],
    edge: tuple[float, float] | None = None,
) -> QuadratureRule:
    """Feasible cell centres of a rectangular grid (``alg:quadrature``)."""
    started = time.perf_counter()
    _check_edge(edge)
    k1, k2 = (resolution, resolution) if isinstance(resolution, int) else resolution
    if k1 < 1 or k2 < 1:
        raise ValueError("resolution must be positive")
    region = Region(params)
    upper1 = region.lambda1_max
    upper2 = 1.0 / (params.B - abs(params.m) ** params.p)
    l1 = (np.arange(k1) + 0.5) / k1 * upper1
    l2 = (np.arange(k2) + 0.5) / k2 * upper2
    candidates = np.stack(np.meshgrid(l1, l2, indexing="ij"), axis=-1).reshape(-1, 2)
    nodes = candidates[region.contains(candidates)]
    if len(nodes) == 0:
        raise ValueError("no feasible cell centre: increase the resolution")
    weights = np.full(len(nodes), 1.0 / len(nodes))
    if edge is not None:
        alpha, mix = edge
        v = _distances(region, nodes) ** -alpha
        weights = (1 - mix) * v / v.sum() + mix * weights
    return QuadratureRule(
        nodes,
        weights / weights.sum(),
        params,
        {"rule": "grid", "resolution": [k1, k2], "edge": edge,
         "candidates": len(candidates),
         "build_seconds": time.perf_counter() - started},
    )


def boundary_fitted_rule(
    params: ModelParams,
    resolution: int,
    edge: tuple[float, float] | None = None,
) -> QuadratureRule:
    """Gauss rule on horizontal slices that follow the curved boundary.

    Gauss-Legendre for the uniform measure. The Edge component uses Gauss-Jacobi
    nodes in the slice coordinate, which absorb the endpoint singularity.
    """
    _check_edge(edge)
    if resolution < 2:
        raise ValueError("resolution must be at least 2")
    region = Region(params)
    # For m < 0 the lower slice endpoint leaves zero at lambda2 = 1/B (a kink).
    breaks = [0.0, region.lambda2_max]
    if params.m < 0:
        breaks.insert(1, 1.0 / params.B)

    def tensor(t: FloatArray, wt: FloatArray) -> tuple[FloatArray, FloatArray]:
        u, wu = roots_legendre(resolution)
        u, wu = (u + 1) / 2, wu / 2
        nodes, weights = [], []
        for a, b in zip(breaks[:-1], breaks[1:], strict=True):
            # smoothstep substitution clusters slices at both ends
            for s, ws in zip(u, wu, strict=True):
                l2 = a + (b - a) * s * s * (3 - 2 * s)
                jacobian = (b - a) * 6 * s * (1 - s)
                interval = region.slice_interval(float(l2))
                assert interval is not None
                low, high = interval
                for ti, wi in zip(t, wt, strict=True):
                    nodes.append((low + (high - low) * ti, l2))
                    weights.append(ws * jacobian * wi * (high - low))
        return np.array(nodes), np.array(weights)

    x, wx = roots_legendre(resolution)
    nodes, area = tensor((x + 1) / 2, wx / 2)
    weights = area / area.sum()
    if edge is not None:
        alpha, mix = edge
        x, wx = roots_jacobi(resolution, -alpha, -alpha)
        t = (x + 1) / 2
        # weights for the plain measure dt: remove the (t(1-t))^-alpha factor
        plain = wx * 2.0 ** (2 * alpha - 1) * (t * (1 - t)) ** alpha
        edge_nodes, edge_area = tensor(t, plain)
        v = edge_area * _distances(region, edge_nodes) ** -alpha
        nodes = np.concatenate([nodes, edge_nodes])
        weights = np.concatenate([mix * weights, (1 - mix) * v / v.sum()])
    return QuadratureRule(
        nodes,
        weights / weights.sum(),
        params,
        {"rule": "boundary_fitted", "resolution": resolution, "edge": edge},
    )
