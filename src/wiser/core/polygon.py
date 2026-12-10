"""Inscribed-polygon approximation of R_eta for fast, vectorised projection.

Vertices lie on the boundary of R_eta, so by convexity the polygon is a subset
of R_eta: every projected multiplier is feasible. The approximation only loses
slivers whose width is controlled by ``tol``.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from .region import RestrictedRegion

FloatArray = NDArray[np.float64]


class InscribedPolygon:
    """Counter-clockwise vertices of a convex polygon inside R_eta."""

    def __init__(
        self, restricted: RestrictedRegion, tol: float = 2e-5, max_vertices: int = 1200
    ) -> None:
        region, eta = restricted.region, restricted.eta
        centre = region.centre
        scale = np.array([region.lambda1_max, region.lambda2_max])

        def slack(lam: FloatArray) -> float:
            return min(float(lam[0]), region.nearest_constraint(lam)[0]) - eta

        def boundary(angle: float) -> FloatArray:
            direction = scale * [math.cos(angle), math.sin(angle)]
            # leave the bounding box of the nonnegative quadrant
            limits = [
                ((scale[i] if direction[i] > 0 else 0.0) - centre[i]) / direction[i]
                for i in range(2) if direction[i] != 0
            ]
            t_out = 1.01 * min(limits)
            t = brentq(lambda s: slack(centre + s * direction), 0.0, t_out,
                       xtol=1e-13, rtol=8.9e-16)
            while slack(centre + t * direction) < 0:  # stay on the inner side
                t *= 1 - 1e-12
            return centre + t * direction

        def deviation(a: float, pa: FloatArray, b: float, pb: FloatArray):
            mid = 0.5 * (a + b)
            pm = boundary(mid)
            chord, offset = (pb - pa) / scale, (pm - pa) / scale
            length = float(np.hypot(*chord))
            cross = abs(chord[0] * offset[1] - chord[1] * offset[0])
            return (-cross / length if length > 0 else 0.0), a, mid, b, pm

        angles = np.linspace(-math.pi, math.pi, 25)
        points = {float(a): boundary(float(a)) for a in angles[:-1]}
        points[float(angles[-1])] = points[float(angles[0])]
        heap = [deviation(float(a), points[float(a)], float(b), points[float(b)])
                for a, b in zip(angles[:-1], angles[1:], strict=True)]
        heapq.heapify(heap)
        while -heap[0][0] > tol and len(points) <= max_vertices:
            _, a, mid, b, pm = heapq.heappop(heap)
            points[mid] = pm
            heapq.heappush(heap, deviation(a, points[a], mid, pm))
            heapq.heappush(heap, deviation(mid, pm, b, points[b]))

        ordered = [points[a] for a in sorted(points)[:-1]]
        keep = [ordered[0]]
        for p in ordered[1:]:
            if np.abs((p - keep[-1]) / scale).max() > 1e-9:
                keep.append(p)
        self.vertices = np.array(keep)
        self.vertices.setflags(write=False)
        self.edges = np.roll(self.vertices, -1, axis=0) - self.vertices
        self.max_deviation = float(-heap[0][0])  # in box-scaled coordinates
        self.centre = centre

    def contains(self, points: FloatArray) -> NDArray[np.bool_]:
        d = points[:, None, :] - self.vertices[None, :, :]
        cross = self.edges[:, 0] * d[..., 1] - self.edges[:, 1] * d[..., 0]
        return np.asarray(np.all(cross >= 0, axis=1))

    def nearest_boundary(self, u: FloatArray, R: FloatArray) -> FloatArray:
        """For each path i, argmin over boundary points v of ||R_i v - u_i||.

        ``R`` has shape (paths, 3): the entries (r11, r12, r22) of an upper
        triangular factor of the metric.
        """
        r11, r12, r22 = (R[:, i : i + 1] for i in range(3))

        def image(p: FloatArray) -> tuple[FloatArray, FloatArray]:
            return r11 * p[:, 0] + r12 * p[:, 1], r22 * p[:, 1]

        ax, ay = image(self.vertices)
        ex, ey = image(self.edges)
        dx, dy = u[:, :1] - ax, u[:, 1:] - ay
        length = ex * ex + ey * ey
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(length > 0, (dx * ex + dy * ey) / length, 0.0)
        t = np.clip(t, 0.0, 1.0)
        distance = (dx - t * ex) ** 2 + (dy - t * ey) ** 2
        best = np.argmin(distance, axis=1)
        t_best = t[np.arange(len(u)), best]
        return self.vertices[best] + t_best[:, None] * self.edges[best]
