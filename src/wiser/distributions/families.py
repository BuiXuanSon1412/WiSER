"""The seven families of ``sec:experiments-full``, with location and scale.

X = loc + scale * Y, where Y has the standard family law. Finiteness of moments
is decided from the tail index, never from a numerical integral.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.integrate import quad
from scipy.special import ndtri

FloatArray = NDArray[np.float64]

# family -> required shape parameters
FAMILIES: dict[str, tuple[str, ...]] = {
    "pareto": ("alpha",),
    "student_t": ("df",),
    "lognormal": ("sigma",),
    "lomax": ("alpha",),
    "frechet": ("alpha",),
    "burr12": ("c", "d"),
    "contaminated_normal": ("weight", "inflation"),
}


def _open_uniform(size, rng: np.random.Generator) -> FloatArray:
    """Uniforms strictly inside (0, 1); successive calls extend the same stream."""
    return (rng.integers(0, 2**52, size) + 0.5) / 2**52


@dataclass(frozen=True)
class Distribution:
    family: str
    shape: dict[str, float]
    loc: float = 0.0
    scale: float = 1.0
    _frozen: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")
        if set(self.shape) != set(FAMILIES[self.family]):
            raise ValueError(f"{self.family} needs parameters {FAMILIES[self.family]}")
        values = [*self.shape.values(), self.loc, self.scale]
        if not all(math.isfinite(v) for v in values) or self.scale <= 0:
            raise ValueError("parameters must be finite and scale positive")
        if self.family == "contaminated_normal":
            if not (0 < self.shape["weight"] < 1 and self.shape["inflation"] > 0):
                raise ValueError("need 0 < weight < 1 and inflation > 0")
            frozen = None
        else:
            if min(self.shape.values()) <= 0:
                raise ValueError("shape parameters must be positive")
            s, kw = self.shape, {"loc": self.loc, "scale": self.scale}
            if self.family == "pareto":
                frozen = stats.pareto(s["alpha"], **kw)
            elif self.family == "student_t":
                frozen = stats.t(s["df"], **kw)
            elif self.family == "lognormal":
                frozen = stats.lognorm(s["sigma"], **kw)
            elif self.family == "lomax":
                frozen = stats.lomax(s["alpha"], **kw)
            elif self.family == "frechet":
                frozen = stats.invweibull(s["alpha"], **kw)
            else:
                frozen = stats.burr12(s["c"], s["d"], **kw)
        object.__setattr__(self, "_frozen", frozen)

    # ----- law ---------------------------------------------------------
    def _components(self):
        w, k = self.shape["weight"], self.shape["inflation"]
        return ((1 - w, stats.norm(self.loc, self.scale)),
                (w, stats.norm(self.loc, k * self.scale)))

    def pdf(self, x: ArrayLike) -> FloatArray:
        if self._frozen is None:
            return sum(w * d.pdf(x) for w, d in self._components())
        return self._frozen.pdf(x)

    def sf_abs(self, t: float) -> float:
        """P(|X| > t)."""
        if self._frozen is None:
            return float(sum(w * (d.sf(t) + d.cdf(-t)) for w, d in self._components()))
        return float(self._frozen.sf(t) + self._frozen.cdf(-t))

    def sample(self, size, rng: np.random.Generator) -> FloatArray:
        """Inverse-transform sampling, so that longer draws share their prefix."""
        if self._frozen is None:
            shape = (size,) if isinstance(size, int) else tuple(size)
            u = _open_uniform((*shape, 2), rng)
            wide = u[..., 1] < self.shape["weight"]
            factor = np.where(wide, self.shape["inflation"], 1.0)
            return self.loc + self.scale * factor * ndtri(u[..., 0])
        return np.asarray(self._frozen.ppf(_open_uniform(size, rng)))

    @property
    def support(self) -> tuple[float, float]:
        if self._frozen is None:
            return -math.inf, math.inf
        low, high = self._frozen.support()
        return float(low), float(high)

    # ----- moments -----------------------------------------------------
    @property
    def tail_index(self) -> float:
        """E|X|^r is finite exactly when r < tail_index."""
        s = self.shape
        if self.family in ("pareto", "lomax", "frechet"):
            return s["alpha"]
        if self.family == "student_t":
            return s["df"]
        if self.family == "burr12":
            return s["c"] * s["d"]
        return math.inf

    def mean(self) -> float:
        """E X; +-inf or nan when it is not finite."""
        if self._frozen is None:
            return self.loc
        if self.tail_index <= 1:
            return math.nan if self.family == "student_t" else math.inf
        return float(self._frozen.mean())

    def variance(self) -> float:
        if self.tail_index <= 2:
            return math.inf
        if self._frozen is None:
            return float(sum(w * d.var() for w, d in self._components()))
        return float(self._frozen.var())

    def abs_moment(self, order: float) -> float:
        """E|X|^order = int_0^inf order t^(order-1) P(|X|>t) dt."""
        if order <= 0:
            raise ValueError("order must be positive")
        index = self.tail_index
        if order >= index:
            return math.inf
        spread = self.scale + abs(self.loc)
        # Beyond the cut a power tail C t^-index is integrated analytically.
        if math.isfinite(index):
            cut = 1e8 * spread
        else:
            cut = 1.0
            while self.sf_abs(cut) * cut ** (order + 2) > 1e-14:
                cut *= 2

        def integrand(s: float) -> float:  # t = exp(s)
            return order * math.exp(order * s) * self.sf_abs(math.exp(s))

        lower = math.log(spread) - 40 / order
        knots = [abs(self.loc), abs(self.loc + self.scale), spread]
        edges = sorted({lower, math.log(cut),
                        *(math.log(k) for k in knots if 0 < k < cut)})
        total = math.exp(order * lower)  # [0, e^lower], where P(|X|>t) ~ 1
        total *= self.sf_abs(0.0)
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            total += quad(integrand, a, b, limit=400)[0]
        if math.isfinite(index):
            total += order * self.sf_abs(cut) * cut**order / (index - order)
        return total

    @property
    def bounded_density(self) -> bool:
        """``ass:nondegen``: the density is locally bounded everywhere."""
        if self.family == "burr12":
            return self.shape["c"] >= 1
        return True

    @property
    def name(self) -> str:
        shape = ",".join(f"{k}={v:g}" for k, v in sorted(self.shape.items()))
        return f"{self.family}({shape},loc={self.loc:g},scale={self.scale:g})"

    def spec(self) -> dict:
        return {"family": self.family, "shape": dict(self.shape),
                "loc": self.loc, "scale": self.scale}
