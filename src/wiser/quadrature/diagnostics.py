"""Diagnostics of a finite rule (``IMPLEMENTATION_PLAN.md`` 6.4)."""

from __future__ import annotations

import numpy as np

from ..core.information import Expectation
from ..core.region import Region
from .rules import QuadratureRule


def summarize(rule: QuadratureRule, near: float = 0.1) -> dict:
    """Size, rejection, normalisation and boundary concentration.

    "Near the boundary" means within ``near`` times the inradius.
    """
    region = Region(rule.params)
    d = np.array([region.distance_to_boundary(lam) for lam in rule.nodes])
    close = d < near * region.inradius
    candidates = rule.metadata.get("candidates")
    return {
        **rule.metadata,
        "nodes": len(rule),
        "rejected_fraction": None if candidates is None else 1 - len(rule) / candidates,
        "weight_sum_error": float(abs(rule.weights.sum() - 1)),
        "effective_nodes": float(1 / np.sum(rule.weights**2)),
        "near_boundary_mass": float(rule.weights[close].sum()),
        "min_distance": float(d.min()),
    }


def node_rate(rule: QuadratureRule, expectation: Expectation) -> float:
    """max over nodes of E log h: the largest growth rate this finite rule has.

    It is at most I_Q; the gap is the asymptotic price of the discretisation.
    """
    region = Region(rule.params)
    return max(expectation.log_factor(lam, region)[0] for lam in rule.nodes)
